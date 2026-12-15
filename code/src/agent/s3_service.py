"""Background S3 backup for the monitor: a queue plus one upload thread."""
import queue
import threading
from pathlib import Path

from src.agent.utils import ActionLog


class S3Service:
    """Uploads healthy baseline copies to S3 without ever blocking the file monitoring."""

    def __init__(self, root_name: str, store, act: ActionLog):
        """Create the service (S3 stays off until start() is called).

        Args:
            root_name: name of the watched folder (first part of the S3 key).
            store: the BaselineStore holding the copies to upload.
            act: action logger.
        """
        self.root_name = root_name
        self.store = store
        self.act = act
        self.owner = None          # set in start(); None means S3 backup is off
        self.cfg = None
        self.client = None
        self.queue = None
        self._sb = None            # the s3_backup module, imported lazily (boto3 is slow to load)

    @property
    def enabled(self) -> bool:
        """True once start() succeeded."""
        return self.owner is not None

    def start(self, owner: str, bucket=None, region=None) -> dict:
        """Check settings and bucket, then start the upload thread.

        Args:
            owner: backup owner id (validated).
            bucket, region: override the environment / default settings (None = keep them).
        Returns:
            The S3 settings dict (no credentials in it).
        Raises:
            BackupError: on bad settings, missing AWS credentials, or a bucket without
                Versioning / Object Lock. Failing before monitoring starts is deliberate.
        """
        from src.core import s3_backup as sb
        self._sb = sb
        sb.safe_owner(owner)
        self.cfg = sb.load_config(bucket=bucket, region=region)
        self.client = sb.s3_client(self.cfg)
        sb.check_bucket(self.client, self.cfg)
        self.owner = owner
        self.queue = queue.Queue(maxsize=5000)
        threading.Thread(target=self._upload_loop, daemon=True).start()
        return self.cfg

    def enqueue(self, rel: str, state: str):
        """Queue the stored baseline copy of rel for upload.

        Args:
            rel: relative path of the watched file.
            state: NORMAL (verified backup) or BASELINE_MISSING (unverified backup).
        Note:
            We upload the stored copy, not the live file: the live file may be rewritten by
            ransomware while we read it. expected_sha256 is the manifest value, so if the
            copy changes before the upload, that upload is skipped.
        """
        if self.queue is None:
            return
        base = self.store.get(rel)
        if base is None:
            return
        base_path, _, base_sha = base
        try:
            self.queue.put_nowait((rel, base_path, base_sha, state))
        except queue.Full:
            self.act('S3_BACKUP', rel, 'SKIPPED', 'upload queue full')

    def pending(self) -> int:
        """Return how many uploads are still waiting."""
        return self.queue.qsize() if self.queue is not None else 0

    def _upload_loop(self):
        """Take jobs from the queue forever (daemon thread); one bad file never stops it."""
        while True:
            job = self.queue.get()
            self._upload_one(*job)

    def _upload_one(self, rel, stored, sha, state):
        """Upload one stored copy and report the result on the console and in the log."""
        sb = self._sb
        try:
            res = sb.backup_file(self.owner, stored, state=state, cfg=self.cfg, s3=self.client,
                                 expected_sha256=sha, stable_wait=0,
                                 rel_path=Path(self.root_name) / rel, audit=False)
            tag = 'VERIFIED' if res.get('verified') else 'UNVERIFIED'
            print("  [S3] %s backed up (%s) -> %s\n" % (rel, tag, res['s3_key']))
            self.act('S3_BACKUP', rel, 'OK', 'key=%s version=%s verified=%s'
                     % (res['s3_key'], res['version_id'], tag))
        except sb.BackupError as e:
            print("  [S3] %s: %s\n" % (rel, e))
            self.act('S3_BACKUP', rel, 'FAILED', str(e))
        except Exception as e:     # one bad file must not stop the worker
            print("  [S3 ERROR] %s: %s: %s\n" % (rel, type(e).__name__, e))
            self.act('S3_BACKUP', rel, 'FAILED', '%s: %s' % (type(e).__name__, e))

    def fetch(self, rel: str, wanted_sha, dest: Path) -> dict:
        """Download the backup of rel to dest.

        Args:
            rel: relative path of the watched file.
            wanted_sha: prefer the backup with this content; None = the newest.
            dest: file to write.
        Returns:
            dict with key, version_id, sha256 of what was downloaded.
        Raises:
            BackupError: if this file has no backup or the download fails the checksum.
        """
        sb = self._sb
        # The key was built from the name the file had while healthy, not a renamed .locked one.
        s3_rel = Path(self.root_name) / self.store.orig(rel)
        found = sb.find_latest_backup(self.client, self.cfg, self.owner, s3_rel, wanted_sha)
        if found is None:
            raise sb.BackupError("this file has no backup on S3")
        sb.fetch_backup(self.client, self.cfg, found['key'], found['version_id'],
                        found['sha256'], dest)
        return found
