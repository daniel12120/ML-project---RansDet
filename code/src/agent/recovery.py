"""Automatic recovery: restore encrypted files and repair damaged baselines from S3."""
import hashlib
import os
import shutil
import threading
import time
from datetime import datetime
from pathlib import Path

from src.agent.burst import REPAIR_QUIET_SEC, BurstDetector
from src.agent.utils import RESTORE_TMP, ActionLog, clock, retry
from src.core.s3_backup import BackupError
from src.features.file_utils import sha256_file

REPAIR_POLL_SEC = 5          # how often the repair worker looks for postponed repairs
QUIET_DELETE_SEC = 5         # deletes caused by our own restore are ignored for this long


class Recovery:
    """Restores files and repairs baselines; shares state with the monitor engine."""

    def __init__(self, root: Path, data_dir: Path, store, s3, burst: BurstDetector,
                 act: ActionLog, last_hash: dict, schedule):
        """Wire the recovery to the rest of the monitor.

        Args:
            root: the watched folder.
            data_dir: the monitor's data folder (quarantine and staging files go here).
            store: BaselineStore.
            s3: S3Service (may be off: then only the local baseline is used).
            burst: BurstDetector (tells whether an attack is still running).
            act: action logger.
            last_hash: the engine's path -> sha256 map; updated so our own restore is not
                classified again (no feedback loop).
            schedule: engine function schedule(path, event_type) to queue a re-check.
        """
        self.root = root
        self.data_dir = data_dir
        self.store = store
        self.s3 = s3
        self.burst = burst
        self.act = act
        self.last_hash = last_hash
        self.schedule = schedule
        self.quarantine = data_dir / "quarantine"
        self.quiet_deletes = {}      # path -> expiry: deletes caused by our own restore
        self.postponed = set()       # rel paths whose repair waits until the attack is over
        # One download at a time: two threads writing the same baseline file would corrupt it.
        self.repair_lock = threading.Lock()

    # ---------- baseline repair ----------
    def baseline_ok(self, rel) -> bool:
        """Return True if the local baseline exists and still has the hash in manifest.json."""
        base = self.store.get(rel)
        if base is None:
            return False
        base_path, _, base_sha = base
        try:
            return base_sha is not None and sha256_file(base_path) == base_sha
        except OSError:
            return False

    def _postpone(self, rel, now):
        """Remember that rel must be repaired later and tell the user once."""
        if rel in self.postponed:
            return
        self.postponed.add(rel)
        print("[%s] BASELINE %s\n  -> the local healthy copy is damaged. "
              "An attack is still running, so the copy from S3 will be downloaded after "
              "%ds with no new encryption.\n"
              % (now, rel, REPAIR_QUIET_SEC))
        self.act('BASELINE_REPAIR', rel, 'POSTPONED', 'attack running')

    def repair_baseline(self, rel) -> bool:
        """Replace a damaged local baseline with the latest copy from S3.

        Args:
            rel: relative path of the watched file.
        Returns:
            True if the baseline is healthy again, False if it could not (or must not yet)
            be repaired.
        Note:
            S3 has Object Lock, so its copy cannot have been touched by the ransomware.
            Nothing is downloaded while an attack is running: the file would be encrypted
            again a moment later, so the repair is postponed until things are quiet.
        """
        now = clock()
        if not self.s3.enabled:
            print("[%s] BASELINE %s\n  -> the local healthy copy is damaged, and S3 is off "
                  "(--s3-backup): cannot repair it.\n" % (now, rel))
            self.act('BASELINE_REPAIR', rel, 'FAILED', 'S3 backup is off')
            return False
        if self.burst.attack_running():
            self._postpone(rel, now)
            return False
        base = self.store.get(rel)
        if base is None:
            return False
        base_path, _, base_sha = base
        with self.repair_lock:
            try:
                found = self.s3.fetch(rel, base_sha, base_path)
                self.store.set_sha(rel, found['sha256'])
            except Exception as e:     # any S3 / network problem: keep monitoring
                print("[%s] BASELINE %s\n  -> the local healthy copy is damaged and could not be "
                      "repaired from S3: %s\n" % (now, rel, e))
                self.act('BASELINE_REPAIR', rel, 'FAILED', str(e))
                return False
        self.postponed.discard(rel)
        same = ' (same copy as before)' if found['sha256'] == base_sha else ' (latest copy on S3)'
        print("[%s] BASELINE %s\n  -> the local healthy copy was damaged: REPAIRED from S3%s\n"
              "     %s\n" % (now, rel, same, found['key']))
        self.act('BASELINE_REPAIR', rel, 'OK', 'key=%s version=%s sha256=%s'
                 % (found['key'], found['version_id'], found['sha256']))
        return True

    def repair_worker(self):
        """Do the postponed repairs once there was no new encryption for REPAIR_QUIET_SEC.

        Runs forever in a daemon thread. After a repair the file is checked again (and
        restored if needed), because it was left unjudged while its baseline was damaged.
        """
        while True:
            time.sleep(REPAIR_POLL_SEC)
            if not self.postponed or self.burst.attack_running():
                continue
            for rel in list(self.postponed):
                self.postponed.discard(rel)
                if self.repair_baseline(rel):
                    file_path = self.root / rel
                    self.last_hash.pop(str(file_path.resolve()), None)
                    if file_path.exists():
                        self.schedule(file_path, 'AFTER_REPAIR')

    # ---------- restore ----------
    def get_good_copy(self, rel, dest: Path):
        """Put a healthy copy of the file in dest.

        Args:
            rel: relative path of the watched file.
            dest: file to write (inside the data folder).
        Returns:
            (sha256, source description).
        Raises:
            RuntimeError: if neither S3 nor the local baseline can give a healthy copy.
        Note:
            S3 comes first (Object Lock: the ransomware cannot have touched it). The version
            with the same content as the local baseline is preferred, else the newest. The
            local baseline is only the fallback (S3 off, no internet, no backup yet).
        """
        base = self.store.get(rel)
        base_sha = base[2] if base else None
        s3_error = 'S3 backup is off'
        if self.s3.enabled:
            try:
                found = self.s3.fetch(rel, base_sha, dest)
                return found['sha256'], 'S3 %s' % found['key']
            except (BackupError, OSError) as e:
                s3_error = str(e)
            except Exception as e:     # boto errors we did not anticipate: fall back to local
                s3_error = '%s: %s' % (type(e).__name__, e)
        if base is not None and self.baseline_ok(rel):
            shutil.copy2(base[0], dest)
            return base_sha, 'local baseline (S3 not used: %s)' % s3_error
        raise RuntimeError("no healthy copy: S3: %s; local baseline damaged or missing" % s3_error)

    def _swap_in(self, path, rel, orig_rel, staging, quarantined, good_sha):
        """Move the encrypted file to quarantine and put the healthy copy at its original path.

        Args:
            path: the encrypted file. rel / orig_rel: its relative name now / while healthy.
            staging: the healthy copy. quarantined: quarantine path for the encrypted file.
            good_sha: expected sha256 of the healthy copy.
        Raises:
            RuntimeError: if the restored file does not have the expected hash.
        """
        target = self.root / orig_rel
        tmp = target.with_name(target.name + RESTORE_TMP)
        self.quarantine.mkdir(parents=True, exist_ok=True)
        # The restored content has the baseline hash, so the engine skips it: no feedback loop.
        self.last_hash[str(target.resolve())] = good_sha
        quiet_until = time.time() + QUIET_DELETE_SEC
        # Windows: os.replace shows up as delete + rename; without this the handler would
        # print a false "DELETED" and re-check siblings for our own action.
        self.quiet_deletes[str(target.resolve())] = quiet_until
        if orig_rel != rel:                       # renamed by ransomware (x.docx -> x.docx.locked)
            self.quiet_deletes[str(path.resolve())] = quiet_until
            retry(lambda: shutil.move(str(path), str(quarantined)))
            if target.exists():                   # another file at the original path: keep it too
                retry(lambda: shutil.move(str(target), str(quarantined) + '.at_original_path'))
        else:
            retry(lambda: shutil.copy2(path, quarantined))
        shutil.copy2(staging, tmp)
        retry(lambda: os.replace(tmp, target))
        if orig_rel != rel:
            self.store.move(rel, orig_rel)
        got = sha256_file(target)
        if got != good_sha:
            raise RuntimeError("restored file sha256 %s != expected %s" % (got[:12], good_sha[:12]))
        # The local baseline = the restored copy (this also repairs a damaged baseline).
        if not self.baseline_ok(orig_rel) or self.store.get(orig_rel)[2] != good_sha:
            self.store.put(orig_rel, target, digest=good_sha)

    def restore(self, path: Path, rel: str):
        """Move an encrypted file to quarantine and put the healthy copy back.

        Args:
            path: the encrypted file.
            rel: its relative path.
        Note:
            The healthy copy is fetched first: if that fails, the encrypted file is left
            untouched (never delete the only evidence and then discover there is no backup).
            Failures are printed and logged, never raised, so the monitor keeps running.
        """
        if self.store.get(rel) is None:
            return
        orig_rel = self.store.orig(rel)
        target = self.root / orig_rel
        tmp = target.with_name(target.name + RESTORE_TMP)
        rel_hash = hashlib.sha1(rel.encode('utf-8')).hexdigest()[:12]
        staging = self.data_dir / ("restore_%s.part" % rel_hash)
        stamp = datetime.now().strftime('%Y%m%d-%H%M%S-%f')
        quarantined = self.quarantine / ("%s_%s" % (stamp, path.name))
        try:
            good_sha, source = self.get_good_copy(rel, staging)
            self._swap_in(path, rel, orig_rel, staging, quarantined, good_sha)
        except Exception as e:     # whatever fails, report it and keep monitoring
            print("  [RESTORE FAILED] %s: %s\n" % (rel, e))
            self.act('RESTORE', rel, 'FAILED', '%s: %s' % (type(e).__name__, e))
            return
        finally:
            for leftover in (tmp, staging):
                try:
                    leftover.unlink()
                except OSError:
                    pass
        print("  [RESTORED] %s  (sha256 verified)\n"
              "             from: %s\n"
              "             encrypted copy -> %s\n" % (orig_rel, source, quarantined))
        self.act('RESTORE', orig_rel, 'OK', 'from=%s encrypted=%s quarantine=%s sha256=%s'
                 % (source, rel, quarantined, good_sha))
