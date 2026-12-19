"""The monitor engine: debounce queue, classification pipeline, reports and the start-up scan."""
import threading
import time
from datetime import datetime
from pathlib import Path

from src.agent.baseline_store import BaselineStore
from src.agent.burst import BurstDetector
from src.agent.contain import Containment
from src.agent.recovery import Recovery
from src.agent.s3_service import S3Service
from src.agent.utils import IGNORED_PREFIXES, ActionLog, clock, is_supported
from src.core import predict, ransdet_log
from src.features.file_utils import sha256_file

LABELS = {
    predict.SUSPICIOUS: "ENCRYPTED / RANSOMWARE SUSPECTED",
    predict.NORMAL: "NORMAL FILE MODIFICATION",
}
BRIEF_FEATURES = ('entropy_after', 'entropy_delta', 'content_change_ratio',
                  'cdc_new_unmatched', 'deep_valid', 'compression_ratio')
MB = 1024 * 1024
# A rename or creation keeps its event type when a later write arrives
# (created + written = one event).
STICKY_EVENTS = ('CREATED', 'RENAMED_OR_MOVED')


class RansdetMonitor:
    """Watches one folder: classifies every change and reacts (log, restore, S3, containment)."""

    def __init__(self, folder: Path, data_dir: Path, bundle, debounce=1.0,
                 max_size_mb=200, brief=False, auto_restore=False,
                 burst_count=3, burst_window=10.0, contain=False):
        """Build the engine and its helpers.

        Args:
            folder: the folder to watch (must exist).
            data_dir: where baselines and quarantine are stored (outside the watched folder).
            bundle: the model bundle from predict.load_bundle().
            debounce: seconds of quiet before a changed file is classified.
            max_size_mb: files larger than this are skipped.
            brief: print only the key features.
            auto_restore: restore the healthy copy when a file is predicted SUSPICIOUS.
            burst_count, burst_window: alert when N files are SUSPICIOUS within T seconds.
            contain: suspend the writer process on a burst alert.
        Raises:
            FileNotFoundError: if folder does not exist.
            ValueError: if the bundle lacks expected keys.
        """
        if not Path(folder).is_dir():
            raise FileNotFoundError("Folder to monitor does not exist: %s" % folder)
        predict.check_bundle(bundle)
        self.root = Path(folder).resolve()
        self.data_dir = Path(data_dir).resolve()
        self.bundle = bundle
        self.debounce = debounce
        self.max_size = int(max_size_mb * MB)
        self.brief = brief
        self.auto_restore = auto_restore
        self.contain_enabled = contain
        self.act = ActionLog(self.root.name)
        self.store = BaselineStore(self.data_dir)
        self.burst = BurstDetector(burst_count, burst_window)
        self.s3 = S3Service(self.root.name, self.store, self.act)
        self.containment = Containment(self.root, self.data_dir, self.act)
        self.pending = {}            # path -> (due_time, event_type)
        self.last_hash = {}          # path -> sha of last processed content (dedupe)
        self.cv = threading.Condition()
        self.stop_flag = False
        self.recovery = Recovery(self.root, self.data_dir, self.store, self.s3, self.burst,
                                 self.act, self.last_hash, self.schedule)
        self.quiet_deletes = self.recovery.quiet_deletes     # read by the event handler

    # ---------- helpers ----------
    def rel(self, file_path) -> str:
        """Return the path relative to the watched folder, with forward slashes."""
        return Path(file_path).resolve().relative_to(self.root).as_posix()

    def ignored(self, file_path) -> bool:
        """Return True for paths the monitor must not react to.

        Our own data and log folders (the project itself may be inside the watched folder),
        files outside the watched folder, Office temp files and *.tmp (the restore writes
        a .tmp file first, which would otherwise trigger a new classification).
        """
        file_path = Path(file_path)
        try:
            resolved = file_path.resolve()
            for own in (self.data_dir, ransdet_log.LOG_DIR.resolve()):
                if resolved == own or own in resolved.parents:
                    return True
            resolved.relative_to(self.root)
        except (OSError, ValueError):
            return True
        return file_path.name.startswith(IGNORED_PREFIXES) or file_path.suffix.lower() == '.tmp'

    # ---------- S3 ----------
    def start_s3(self, owner, bucket=None, region=None):
        """Start S3 backup and the repair worker (fails early on bad settings).

        Args:
            owner: backup owner id.
            bucket, region: optional overrides for the S3 settings.
        Returns:
            The S3 settings dict.
        Raises:
            BackupError: see S3Service.start().
        """
        cfg = self.s3.start(owner, bucket=bucket, region=region)
        threading.Thread(target=self.recovery.repair_worker, daemon=True).start()
        return cfg

    @property
    def s3_queue(self):
        """The upload queue, or None when S3 backup is off."""
        return self.s3.queue

    # ---------- new files ----------
    def first_check(self, file_path: Path, rel: str, event_type: str) -> bool:
        """Make sure a file seen for the first time is not already encrypted.

        Args:
            file_path, rel: the file and its relative path.
            event_type: shown in the message.
        Returns:
            True if it is fine (CLEAN or UNKNOWN), False if it looks encrypted: then there
            is no baseline and no upload, because a baseline of an encrypted file would
            make the "healthy copy" worthless.
        """
        state, reason = predict.check_new_file(file_path)
        if state != predict.LOOKS_ENCRYPTED:
            return True
        print("[%s] %-8s %s\n  -> NOT BACKED UP: this file looks encrypted or damaged "
              "already (%s).\n     No baseline saved and not uploaded to S3.\n"
              % (clock(), event_type, rel, reason))
        self.act('FIRST_CHECK', rel, 'NOT_BACKED_UP', reason)
        return False

    def add_new_file(self, file_path: Path, rel: str, digest: str, event_type: str) -> bool:
        """Check a new file, save it as the baseline and queue an UNVERIFIED backup.

        Returns:
            True if the baseline was saved, False if the file looked encrypted.
        """
        if not self.first_check(file_path, rel, event_type):
            return False
        self.store.put(rel, file_path, digest=digest)
        self.s3.enqueue(rel, predict.BASELINE_MISSING)
        return True

    # ---------- scheduling (debounce => one prediction per change) ----------
    def schedule(self, file_path, event_type):
        """Queue a file for classification after the debounce time.

        Editors save a file as many small writes; waiting for quiet means we read a
        complete file once instead of a half-written file many times.
        """
        with self.cv:
            key = str(Path(file_path).resolve())
            previous = self.pending.get(key)
            if previous and previous[1] in STICKY_EVENTS:
                event_type = previous[1]
            self.pending[key] = (time.time() + self.debounce, event_type)
            self.cv.notify()

    def _take_due(self):
        """Wait until something is due; return the due (path, event) list, or None to stop."""
        with self.cv:
            while True:
                while not self.stop_flag and not self.pending:
                    self.cv.wait()
                if self.stop_flag:
                    return None
                now = time.time()
                due = [(p, ev) for p, (t, ev) in self.pending.items() if t <= now]
                for p, _ in due:
                    del self.pending[p]
                if due:
                    return due
                self.cv.wait(min(t for t, _ in self.pending.values()) - now)

    def worker(self):
        """Process due files forever (runs in its own thread) until stop_flag is set."""
        while True:
            due = self._take_due()
            if due is None:
                return
            for file_path, event_type in due:
                try:
                    self.process(Path(file_path), event_type)
                except Exception as e:     # one bad file must not stop the monitor
                    print("  [ERROR] %s: %s: %s" % (file_path, type(e).__name__, e))

    # ---------- the pipeline ----------
    def _fingerprint(self, file_path: Path, event_type: str):
        """Return the sha256 of the file, or None if it should not be processed now.

        None means: not a file, deleted meanwhile, too large, or still locked (then it is
        scheduled again).
        """
        try:
            if not file_path.is_file():
                return None
            size = file_path.stat().st_size
        except OSError:                               # deleted between the event and processing
            return None
        if size > self.max_size:
            print("  [SKIP] %s (%.0f MB > --max-size)" % (file_path.name, size / MB))
            return None
        try:
            return sha256_file(file_path)
        except OSError:                               # still being written / locked
            self.schedule(file_path, event_type)
            return None

    def _find_baseline(self, rel: str):
        """Return the baseline entry of rel, following a rename (report.pdf -> .locked)."""
        base = self.store.get(rel)
        if base is None:
            source_rel = self.store.orphan_for(rel, self.root)
            if source_rel:
                self.store.move(source_rel, rel)
                base = self.store.get(rel)
        return base

    def _usable_baseline(self, rel, key, digest):
        """Return (baseline_path, original_ext) to compare against, or None to stop.

        None when the file is exactly the baseline, or when the baseline is damaged and
        cannot be repaired (we cannot judge against a damaged copy).
        """
        base_path, orig_ext, base_sha = self.store.get(rel)
        if base_sha == digest:                        # back to exactly the baseline
            self.last_hash[key] = digest
            return None
        if not self.recovery.baseline_ok(rel):        # the healthy copy itself was damaged
            if not self.recovery.repair_baseline(rel):
                return None
            base_path, orig_ext, base_sha = self.store.get(rel)
            if base_sha == digest:
                self.last_hash[key] = digest
                return None
        return base_path, orig_ext

    def _handle_verdict(self, file_path, rel, digest, event_type, result):
        """Report the verdict and act on it (new baseline + backup, or restore + burst check)."""
        self.report(event_type, rel, result)
        if result['state'] == predict.NORMAL:
            # a healthy edit becomes the new baseline
            self.store.put(rel, file_path, digest=digest)
            self.s3.enqueue(rel, result['state'])           # VERIFIED
        # SUSPICIOUS: the baseline (healthy copy) is kept as is, for recovery
        elif result['state'] == predict.SUSPICIOUS:
            if self.auto_restore:
                self.recovery.restore(file_path, rel)
            self.note_suspicious(rel)

    def process(self, file_path: Path, event_type: str):
        """Classify one changed file and act on the verdict.

        Args:
            file_path: the changed file.
            event_type: CREATED, MODIFIED, RENAMED_OR_MOVED, ... (shown in reports).
        """
        digest = self._fingerprint(file_path, event_type)
        if digest is None:
            return
        key = str(file_path)
        if self.last_hash.get(key) == digest:         # this exact content was already handled
            return
        rel = self.rel(file_path)
        if self._find_baseline(rel) is None:
            self._handle_new_file(file_path, rel, key, digest, event_type)
            return
        usable = self._usable_baseline(rel, key, digest)
        if usable is None:
            return
        base_path, orig_ext = usable
        result = predict.classify(file_path, base_path, self.bundle, file_type=orig_ext,
                                  return_features=True)
        # The file may have been rewritten while the features were computed (an attack is a
        # stream of writes); judging old bytes would give a wrong verdict, so retry later.
        try:
            if sha256_file(file_path) != digest:
                self.schedule(file_path, event_type)
                return
        except OSError:
            return
        self.last_hash[key] = digest
        self._handle_verdict(file_path, rel, digest, event_type, result)

    def _handle_new_file(self, file_path, rel, key, digest, event_type):
        """A file with no baseline: snapshot it (if supported and not already encrypted)."""
        if not is_supported(file_path):
            return
        self.last_hash[key] = digest      # handled; checked again only if the content changes
        if self.add_new_file(file_path, rel, digest, event_type):
            print("[%s] %-8s %s\n  -> new file: baseline saved "
                  "(no previous version to compare yet)\n" % (clock(), event_type, rel))

    # ---------- burst detection ----------
    def note_suspicious(self, rel):
        """Count a SUSPICIOUS verdict; print and log a burst alert (and contain) if it fires."""
        files = self.burst.record(rel)
        if files is None:
            return
        print("!" * 72)
        print("!! BURST ALERT: %d files predicted SUSPICIOUS within %.0fs"
              % (len(files), self.burst.window))
        for name in files:
            print("!!   %s" % name)
        print("!" * 72 + "\n")
        self.act('BURST_ALERT', ';'.join(files), 'ALERT',
                 'count=%d window=%ss' % (len(files), self.burst.window))
        if self.contain_enabled:
            threading.Thread(target=self.containment.contain, args=(files,), daemon=True).start()

    # ---------- reporting ----------
    def _print_features(self, feats):
        """Print the features in rows of three (only the key ones with --brief)."""
        names = [n for n in BRIEF_FEATURES if n in feats] if self.brief else list(feats)
        print("  Features   :")
        for i in range(0, len(names), 3):
            print("    " + "  ".join("%-26s=%10.4f" % (n[:26], feats[n]) for n in names[i:i + 3]))

    def report(self, event_type, rel, result):
        """Print the verdict and write it to logs/detections.log.

        Args:
            event_type: what happened to the file.
            rel: relative path.
            result: dict from predict.classify() (with features).
        """
        score, state = result['score'], result['state']
        label = LABELS.get(state, state)
        details = []                                  # for logs/detections.log
        line = "=" * 72
        print(line)
        print("[%s] %s | %s" % (datetime.now().strftime('%Y-%m-%d %H:%M:%S'), event_type, rel))
        print("  Prediction : %s" % label)
        if score is not None:
            conf = score if state == predict.SUSPICIOUS else 1.0 - score
            details += ['score=%.4f' % score, 'confidence=%.1f%%' % (conf * 100)]
            print("  Confidence : %.1f%%   (P(encrypted)=%.4f, threshold=%.2f, model=%s)"
                  % (conf * 100, score, self.bundle['threshold'], self.bundle['model_name']))
        if result['error']:
            details.append('error=%s' % result['error'])
            print("  Error      : %s" % result['error'])
        if result.get('features'):
            self._print_features(result['features'])
        print(line + "\n")
        ransdet_log.write('detections', self.root.name, event_type, label, rel, ' '.join(details))

    # ---------- start-up ----------
    def _scan_one(self, file_path: Path, counts: dict):
        """Compare one file with its baseline at start-up and update the counters."""
        try:
            if file_path.stat().st_size > self.max_size:
                return
            rel, digest = self.rel(file_path), sha256_file(file_path)
        except OSError:
            return
        key = str(file_path.resolve())
        base = self.store.get(rel)
        if base is None:
            self.last_hash[key] = digest
            added = self.add_new_file(file_path, rel, digest, 'FIRST_SCAN')
            counts['new' if added else 'blocked'] += 1
        elif not self.recovery.baseline_ok(rel):     # the healthy copy was damaged while off
            if self.recovery.repair_baseline(rel):
                counts['repaired'] += 1
            # judged again against the repaired copy
            self.schedule(file_path, 'CHANGED_WHILE_OFFLINE')
            counts['changed'] += 1
        elif base[2] != digest:
            self.schedule(file_path, 'CHANGED_WHILE_OFFLINE')
            counts['changed'] += 1
        else:
            self.last_hash[key] = digest

    def initial_scan(self):
        """Snapshot every supported file without a baseline; queue files changed while off."""
        counts = {'new': 0, 'changed': 0, 'blocked': 0, 'repaired': 0}
        for file_path in self.root.rglob('*'):
            if file_path.is_file() and not self.ignored(file_path) and is_supported(file_path):
                self._scan_one(file_path, counts)
        print("Baseline: %d new file(s) snapshotted, %d changed since last run.\n"
              % (counts['new'], counts['changed']))
        if counts['repaired']:
            print("Repaired: %d damaged healthy copy(ies) downloaded again from S3.\n"
                  % counts['repaired'])
        if counts['blocked']:
            print("WARNING : %d file(s) looked encrypted or damaged and were NOT backed up "
                  "(see above).\n" % counts['blocked'])
