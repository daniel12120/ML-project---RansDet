"""The baseline store: the last healthy copy of every watched file, kept outside the folder."""
import hashlib
import json
import shutil
import threading
from pathlib import Path

from src.core import predict


class BaselineStore:
    """Healthy copies on disk: baselines/<id><ext> + manifest.json + index.json.

    manifest.json holds the sha256 of every copy (the format predict.baseline_problem checks);
    index.json maps the relative path of a watched file to its entry. The store lives in the
    monitor's data folder, never inside the watched folder, so the monitor does not react to
    its own files.
    """

    def __init__(self, data_dir: Path):
        """Open (or create) the store.

        Args:
            data_dir: the monitor's data folder for this watched folder.
        """
        self.dir = data_dir / "baselines"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.index_file = data_dir / "index.json"
        self.manifest_file = self.dir / predict.MANIFEST_NAME
        # RLock: put/move call _save while already holding the lock; several threads
        # (event worker, S3 uploader, repair worker) use the store at the same time.
        self.lock = threading.RLock()
        self.index = self._load(self.index_file)
        self.manifest = self._load(self.manifest_file)

    @staticmethod
    def _load(json_file: Path) -> dict:
        """Read a JSON dict; a missing or damaged file gives an empty dict (fresh start)."""
        try:
            return json.loads(json_file.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            return {}

    def _save(self):
        """Write index.json and manifest.json (the caller holds the lock)."""
        self.index_file.write_text(json.dumps(self.index, indent=1, ensure_ascii=False),
                                   encoding='utf-8')
        self.manifest_file.write_text(json.dumps(self.manifest, indent=1), encoding='utf-8')

    def get(self, rel):
        """Look up the baseline of a file.

        Args:
            rel: path of the file relative to the watched folder (posix style).
        Returns:
            (baseline_path, original_ext, sha256 or None), or None if there is no baseline.
        """
        with self.lock:
            entry = self.index.get(rel)
            if not entry:
                return None
            return self.dir / entry['stored'], entry['ext'], self.manifest.get(entry['stored'])

    def orig(self, rel):
        """Return the last name the file had while healthy (before a rename such as .locked)."""
        with self.lock:
            entry = self.index.get(rel) or {}
            return entry.get('orig', rel)

    def put(self, rel, src: Path, digest: str):
        """Store src as the new healthy copy of rel.

        Args:
            rel: relative path of the watched file.
            src: file to copy.
            digest: sha256 of src, recorded in the manifest.
        Note:
            The copy goes to a .tmp file first and is then renamed, so a crash never leaves
            a half-written baseline that would later look like "damaged".
        """
        with self.lock:
            entry = self.index.get(rel)
            ext = entry['ext'] if entry else src.suffix.lower().strip('.')
            stored = entry['stored'] if entry else (
                hashlib.sha1(rel.encode('utf-8')).hexdigest()[:20] + '.' + ext)
            tmp = self.dir / (stored + '.tmp')
            shutil.copy2(src, tmp)
            tmp.replace(self.dir / stored)
            self.index[rel] = {'stored': stored, 'ext': ext, 'orig': rel}
            self.manifest[stored] = digest
            self._save()

    def set_sha(self, rel, digest):
        """Record a new hash after a baseline was repaired from S3."""
        with self.lock:
            entry = self.index.get(rel)
            if entry:
                self.manifest[entry['stored']] = digest
                self._save()

    def move(self, src_rel, dst_rel):
        """Follow a rename: the baseline of src_rel now belongs to dst_rel.

        The 'orig' field keeps the name from before the rename, so a restore can put the
        healthy copy back under its original name (report.docx, not report.docx.locked).
        """
        with self.lock:
            if src_rel in self.index and dst_rel != src_rel:
                entry = self.index.pop(src_rel)
                entry.setdefault('orig', src_rel)          # old entries without 'orig'
                self.index[dst_rel] = entry
                self._save()

    def orphan_for(self, rel, root: Path):
        """Find the baseline of a renamed file whose original is gone.

        Args:
            rel: relative path of a new file such as report.pdf.locked.
            root: the watched folder.
        Returns:
            The relative path that has the longest matching baseline (report.pdf), or None.
            Ransomware often writes a new file and deletes the original, so no rename event
            links the two; the name prefix is the only clue.
        """
        with self.lock:
            matches = [k for k in self.index if rel.startswith(k + '.') and not (root / k).exists()]
            return max(matches, key=len, default=None)
