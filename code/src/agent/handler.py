"""The watchdog event handler: turns file-system events into scheduled checks."""
import glob
import time
from pathlib import Path

from watchdog.events import FileSystemEventHandler

from src.agent.utils import clock


class Handler(FileSystemEventHandler):
    """Forwards created / modified / moved / deleted events to the monitor engine."""

    def __init__(self, mon):
        """Args:
            mon: the RansdetMonitor engine.
        """
        self.mon = mon

    def on_created(self, event):
        """Schedule a check for a new file."""
        if not event.is_directory and not self.mon.ignored(event.src_path):
            self.mon.schedule(event.src_path, 'CREATED')

    def on_modified(self, event):
        """Schedule a check for a changed file."""
        if not event.is_directory and not self.mon.ignored(event.src_path):
            self.mon.schedule(event.src_path, 'MODIFIED')

    def on_moved(self, event):
        """Move the baseline along with a renamed file, then schedule a check.

        The baseline must follow the rename first; otherwise report.docx.locked would look
        like a brand new file with no history and ransomware would get a free pass.
        """
        if event.is_directory or self.mon.ignored(event.dest_path):
            return
        if not self.mon.ignored(event.src_path):
            self.mon.store.move(self.mon.rel(event.src_path), self.mon.rel(event.dest_path))
        self.mon.schedule(event.dest_path, 'RENAMED_OR_MOVED')

    def on_deleted(self, event):
        """Report a deleted file (its baseline is kept) and re-check its renamed siblings."""
        if event.is_directory or self.mon.ignored(event.src_path):
            return
        deleted = Path(event.src_path).resolve()
        if self.mon.quiet_deletes.pop(str(deleted), 0) > time.time():   # caused by our own restore
            return
        print("[%s] DELETED  %s (baseline kept for recovery)\n" % (clock(), self.mon.rel(deleted)))
        self._recheck_siblings(deleted)

    def _recheck_siblings(self, deleted: Path):
        """Schedule report.pdf.* after report.pdf was deleted.

        Ransomware often writes report.pdf.locked first and then deletes report.pdf, so the
        new file is compared with the baseline of the deleted one (see orphan_for).
        """
        try:
            for sibling in deleted.parent.glob(glob.escape(deleted.name) + '.*'):
                if sibling.is_file():
                    self.mon.schedule(sibling, 'CREATED')
        except OSError:
            pass
