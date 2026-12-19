"""Burst detection: many SUSPICIOUS verdicts in a short time mean an attack is running."""
import time
from collections import deque

# After a burst alert, wait this long with no new encryption before downloading from S3.
REPAIR_QUIET_SEC = 60


class BurstDetector:
    """Aggregates the model's SUSPICIOUS verdicts (it never judges files itself)."""

    def __init__(self, count: int, window: float):
        """Set the alert rule.

        Args:
            count: alert when this many files are predicted SUSPICIOUS ...
            window: ... within this many seconds.
        """
        self.count = count
        self.window = window
        self.recent = deque()        # (time, rel) of the latest SUSPICIOUS verdicts
        self.last_burst = 0.0        # time of the last alert (an attack may still be running)

    def record(self, rel: str, now: float = None):
        """Add one SUSPICIOUS verdict.

        Args:
            rel: relative path of the file.
            now: time in seconds (default: time.time()); a parameter so tests can fake it.
        Returns:
            Sorted list of the files in the burst if the alert fires, otherwise None.
        """
        now = time.time() if now is None else now
        self.recent.append((now, rel))
        while self.recent and now - self.recent[0][0] > self.window:
            self.recent.popleft()
        if len(self.recent) < self.count:
            return None
        files = sorted({r for _, r in self.recent})
        self.last_burst = now          # baseline repairs from S3 wait until it is quiet
        self.recent.clear()            # the next alert needs N new verdicts
        return files

    def attack_running(self) -> bool:
        """Return True if the last burst alert was less than REPAIR_QUIET_SEC ago.

        Used to postpone S3 repairs: a copy downloaded now could be encrypted again a
        moment later, and we would overwrite the good baseline with nothing gained.
        """
        return time.time() - self.last_burst < REPAIR_QUIET_SEC
