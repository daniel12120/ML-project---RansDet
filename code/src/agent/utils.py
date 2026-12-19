"""Small helpers shared by the monitor modules (clock, file filters, retry, action log)."""
import time
from datetime import datetime
from pathlib import Path

from src.core import ransdet_log
from src.features.file_utils import SUPPORTED_EXTENSIONS

IGNORED_PREFIXES = ('~$', '.~lock')     # Office temporary / lock files
RESTORE_TMP = '.ransdet-restore.tmp'    # ends with .tmp => ignored by the monitor

# Which log file each action goes to (logs/<kind>.log).
ACTION_LOG = {'S3_BACKUP': 's3_backup', 'RESTORE': 'restore', 'BASELINE_REPAIR': 'baseline',
              'BURST_ALERT': 'alerts', 'CONTAIN': 'alerts', 'FIRST_CHECK': 'alerts'}


def clock() -> str:
    """Return the current time as HH:MM:SS for console messages."""
    return datetime.now().strftime('%H:%M:%S')


def is_supported(file_path: Path) -> bool:
    """Return True if the file's extension is one the model was trained on."""
    return file_path.suffix.lower() in SUPPORTED_EXTENSIONS


def retry(action, tries=10, delay=0.3):
    """Call action() again while Windows reports the file as locked.

    Args:
        action: function without arguments.
        tries: maximum number of calls.
        delay: seconds between calls.
    Returns:
        Whatever action() returns.
    Raises:
        PermissionError: if the file is still locked after the last try.
    Note:
        Antivirus and Office keep a file open for a moment after writing it, so a first
        PermissionError is normal and not a real failure.
    """
    for attempt in range(tries):
        try:
            return action()
        except PermissionError:
            if attempt == tries - 1:
                raise
            time.sleep(delay)


class ActionLog:
    """Writes the monitor's actions to the right log file with the watched folder's name."""

    def __init__(self, folder_name: str):
        """Remember the watched folder's name (the 'where' column of every line).

        Args:
            folder_name: name of the watched folder.
        """
        self.folder_name = folder_name

    def __call__(self, action, file, result, details=''):
        """Write one line.

        Args:
            action: key of ACTION_LOG (unknown actions go to alerts.log).
            file: file (or ';'-joined files) the action is about.
            result: outcome text, e.g. OK / FAILED.
            details: free text.
        """
        ransdet_log.write(ACTION_LOG.get(action, 'alerts'), self.folder_name, action, result,
                          file, details)
