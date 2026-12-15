"""Write every RANSDET log into one place: the logs folder of the project.

Files (the folder comes from ``logs_dir`` in config/config.json):
  detections.log   the model's verdict for every checked file (healthy / encrypted)
  alerts.log       burst alerts, process containment, files that looked encrypted on first sight
  restore.log      every restore (automatic by the monitor, manual by restore.py) and its source
  s3_backup.log    every upload to S3 (success / failure)
  baseline.log     local healthy copies (baselines) repaired from S3

One line per event:
  2026-12-20 21:19:22 | <folder> | <ACTION> | <RESULT> | <file> | <details>
<folder> is the watched folder's name (or the tool name, e.g. restore.py, for manual actions).
"""
import threading
from datetime import datetime

from src.config import path

LOG_DIR = path("logs_dir")
KINDS = ("detections", "alerts", "restore", "s3_backup", "baseline")

# Several threads (worker, S3 uploader, repair worker) log at once; the lock keeps lines whole.
_lock = threading.Lock()


def _clean(value) -> str:
    """Make a value safe for a one-line, pipe-separated log record.

    Args:
        value: any object; it is converted with str().
    Returns:
        The text without line breaks; '|' becomes '/' because '|' separates the columns
        (restore.py parses this file back).
    """
    return str(value).replace("\r", " ").replace("\n", " ").replace("|", "/")


def format_line(when: datetime, where, action, result, file="", details="") -> str:
    """Build one log line.

    Args:
        when: time of the event.
        where: watched folder name or tool name.
        action: what happened, e.g. RESTORE.
        result: outcome, e.g. OK or FAILED.
        file: file the event is about (optional).
        details: free text (optional).
    Returns:
        The line, ending with a newline.
    """
    return " | ".join([when.strftime("%Y-%m-%d %H:%M:%S"), _clean(where), _clean(action),
                       _clean(result), _clean(file), _clean(details)]) + "\n"


def write(kind, where, action, result, file="", details=""):
    """Append one line to logs/<kind>.log.

    Args:
        kind: one of KINDS.
        where, action, result, file, details: see format_line().
    Raises:
        ValueError: if kind is not one of KINDS (a programming error, so it fails loudly).
    Note:
        An OS error (disk full, locked file) is swallowed on purpose: a logging problem must
        never stop the monitor while it is protecting files.
    """
    if kind not in KINDS:
        raise ValueError("unknown log kind: %s" % kind)
    try:
        with _lock:
            LOG_DIR.mkdir(parents=True, exist_ok=True)
            with open(LOG_DIR / ("%s.log" % kind), "a", encoding="utf-8") as handle:
                handle.write(format_line(datetime.now(), where, action, result, file, details))
    except OSError:
        pass
