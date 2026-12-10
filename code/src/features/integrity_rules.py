"""Data-integrity rules applied together with the model.

append_only: the new file is the baseline exactly (byte for byte) plus extra bytes at the end.
  * This is what a PDF incremental save looks like (comments, signatures, form filling),
    and log files too.
  * Not a single original byte changed, so the file cannot have been damaged,
    even if the appended part looks unusual. => NORMAL regardless of the model score.
  * Any change anywhere in the original (first byte, middle, end) disables the rule and
    the decision goes back to the model, so detection of full or partial encryption is
    not weakened.
"""
from pathlib import Path

CHUNK = 1 << 20


def append_only_bytes(old: bytes, new: bytes) -> bool:
    """Check whether new equals old plus extra bytes at the end.

    Args:
        old: baseline file bytes.
        new: current file bytes.
    Returns:
        True only if old is non-empty, new is strictly longer and starts with all of old.
        An empty baseline never qualifies (nothing proves the data is intact).
    """
    return 0 < len(old) < len(new) and new[:len(old)] == old


def append_only_files(old_path, new_path) -> bool:
    """Same check as append_only_bytes on files, without loading them fully into memory.

    Args:
        old_path: baseline file path.
        new_path: current file path.
    Returns:
        bool, see append_only_bytes.
    Raises:
        FileNotFoundError: if either file is missing.
    """
    old_path, new_path = Path(old_path), Path(new_path)
    for file_path in (old_path, new_path):
        if not file_path.is_file():
            raise FileNotFoundError('file not found: %s' % file_path)
    n_old, n_new = old_path.stat().st_size, new_path.stat().st_size
    if not (0 < n_old < n_new):
        return False
    with open(old_path, 'rb') as old_file, open(new_path, 'rb') as new_file:
        while True:
            old_chunk = old_file.read(CHUNK)
            if not old_chunk:
                return True
            if new_file.read(len(old_chunk)) != old_chunk:
                return False


def apply_rules(score: float, append_only: bool):
    """Apply the integrity rules to a model score.

    Args:
        score: model probability of ransomware, in [0, 1].
        append_only: result of append_only_bytes / append_only_files.
    Returns:
        (score after rules, rule name or None). append_only forces the score to 0.0.
    Raises:
        ValueError: if score is outside [0, 1].
    """
    if not 0.0 <= score <= 1.0:
        raise ValueError('score must be in [0, 1], got %r' % (score,))
    if append_only:
        return 0.0, 'append_only'
    return score, None
