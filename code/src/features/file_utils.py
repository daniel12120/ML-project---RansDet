"""Shared helpers: supported file types and SHA-256.

Used by src/core/predict.py, src/agent/Monitor.py and build_dataset.py, so training and
runtime agree on what a "supported type" is (there is only this one definition).
"""
import hashlib
from pathlib import Path
from typing import Optional

SUPPORTED_EXTENSIONS = {
    '.pdf', '.docx', '.doc', '.xlsx', '.xls', '.pptx', '.ppt',
    '.txt', '.log', '.csv', '.json', '.xml', '.md', '.ipynb',
    '.jpg', '.jpeg', '.png', '.zip',
}

# Read size for hashing: large enough to be fast, small enough to keep memory flat.
HASH_CHUNK = 1 << 20


def normalize_type(ext: str) -> str:
    """Normalise a file extension to the type name used by the model.

    Args:
        ext: extension with or without dot, any case ('.JPEG', 'Docx').
    Returns:
        lower-case type without dot; 'jpeg' becomes 'jpg' ('.JPEG' -> 'jpg').
    """
    ext = ext.lower().strip().strip('.')
    return 'jpg' if ext == 'jpeg' else ext


def supported_type(ext: Optional[str]) -> Optional[str]:
    """Return the normalised type if the extension is supported, else None.

    Args:
        ext: '.pdf' or 'pdf' (None or '' means "no extension").
    Returns:
        type such as 'pdf' or 'jpg', or None when unsupported.
    """
    if not ext:
        return None
    t = normalize_type(ext)
    return t if ('.' + t) in SUPPORTED_EXTENSIONS or t == 'jpg' else None


def sha256_file(path) -> str:
    """Compute the SHA-256 of a file, reading it in chunks.

    Args:
        path: file path (str or Path).
    Returns:
        64-character hex digest.
    Raises:
        FileNotFoundError: if the file does not exist.
    """
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError('file not found: %s' % file_path)
    digest = hashlib.sha256()
    with open(file_path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(HASH_CHUNK), b''):
            digest.update(chunk)
    return digest.hexdigest()
