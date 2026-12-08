"""Helpers shared by the edit generators and the other tools (standard library only).

This module must stay free of heavy imports: lo_edit.py runs under LibreOffice's bundled Python,
which has no numpy/pandas/sklearn.
"""
import csv
import hashlib
import re
from pathlib import Path

# Words used to build fake sentences / comments in the generated edits.
WORDS = ('report data value total update review meeting project result note change '
         'budget plan team client figure section summary draft final version table').split()
EDIT_KINDS = ('small', 'medium', 'large', 'resave')
OFFICE_TYPES = ('docx', 'xlsx', 'pptx')
# NapierOne names every file "NNNN-<type>.<ext>"; NNNN is the sequence number of the original.
SEQ_PATTERN = re.compile(r'^(\d{4})-')
MANIFEST_BAD_SHOWN = 10


def sha256_file(path):
    """Return the SHA-256 hex digest of a file, read in 1 MiB chunks.

    Args:
        path: file to hash.
    Returns:
        64-character hex string.
    Raises:
        OSError: if the file cannot be read.
    """
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        # Chunked: sample files can be large and many are hashed.
        for chunk in iter(lambda: handle.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def seq_number(name):
    """Return the NapierOne sequence number at the start of a file name, or None."""
    match = SEQ_PATTERN.match(name)
    return int(match.group(1)) if match else None


def seq_in_range(name, low=None, high=None):
    """Tell whether a file's sequence number lies in [low, high] (None = open end).

    Args:
        name: file name.
        low, high: bounds or None.
    Returns:
        True if accepted. Names without a sequence number pass only when no bound is set, so
        a bounded run can never silently include files of unknown origin.
    """
    number = seq_number(name)
    if number is None:
        return low is None and high is None
    return (low is None or number >= low) and (high is None or number <= high)


def fake_line(rng, words=WORDS, n_words=None):
    """Build one capitalised fake sentence from the word list.

    Args:
        rng: random.Random instance (seeded by the caller for reproducibility).
        words: vocabulary.
        n_words: fixed length, or None for 6-16 words.
    Returns:
        sentence ending in a full stop.
    """
    count = n_words or rng.randint(6, 16)
    return ' '.join(rng.choice(words) for _ in range(count)).capitalize() + '.'


def add_selection_arguments(parser, default_types=None):
    """Add the file-selection options every generator shares to an argparse parser.

    Args:
        parser: argparse.ArgumentParser.
        default_types: default for --types (None = option not added).
    """
    parser.add_argument('--src', required=True, help='folder with the original files (unchanged)')
    parser.add_argument('--out', required=True)
    parser.add_argument('--max-files', type=int, default=0)
    parser.add_argument('--seq-min', type=int, default=None,
                        help='only files with sequence number >= this')
    parser.add_argument('--seq-max', type=int, default=None,
                        help='only files with sequence number <= this')
    if default_types is not None:
        parser.add_argument('--types', nargs='+', default=list(default_types))


def select_files(src, suffixes, seq_min=None, seq_max=None, max_files=0):
    """List the source files an edit generator should process.

    Args:
        src: folder searched recursively.
        suffixes: accepted extensions without the dot, lower case.
        seq_min, seq_max: NapierOne sequence bounds or None.
        max_files: keep only the first N (0 = all).
    Returns:
        sorted list of Paths.
    Raises:
        FileNotFoundError: if src is not a folder.
        ValueError: if nothing matches (a silent empty run would hide a wrong path).
    """
    src = Path(src)
    if not src.is_dir():
        raise FileNotFoundError('source folder not found: %s' % src)
    files = sorted(p for p in src.rglob('*')
                   if p.is_file() and p.suffix.lower().lstrip('.') in suffixes
                   and not p.name.startswith('~$')       # Office lock files
                   and seq_in_range(p.name, seq_min, seq_max))
    if max_files:
        files = files[:max_files]
    if not files:
        raise ValueError('No %s files in %s' % (sorted(suffixes), src))
    return files


def manifest_row(prev, root, rel, ext, kind, step, tool, edited):
    """Create one manifest row in the shared format (status starts as "ok").

    Args:
        prev: baseline file of this step (the previous save, or the original for step 1).
        root: the very first original of the chain.
        rel: path of the original relative to the source folder.
        ext: file type.
        kind: edit level.
        step: save number within the chain.
        tool: application that made the edit.
        edited: path of the edited file.
    Returns:
        dict with the columns the evaluation scripts read.
    """
    return dict(original=str(Path(prev).resolve()), root=str(Path(root).resolve()),
                rel=Path(rel).as_posix(), ftype=ext, kind=kind, step=step, tool=tool,
                edited=str(Path(edited).resolve()) if edited else '', status='ok', error='')


def write_manifest(rows, out_dir):
    """Write manifest.csv and print how many rows were fine.

    Args:
        rows: list of manifest dicts (non-empty).
        out_dir: output folder.
    Raises:
        ValueError: if there are no rows (the evaluation could not use an empty manifest).
    """
    if not rows:
        raise ValueError('no manifest rows were produced')
    target = Path(out_dir) / 'manifest.csv'
    with open(target, 'w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    bad = [r for r in rows if r['status'] != 'ok']
    print('Done: %d ok | %d problems -> %s' % (len(rows) - len(bad), len(bad), target))
    for row in bad[:MANIFEST_BAD_SHOWN]:
        print('   ', row['status'], row['kind'], row['rel'], row['error'][:120])
