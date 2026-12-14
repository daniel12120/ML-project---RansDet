"""RANSDET file-level classifier: compares a current file with its trusted copy (baseline).

States:
  NORMAL            the change looks like a normal edit
  SUSPICIOUS        the change looks like encryption (score >= threshold)
  BASELINE_MISSING  no trusted copy -> no comparison (a file is never compared with itself)
  INVALID_BASELINE  the baseline is the current file itself, or its hash does not match the manifest
  UNKNOWN           unsupported type, unreadable file, or feature extraction failed

Note: a per-file verdict does not tell which process changed the file, and it does
not replace the protection given by the version store.

The model file is not stored in git. Create it first with:  python -m src.ml.train_model

Examples:
    python -m src.core.predict --current report.pdf \
        --baseline version_store/original_versions/report.pdf
    python -m src.core.predict --current-dir "Data/Extra Originals" \
        --baseline-dir "Data/Original Files" --expect normal

Ransomware that appends its own extension (report.docx -> report.docx.LOCKED or
0101-docx.docx.D71E23...) is handled: the file is matched to the baseline whose name it starts
with, and the file type is taken from the baseline. --baseline-dir accepts several folders.

NapierOne example (one family against the four original folders, files 0101-0143 only):
    python -m src.core.predict \
        --current-dir external/napierone/extracted/NapierOne__Data__EXTRA__CLOP-small
        --baseline-dir external/napierone/extracted/NapierOne__Data__DOCX__DOCX-small
                       external/napierone/extracted/NapierOne__Data__XLSX__XLSX-small
        --types docx xlsx --seq-min 101 --seq-max 143 --expect encrypted --csv clop.csv
"""
import os

# One BLAS thread: much less memory, same results (avoids "OpenBLAS memory allocation failed").
# Must be set before numpy is imported, which is why the imports below carry noqa: E402.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse  # noqa: E402
import csv  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
from collections import Counter  # noqa: E402
from pathlib import Path  # noqa: E402

import joblib  # noqa: E402
import numpy as np  # noqa: E402

from src.config import path  # noqa: E402
from src.features.content_features import (  # noqa: E402
    INVALID,
    VALID,
    deep_structure,
    extract_all_features,
    to_model_vector,
)
from src.features.file_utils import sha256_file, supported_type  # noqa: E402
from src.features.integrity_rules import append_only_files, apply_rules  # noqa: E402

# Main model (44 features). Note: src/ml/train_model.py overwrites this file when it is run.
MODEL_PATH = path("model_file")
DEFAULT_BASELINE_DIR = path("version_store_dir") / "original_versions"
MANIFEST_NAME = "manifest.json"
# Keys every model bundle must contain (written by src/ml/train_model.py).
REQUIRED_BUNDLE_KEYS = ("model", "features", "threshold", "model_name")

# Without pikepdf + pypdf every PDF looks "broken" to the feature code, so PDFs are not judged.
_PDF_LIBS_OK = all(importlib.util.find_spec(m) for m in ("pikepdf", "pypdf"))

NORMAL, SUSPICIOUS = 'NORMAL', 'SUSPICIOUS'
BASELINE_MISSING, INVALID_BASELINE, UNKNOWN = 'BASELINE_MISSING', 'INVALID_BASELINE', 'UNKNOWN'
CLEAN, LOOKS_ENCRYPTED = 'CLEAN', 'LOOKS_ENCRYPTED'


class ModelNotFoundError(FileNotFoundError):
    """The trained model file does not exist (model files are not kept in git)."""


def check_bundle(bundle) -> None:
    """Fail loudly if a loaded model bundle is not what the code expects.

    Args:
        bundle: the object returned by joblib.load().
    Raises:
        ValueError: if bundle is not a dict or lacks one of REQUIRED_BUNDLE_KEYS. A silently
            wrong bundle would give wrong verdicts, so we stop here with the missing names.
    """
    if not isinstance(bundle, dict):
        raise ValueError("model file is not a bundle (dict); train it again: "
                         "python -m src.ml.train_model")
    missing = [k for k in REQUIRED_BUNDLE_KEYS if k not in bundle]
    if missing:
        raise ValueError("model bundle is missing the key(s) %s; train it again: "
                         "python -m src.ml.train_model" % ", ".join(missing))


def load_bundle(model_path=MODEL_PATH):
    """Load the trained model bundle and check it.

    Args:
        model_path: path of the .joblib file (default: model_file from config).
    Returns:
        dict with the keys model, features, threshold, model_name (and optionally trained_on).
    Raises:
        ModelNotFoundError: if the file does not exist (tells the user how to train it).
        ValueError: if the bundle lacks an expected key.
    """
    model_path = Path(model_path)
    if not model_path.is_file():
        raise ModelNotFoundError(
            "Model file not found: %s\nModel files are not stored in git. "
            "Train it first with:  python -m src.ml.train_model" % model_path)
    bundle = joblib.load(str(model_path))
    check_bundle(bundle)
    print("[OK] Model loaded: %s (%s, trained on %s) | threshold = %.2f\n" % (
        bundle['model_name'], model_path.name, bundle.get('trained_on', '?'), bundle['threshold']))
    return bundle


def baseline_problem(current: Path, baseline):
    """Tell whether the baseline can be used for a comparison.

    Args:
        current: the file being judged.
        baseline: path of the trusted copy, or None.
    Returns:
        None if usable, otherwise BASELINE_MISSING or INVALID_BASELINE.
    """
    if baseline is None:
        return BASELINE_MISSING
    base = Path(baseline)
    if not base.is_file():
        return BASELINE_MISSING
    try:
        if os.path.samefile(str(base), str(current)):   # same file (also via symlink / hardlink)
            return INVALID_BASELINE
    except OSError:
        pass
    manifest = base.parent / MANIFEST_NAME
    if manifest.is_file():
        try:
            expected = json.loads(manifest.read_text(encoding='utf-8')).get(base.name)
        except (OSError, ValueError):
            expected = None
        # A hash mismatch means the "healthy" copy was itself modified (maybe by ransomware).
        if expected is not None and expected != sha256_file(base):
            return INVALID_BASELINE
    return None


def get_file_type(current: Path, baseline):
    """Find the real file type.

    Args:
        current: the current file (its name may carry a ransomware extension).
        baseline: the baseline path or None.
    Returns:
        Normalized type such as 'pdf', or None if neither name has a supported extension.
    Note:
        The baseline name is the fallback because ransomware renames the encrypted file.
    """
    for candidate in (current, baseline):
        ext = supported_type(Path(candidate).suffix) if candidate else None
        if ext:
            return ext
    return None


def _content_check(feats):
    """Shadow signal (OOXML only): readability of the content. Logged, never overrides the model.

    Args:
        feats: the feature dict from extract_all_features().
    Returns:
        Short text describing the content.
    """
    if feats['ci_is_ooxml_zip'] < 1 or feats['ci_xml_parse_fail_ratio'] > 0:
        return 'UNREADABLE (parts do not open/parse)'
    if feats['ci_xml_entropy_max'] >= 7 or feats['ci_text_entropy_after'] >= 6.5:
        return 'READABLE but high-entropy text (possible encrypted content)'
    return 'content readable'


def _empty_result(current: Path, baseline) -> dict:
    """Result dict with every key present and state UNKNOWN (callers rely on the keys)."""
    return dict(file=current.name, baseline=None if baseline is None else str(baseline),
                state=UNKNOWN, score=None, model_score=None, rule=None, content_check=None,
                identical=None, error=None)


def _same_content(current: Path, baseline) -> bool:
    """True if both files are byte-identical (size first, because hashing is slower)."""
    return (current.stat().st_size == Path(baseline).stat().st_size
            and sha256_file(current) == sha256_file(baseline))


def classify(current, baseline, bundle, file_type=None, return_features=False):
    """Compare `current` with `baseline` and return a dict with the verdict.

    Args:
        current: path of the file to judge.
        baseline: path of the trusted copy (None -> BASELINE_MISSING).
        bundle: model bundle from load_bundle() (not used when the baseline is unusable).
        file_type: the file's real type (e.g. 'pdf'). The monitor passes it for renamed files;
            when not given, it is detected from the file name or the baseline name.
        return_features: also put the extracted features in res['features'].
    Returns:
        dict with file, baseline, state, score, model_score, rule, content_check, identical, error.
    Note:
        Never raises for a bad file: failures go to res['error'] and the state stays UNKNOWN.
    """
    current = Path(current)
    res = _empty_result(current, baseline)
    problem = baseline_problem(current, baseline)
    if problem:
        res['state'] = problem
        return res
    ext = supported_type(file_type) if file_type else get_file_type(current, baseline)
    if ext is None:
        res['error'] = 'unsupported type'
        return res
    if ext == 'pdf' and not _PDF_LIBS_OK:
        res['error'] = 'pikepdf/pypdf not installed (pip install -r requirements.txt)'
        return res
    try:
        res['identical'] = _same_content(current, baseline)
    except OSError:
        pass
    try:
        feats = extract_all_features(str(baseline), str(current), ext)
        if return_features:
            res['features'] = {k: float(v) for k, v in feats.items()
                               if isinstance(v, (int, float, np.integer, np.floating))}
        vector = to_model_vector(feats, bundle['features']).reshape(1, -1)
        score = float(bundle['model'].predict_proba(vector)[0, 1])
    except Exception as e:   # feature code reads untrusted, possibly broken files
        res['error'] = '%s: %s' % (type(e).__name__, e)
        return res
    res['model_score'] = score
    if ext in ('docx', 'xlsx', 'pptx'):
        res['content_check'] = _content_check(feats)
    try:
        appended = append_only_files(baseline, current)
    except OSError:
        appended = False
    score, res['rule'] = apply_rules(score, appended)
    res['score'] = score
    res['state'] = SUSPICIOUS if score >= bundle['threshold'] else NORMAL
    return res


def check_new_file(file_path):
    """Check a file seen for the first time, when there is no baseline to compare with.

    The model cannot run without a baseline, so this uses only the structure check
    (deep_structure): does the PDF open, does the docx/xlsx/zip unpack, are the PNG/JPG
    intact, is the text real text and not random bytes.

    Args:
        file_path: path of the new file.
    Returns:
        (state, reason) where state is CLEAN (structure sound), LOOKS_ENCRYPTED (structure
        broken: probably encrypted before monitoring started) or UNKNOWN (cannot decide:
        unsupported type, password-protected file, missing library).
    """
    file_path = Path(file_path)
    ext = supported_type(file_path.suffix)
    if ext is None:
        return UNKNOWN, 'unsupported type'
    try:
        data = file_path.read_bytes()
    except OSError as e:
        return UNKNOWN, 'cannot read: %s' % e
    if not data:
        return CLEAN, 'empty file'          # e.g. a new empty .docx made from the Explorer menu
    status, ratio = deep_structure(data, ext)
    if status == VALID:
        return CLEAN, 'structure ok'
    if status == INVALID:
        return LOOKS_ENCRYPTED, ('the %s structure is broken (damaged share %.0f%%)'
                                 % (ext, ratio * 100))
    return UNKNOWN, 'structure could not be checked'


_SEQ = re.compile(r'^(\d+)-')


def index_baselines(baseline_dirs):
    """Index the baseline folders by lower-case file name.

    Args:
        baseline_dirs: iterable of folder paths.
    Returns:
        dict name -> Path (the first folder wins on a clash). Missing folders only warn.
    """
    idx = {}
    for folder in baseline_dirs:
        folder = Path(folder)
        if not folder.is_dir():
            print("[warning] baseline folder not found: %s" % folder)
            continue
        for item in folder.iterdir():
            if item.is_file() and item.name != MANIFEST_NAME:
                idx.setdefault(item.name.lower(), item)
    return idx


def match_baseline(name, idx):
    """Find the baseline for a (possibly renamed) file name.

    Args:
        name: file name, e.g. report.docx.LOCKED.
        idx: result of index_baselines().
    Returns:
        The baseline Path, or None. Exact name first, then extensions are stripped from the end.
    """
    candidate = name.lower()
    while True:
        if candidate in idx:
            return idx[candidate]
        if '.' not in candidate:
            return None
        candidate = candidate.rsplit('.', 1)[0]


def _in_sequence(name, seq_min, seq_max):
    """True if the number the name starts with is within the limits (None = no limit)."""
    if seq_min is None and seq_max is None:
        return True
    match = _SEQ.match(name)
    if not match:
        return False
    number = int(match.group(1))
    return (seq_min is None or number >= seq_min) and (seq_max is None or number <= seq_max)


def _collect_pairs(current_dir, idx, types, seq_min, seq_max):
    """Return (file, baseline or None) for every file in current_dir that passes the filters."""
    pairs = []
    for item in sorted(current_dir.iterdir()):
        if not item.is_file() or item.name == MANIFEST_NAME:
            continue
        base = match_baseline(item.name, idx)
        if types and get_file_type(item, base) not in types:
            continue
        if _in_sequence(item.name, seq_min, seq_max):
            pairs.append((item, base))
    return pairs


def _print_folder_row(name, r):
    """Print one line of folder mode: state, file name, score, rule and error."""
    score = '' if r['score'] is None else ' (%.3f)' % r['score']
    if r['rule']:
        score += '  [%s: model=%.3f]' % (r['rule'], r['model_score'])
    if r['identical']:
        score += '  [identical to baseline]'
    err = '  [%s]' % r['error'] if r['error'] else ''
    print("  %-17s %-50s%s%s" % (r['state'], name[:50], score, err))


def _print_accuracy(results, expect, want):
    """Print the share of compared files whose state is `want`, overall and per file type."""
    scored = [r for r in results if r['state'] in (NORMAL, SUSPICIOUS)]
    if expect == 'encrypted':
        compared = len(scored)
        scored = [r for r in scored if not r['identical']]
        same = compared - len(scored)
        if same:
            print("  %d file(s) are byte-identical to the baseline (not encrypted) "
                  "-> left out below" % same)
    if not scored:
        return
    ok = sum(r['state'] == want for r in scored)
    print("  Expected %s: %d/%d correct = %.1f%%  (of the files actually compared)" % (
        expect.upper(), ok, len(scored), ok / len(scored) * 100))
    by_type = Counter(r['type'] for r in scored)
    if len(by_type) > 1:
        correct = Counter(r['type'] for r in scored if r['state'] == want)
        for file_type, total in sorted(by_type.items()):
            print("    %-5s %d/%d = %.1f%%" % (file_type, correct[file_type], total,
                                              correct[file_type] / total * 100))


def _save_csv(csv_path, results):
    """Write every result row to a CSV file."""
    keys = ['file', 'type', 'baseline', 'state', 'score', 'model_score', 'rule', 'identical',
            'content_check', 'error']
    with open(csv_path, 'w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=keys, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(results)
    print("  Results saved to %s" % csv_path)


def _print_folder_header(current_dir, pairs, baseline_dirs, types, seq_min, seq_max):
    """Print the banner of folder mode (folders and active filters)."""
    print("=" * 70)
    print("Current : %s  (%d files)" % (current_dir, len(pairs)))
    print("Baseline: %s" % ' | '.join(str(d) for d in baseline_dirs))
    if types or seq_min is not None or seq_max is not None:
        print("Filter  : types=%s  sequence=%s-%s" % (','.join(types) if types else 'all',
                                                       seq_min or 'any', seq_max or 'any'))
    print("=" * 70)


def run_folder(current_dir, baseline_dirs, expect, bundle, types=None, seq_min=None, seq_max=None,
               csv_path=None, quiet=False):
    """Classify every file of a folder against its baseline and print a summary.

    Args:
        current_dir: folder with the files to judge.
        baseline_dirs: list of folders with the trusted copies.
        expect: 'normal', 'encrypted' or None; adds an accuracy line when given.
        bundle: model bundle from load_bundle().
        types: only these file types (None = all).
        seq_min, seq_max: only names starting with a number inside this range.
        csv_path: if given, every result is saved there.
        quiet: with expect, print only the files that do not match the expectation.
    Returns:
        None (prints to the console).
    """
    current_dir = Path(current_dir)
    pairs = _collect_pairs(current_dir, index_baselines(baseline_dirs), types, seq_min, seq_max)
    _print_folder_header(current_dir, pairs, baseline_dirs, types, seq_min, seq_max)
    want = None                       # the state every file should have, when --expect is given
    if expect:
        want = SUSPICIOUS if expect == 'encrypted' else NORMAL
    counts, results = Counter(), []
    for item, base in pairs:
        r = classify(item, base, bundle)
        r['type'] = get_file_type(item, base)
        results.append(r)
        counts[r['state']] += 1
        if quiet and r['state'] == want:
            continue
        _print_folder_row(item.name, r)
    print("\nSummary:", dict(counts))
    decided = counts[NORMAL] + counts[SUSPICIOUS]
    skipped = len(pairs) - decided
    if skipped:
        print("  (%d file(s) not counted: BASELINE_MISSING / INVALID_BASELINE / UNKNOWN)" % skipped)
    if expect and decided:
        _print_accuracy(results, expect, want)
    if csv_path:
        _save_csv(csv_path, results)


def _fmt_score(value):
    """Format a score with 3 decimals, or '-' when there is none."""
    return '-' if value is None else '%.3f' % value


def print_result(r, baseline, bundle):
    """Print a readable summary of one classify() result.

    Args:
        r: dict returned by classify().
        baseline: baseline path shown to the user (or None).
        bundle: model bundle (only its threshold is shown).
    """
    print("=" * 70)
    print("  File        : %s" % r['file'])
    print("  Baseline    : %s" % (baseline or '-'))
    print("  Verdict     : %s" % r['state'])
    print("  Score       : %s   (threshold %.2f; SUSPICIOUS if score >= threshold)" % (
        _fmt_score(r['score']), bundle['threshold']))
    if r['rule']:
        print("  Rule        : %s  (model score was %s; original bytes are intact)" % (
            r['rule'], _fmt_score(r['model_score'])))
    if r['content_check']:
        print("  Content     : %s  (shadow signal, does not change the verdict)"
              % r['content_check'])
    if r['error']:
        print("  Error       : %s" % r['error'])
    print("=" * 70)


def build_parser() -> argparse.ArgumentParser:
    """Create the command-line parser (same flags as before)."""
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--current')
    ap.add_argument('--baseline')
    ap.add_argument('--current-dir')
    ap.add_argument('--baseline-dir', nargs='+', default=[str(DEFAULT_BASELINE_DIR)],
                    help='one or more folders with the trusted copies')
    ap.add_argument('--expect', choices=['normal', 'encrypted'])
    ap.add_argument('--types', nargs='+', default=None,
                    help='folder mode: only these file types, e.g. docx xlsx pptx pdf')
    ap.add_argument('--seq-min', type=int, default=None,
                    help='folder mode: only names starting with a number >= this')
    ap.add_argument('--seq-max', type=int, default=None,
                    help='folder mode: only names starting with a number <= this')
    ap.add_argument('--csv', default=None, help='folder mode: save every result to this CSV file')
    ap.add_argument('--quiet', action='store_true',
                    help='folder mode with --expect: print only the files that do NOT match')
    ap.add_argument('--model', default=str(MODEL_PATH))
    ap.add_argument('--json', action='store_true', help='print the single-file result as JSON')
    return ap


def main(argv=None):
    """Command-line entry point: judge one file (--current) and/or a folder (--current-dir).

    Args:
        argv: argument list (default: sys.argv[1:]).
    Raises:
        SystemExit: on bad arguments or when the model file is missing.
    """
    ap = build_parser()
    args = ap.parse_args(argv)
    if not args.current and not args.current_dir:
        ap.error("give --current or --current-dir")
    try:
        bundle = load_bundle(args.model)
    except (ModelNotFoundError, ValueError) as e:
        raise SystemExit("[ERROR] %s" % e)
    if args.current:
        r = classify(args.current, args.baseline, bundle)
        if args.json:
            print(json.dumps(r, indent=2, ensure_ascii=False))
        else:
            print_result(r, args.baseline, bundle)
    if args.current_dir:
        types = [t.lower().strip('.') for t in args.types] if args.types else None
        run_folder(args.current_dir, args.baseline_dir, args.expect, bundle, types=types,
                   seq_min=args.seq_min, seq_max=args.seq_max, csv_path=args.csv, quiet=args.quiet)


if __name__ == "__main__":
    main()
