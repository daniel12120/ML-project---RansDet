"""External test (no training) of the saved model on real ransomware files from NapierOne.

What is measured:
  * Positives (real): a file encrypted by a real ransomware family  <->  its original (same
    sequence number). Matching: 0001-docx.docx.XCxy  ->  0001-docx.docx   (the official notes for
    each family say the same source files were used with every family and that the originals are
    in NapierOne).
  * Negatives (simulated): the same originals with normal edits made by our simulator
    (small/medium/large/resave) + unchanged + minor_corruption. NapierOne has no real
    "normal edits".
    => Recall here is on real ransomware, but FPR is on simulated edits. The report says so
    explicitly.

Usage (from the project root):
    python -m src.ml.napierone_eval
    python -m src.ml.napierone_eval --families MAZE --no-normals       # quick test
    python -m src.ml.napierone_eval --thr 0.24 0.33 0.5
    python -m src.ml.napierone_eval --subset small --seq-min 101 --exclude-list <small_overlap.txt>

Reads from external/napierone/extracted/ and writes nothing outside the --out-dir
(default results/reports/napierone/). No file is ever executed: only bytes are read.

Note: cite the NapierOne source (Edinburgh Napier University) in any report.
"""
import argparse
import json
import random
import re
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.config import SEED, path
from src.features.content_features import extract_features_from_bytes, prepare_baseline
from src.features.encryption_simulator import make_minor_corruption, make_normal_edit
from src.ml.eval_common import (
    check_scores_frame,
    load_bundle,
    predict_scores,
    rate_table,
    require_columns,
)
from src.tools.common import seq_in_range

EXTS = ('docx', 'xlsx', 'pptx', 'pdf', 'doc', 'xls', 'ppt', 'jpeg', 'jpg')
ORIG_RE = re.compile(r'^\d{4}-.*\.(%s)$' % '|'.join(EXTS), re.I)
ENC_RE = re.compile(r'^(\d{4}-[^.]+\.(?:%s))(?:\..*)?$' % '|'.join(EXTS), re.I)
EDIT_KINDS = ('small', 'medium', 'large', 'resave')
SCORE_COLUMNS = ['original', 'ftype', 'label', 'kind', 'family', 'edit_kind', 'identical',
                 'size_old', 'size_new', 'p']
# Fallback thresholds when neither --thr nor a threshold report is available.
FALLBACK_THRESHOLDS = (0.24, 0.5)
PROGRESS_EVERY = 25


def file_ext(name):
    """Return the lower-case extension, with jpeg folded into jpg."""
    ext = name.rsplit('.', 1)[-1].lower()
    return 'jpg' if ext == 'jpeg' else ext


# =========================================================
# Indexing
# =========================================================

def index_originals(root, subset, keep):
    """Map lower-case file name -> path for every original in the chosen subset.

    Args:
        root: folder with the extracted NapierOne sets.
        subset: "tiny" or "small" (only folders ending in -<subset> are read).
        keep: predicate on a file name (sequence range / exclusion list).
    Returns:
        dict name -> Path (first occurrence wins).
    """
    index = {}
    for folder in root.iterdir():
        if (not folder.is_dir() or '__EXTRA__' in folder.name
                or not folder.name.lower().endswith('-' + subset)):
            continue
        for item in folder.iterdir():
            if item.is_file() and ORIG_RE.match(item.name) and keep(item.name):
                index.setdefault(item.name.lower(), item)
    return index


def index_encrypted(root, families, include_dups, subset, keep):
    """Map family -> [(original name, encrypted path)] for the chosen subset.

    Args:
        root: extracted NapierOne folder.
        families: set of upper-case family names or None for all.
        include_dups: also read the RANSOMWARE-* folders (usually duplicates).
        subset: "tiny" or "small".
        keep: predicate on the original name.
    Returns:
        dict family -> list of (original name lower-case, Path).
    """
    pattern = re.compile(r'^NapierOne__Data__EXTRA__(.+)-%s$' % subset)
    out = {}
    for folder in sorted(root.iterdir()):
        match = pattern.match(folder.name)
        if not (folder.is_dir() and match):
            continue
        family = match.group(1)
        if family.startswith('RANSOMWARE-') and not include_dups:
            continue
        if families and family.upper() not in families:
            continue
        items = []
        for item in folder.iterdir():
            enc = ENC_RE.match(item.name) if item.is_file() else None
            if enc and keep(enc.group(1)):
                items.append((enc.group(1).lower(), item))
        out[family] = items
    return out


def make_keep(seq_min, seq_max, exclude_list):
    """Build the file-name filter used for originals and encrypted names alike.

    Args:
        seq_min, seq_max: sequence-number bounds or None.
        exclude_list: text file with one original name per line to leave out, or None.
    Returns:
        function name -> bool.
    Raises:
        FileNotFoundError: if the exclusion list was given but does not exist.
    """
    excluded = set()
    if exclude_list:
        listing = Path(exclude_list)
        if not listing.is_file():
            raise FileNotFoundError('exclude list not found: %s' % listing)
        excluded = {ln.strip().lower() for ln in listing.read_text(encoding='utf-8').splitlines()
                    if ln.strip()}

    def keep(name):
        """True if the file passes the sequence range and is not excluded."""
        return seq_in_range(name, seq_min, seq_max) and name.lower() not in excluded
    return keep


def pair_encrypted(originals, families):
    """Group encrypted files by their original.

    Args:
        originals: dict name -> original path.
        families: output of index_encrypted.
    Returns:
        (dict original path -> [(family, encrypted path str)], number of encrypted files
        without a downloaded original).
    """
    per_original, missing = {}, 0
    for family, items in families.items():
        for original_name, enc_path in items:
            original = originals.get(original_name)
            if original is None:
                missing += 1
                continue
            per_original.setdefault(original, []).append((family, str(enc_path)))
    return per_original, missing


# =========================================================
# Worker (one per original file)
# =========================================================

def work(task):
    """Extract features for one original: its real encrypted files and its simulated normals.

    Runs in a worker process, so it takes and returns plain picklable objects.

    Args:
        task: (original path, [(family, encrypted path)], seed, make normals?).
    Returns:
        list of row dicts (one per sample); failed samples carry an "error" key.
    """
    orig_path, enc_items, seed, do_normals = task
    orig_path = Path(orig_path)
    ext = file_ext(orig_path.name)
    old = orig_path.read_bytes()
    base = prepare_baseline(old)
    rows = []

    def add(meta, new):
        """Append the feature row of old -> new (or an error row)."""
        try:
            feats = extract_features_from_bytes(old, new, ext, baseline=base)
        except Exception as exc:  # noqa: BLE001 - one bad file must not stop a 10 GB run
            rows.append(dict(meta, error='%s: %s' % (type(exc).__name__, exc)))
            return
        rows.append(dict(meta, **feats, size_old=len(old), size_new=len(new),
                         identical=bool(new == old)))

    for family, enc_path in enc_items:
        meta = dict(original=orig_path.name.lower(), ftype=ext, label=1, kind='ransomware',
                    family=family, edit_kind='real')
        try:
            new = Path(enc_path).read_bytes()
        except OSError as exc:
            rows.append(dict(meta, error=str(exc)))
            continue
        add(meta, new)

    if do_normals:
        add_simulated_normals(add, old, orig_path.name, ext, seed)
    return rows


def add_simulated_normals(add, old, name, ext, seed):
    """Add the unchanged file, the four simulated edit levels and one minor corruption.

    Args:
        add: callback add(meta, new_bytes) of the worker.
        old: bytes of the original.
        name: original file name (part of the per-sample RNG seed).
        ext: file type.
        seed: base seed; each sample gets its own deterministic Random so results do not depend
            on the order in which the worker processes the files.
    """
    meta = dict(original=name.lower(), ftype=ext, label=0, kind='normal', family='-')
    add(dict(meta, edit_kind='unchanged'), bytes(old))
    for kind in EDIT_KINDS:
        res = make_normal_edit(old, ext, kind, random.Random('%s|%s|%s' % (seed, name, kind)))
        if res:
            add(dict(meta, edit_kind=kind), res[0])
    res = make_minor_corruption(old, random.Random('%s|%s|corr' % (seed, name)))
    if res:
        add(dict(meta, edit_kind='corruption'), res[0])


# =========================================================
# Metrics
# =========================================================

def boot_ci(d, thr, n_boot=1000, seed=0):
    """95% CI at the original-file level.

    Args:
        d: table with columns original and p.
        thr: list of thresholds.
        n_boot: number of bootstrap resamples.
        seed: bootstrap seed.
    Returns:
        list of (rate, low, high), one per threshold.
    """
    if d.empty:
        return [(float('nan'),) * 3 for _ in thr]
    codes, uniq = pd.factorize(d['original'])
    n_groups = len(uniq)
    n = np.bincount(codes, minlength=n_groups).astype(float)
    hits = np.stack([np.bincount(codes, weights=(d['p'].values >= t).astype(float),
                                 minlength=n_groups) for t in thr], axis=1)
    rng = np.random.default_rng(seed)
    weights = np.stack([np.bincount(r, minlength=n_groups)
                        for r in rng.integers(0, n_groups, size=(n_boot, n_groups))]).astype(float)
    with np.errstate(divide='ignore', invalid='ignore'):
        boot = (weights @ hits) / (weights @ n)[:, None]
    point = hits.sum(0) / n.sum()
    return [(point[j], np.nanpercentile(boot[:, j], 2.5), np.nanpercentile(boot[:, j], 97.5))
            for j in range(len(thr))]


def fmt(x):
    """Format a rate with three decimals, or n/a for NaN."""
    return '%.3f' % x if x == x else ' n/a '


# =========================================================
# Setup and reports
# =========================================================

def resolve_thresholds(explicit, report_json):
    """Choose the thresholds to report.

    Args:
        explicit: thresholds from --thr or None.
        report_json: threshold_report.json of threshold_study (used only when explicit is None).
    Returns:
        sorted list of distinct thresholds.
    """
    thr = list(explicit) if explicit else list(FALLBACK_THRESHOLDS)
    if not explicit and report_json.exists():
        try:
            picks = json.loads(report_json.read_text(encoding='utf-8')).get('picks', {})
            for value in picks.values():
                if value is not None and value not in thr:
                    thr.append(float(value))
        except (OSError, ValueError):
            pass   # a damaged report must not stop the evaluation; fall back to defaults
    return sorted(set(round(t, 3) for t in thr))


def build_tasks(per_original, originals, seed, with_normals, limit):
    """Create the list of per-original tasks for the worker pool.

    Args:
        per_original: output of pair_encrypted.
        originals: dict name -> path.
        seed: simulator seed.
        with_normals: also create simulated normals.
        limit: maximum number of originals (0 = all).
    Returns:
        list of task tuples.
    """
    tasks = [(str(o), items, seed, with_normals) for o, items in per_original.items()]
    if with_normals:   # originals without encrypted files are also used as normals
        have = set(per_original)
        tasks += [(str(o), [], seed, True) for o in originals.values() if o not in have]
    return tasks[:limit] if limit else tasks


def run_tasks(tasks, workers, t0):
    """Run the tasks in parallel and print progress.

    Args:
        tasks: output of build_tasks.
        workers: number of processes.
        t0: start time for the progress line.
    Returns:
        DataFrame of all rows (including error rows).
    """
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, result in enumerate(pool.map(work, tasks, chunksize=2), 1):
            rows += result
            if i % PROGRESS_EVERY == 0 or i == len(tasks):
                print('  %d/%d (%.0fs)' % (i, len(tasks), time.time() - t0), flush=True)
    return pd.DataFrame(rows)


def drop_failed(df):
    """Report samples whose feature extraction failed and drop them."""
    errors = df[df['error'].notna()] if 'error' in df else df.iloc[0:0]
    if len(errors):
        print('\n[WARN] feature extraction failed for %d sample(s):' % len(errors))
        print(errors.groupby(['kind', 'ftype'])['error'].agg(['count', 'first']).to_string())
        df = df[df['error'].isna()].copy()
    return df


def report_family_tables(enc, nor, thr, out):
    """Recall per family and the encryption profile per family."""
    print('\n=== Recall on real ransomware (per family) ===')
    table = rate_table(enc, 'family', thr, 'recall@')
    table['median_p'] = enc.groupby('family')['p'].median()
    table['p10'] = enc.groupby('family')['p'].quantile(0.10)
    try:
        table['roc_auc'] = enc.groupby('family')['p'].apply(
            lambda s: roc_auc_score(np.r_[np.ones(len(s)), np.zeros(len(nor))],
                                    np.r_[s.values, nor['p'].values])
            if len(nor) else float('nan'))
    except ValueError:
        pass   # ROC-AUC is undefined when one class is missing; skip the column
    print(table.round(3).to_string())
    table.to_csv(out / 'recall_by_family.csv')

    # Shows whether a family encrypts the whole file or part of it (from the data, not from
    # descriptions).
    enc2 = enc.assign(size_delta=enc['size_new'] - enc['size_old'],
                      deep_invalid=(enc['deep_valid'] == 0).astype(float))
    profile = enc2.groupby('family').agg(
        n=('p', 'size'), size_delta_median=('size_delta', 'median'),
        content_change_median=('content_change_ratio', 'median'),
        win_change_min_median=('window_change_ratio_min', 'median'),
        win_entropy_min_median=('window_entropy_after_min', 'median'),
        entropy_after_median=('entropy_after', 'median'),
        deep_invalid_share=('deep_invalid', 'mean'))
    print('\n=== Encryption profile per family (from the features) ===')
    print('  win_change_min / win_entropy_min close to 1 / 7.9 = almost full encryption; '
          'much lower = partial/intermittent')
    print(profile.round(3).to_string())
    profile.to_csv(out / 'family_profile.csv')


def report_overall(enc, nor, thr, n_boot, seed):
    """Print overall recall (and simulated FPR) with file-level bootstrap intervals."""
    print('\n=== Overall (95% CI at the original-file level) ===')
    ci_enc = boot_ci(enc, thr, n_boot, seed)
    ci_nor = boot_ci(nor, thr, n_boot, seed) if len(nor) else None
    for j, x in enumerate(thr):
        line = '  thr=%.3f | Recall=%s [%s-%s]' % (x, fmt(ci_enc[j][0]), fmt(ci_enc[j][1]),
                                                   fmt(ci_enc[j][2]))
        if ci_nor:
            line += ' | FPR(simulated)=%s [%s-%s]' % (fmt(ci_nor[j][0]), fmt(ci_nor[j][1]),
                                                      fmt(ci_nor[j][2]))
        print(line)


def report_all(df, thr, n_boot, seed, out, t0):
    """Print and save every table of the evaluation."""
    enc = df[df['label'] == 1]
    same = enc[enc['identical']]
    enc = enc[~enc['identical']]
    nor = df[df['label'] == 0]
    check_scores_frame(enc, 'real encrypted samples')
    print('\nReal encrypted samples: %d (excluded %d file(s) identical to the original) | '
          'normals (simulated): %d' % (len(enc), len(same), len(nor)))
    df[SCORE_COLUMNS].to_csv(out / 'scores.csv', index=False)
    pd.set_option('display.width', 220, 'display.max_columns', 40, 'display.max_rows', 300)

    report_family_tables(enc, nor, thr, out)
    print('\n=== Recall per file type ===')
    by_type = rate_table(enc, 'ftype', thr, 'recall@')
    print(by_type.round(3).to_string())
    by_type.to_csv(out / 'recall_by_type.csv')
    report_overall(enc, nor, thr, n_boot, seed)
    if len(nor):
        print('\n=== FPR on normals (simulated) by type ===')
        by_kind = rate_table(nor, 'edit_kind', thr, 'fpr@')
        print(by_kind.round(3).to_string())
        by_kind.to_csv(out / 'fpr_by_edit_kind.csv')
    miss = enc[enc['p'] < min(thr)][['original', 'ftype', 'family', 'size_old', 'size_new', 'p']]
    miss.sort_values('p').to_csv(out / 'missed_at_lowest_thr.csv', index=False)
    print('\nMissed at the lowest threshold (%g): %d of %d  -> missed_at_lowest_thr.csv'
          % (min(thr), len(miss), len(enc)))
    print('\nSaved in %s  (%.0fs)' % (out, time.time() - t0))
    print('Reminder: Recall here is on real ransomware, but FPR is on simulated normal edits.')
    print('Source: NapierOne - Edinburgh Napier University (Davies, Macfarlane, Buchanan 2022).')


def parse_args():
    """Define and parse the command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--root', default=str(path('external_dir') / 'napierone' / 'extracted'))
    parser.add_argument('--model', default=str(path('model_file')))
    parser.add_argument('--out-dir', default=str(path('reports_dir') / 'napierone'))
    parser.add_argument('--subset', choices=['tiny', 'small'], default='tiny',
                        help='NapierOne subset to read (originals and encrypted files)')
    parser.add_argument('--seq-min', type=int, default=None)
    parser.add_argument('--seq-max', type=int, default=None)
    parser.add_argument('--exclude-list', default=None,
                        help='text file with original names to leave out (check_subset_overlap)')
    parser.add_argument('--families', nargs='*', default=None,
                        help='family names (default: all extracted)')
    parser.add_argument('--thr', type=float, nargs='+', default=None)
    parser.add_argument('--no-normals', action='store_true')
    parser.add_argument('--include-dups', action='store_true',
                        help='include RANSOMWARE-* (usually duplicates)')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--limit', type=int, default=0,
                        help='max number of original files (for testing)')
    parser.add_argument('--seed', type=int, default=SEED)
    parser.add_argument('--boot', type=int, default=1000)
    return parser.parse_args()


def main():
    """Index the NapierOne files, score them with the saved model and print the reports."""
    args = parse_args()
    warnings.filterwarnings('ignore')
    root, out = Path(args.root), Path(args.out_dir)
    if not root.is_dir():
        raise FileNotFoundError('NapierOne folder not found: %s - run src.tools.napierone_fetch'
                                % root)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    bundle = load_bundle(args.model)
    print('Model: %s (%s)' % (bundle.get('model_name', '?'), bundle.get('trained_on', '?')))
    thr = resolve_thresholds(args.thr, path('reports_dir') / 'threshold' / 'threshold_report.json')
    print('Thresholds:', thr)

    keep = make_keep(args.seq_min, args.seq_max, args.exclude_list)
    originals = index_originals(root, args.subset, keep)
    families = index_encrypted(root, {f.upper() for f in args.families} if args.families else None,
                               args.include_dups, args.subset, keep)
    if not originals or not families:
        raise SystemExit('No originals (%d) or families (%d) in %s - download and extract with '
                         'src.tools.napierone_fetch first' % (len(originals), len(families), root))
    print('Originals available: %d | families: %s' % (len(originals), ', '.join(sorted(families))))
    per_original, missing = pair_encrypted(originals, families)
    if missing:
        print('[WARN] %d encrypted file(s) have no original among the downloaded originals '
              '(download that type subset)' % missing)
    tasks = build_tasks(per_original, originals, args.seed, not args.no_normals, args.limit)
    print('Processing %d original file(s) ...' % len(tasks))

    df = drop_failed(run_tasks(tasks, args.workers, t0))
    require_columns(df.columns, ('label', 'identical'), 'extracted feature table')
    df['p'] = predict_scores(bundle, df)
    report_all(df, thr, args.boot, args.seed, out, t0)


if __name__ == '__main__':
    main()
