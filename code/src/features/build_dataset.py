"""Build the base features CSV from the original files.

What it does:
  * Paths and the seed come from config/config.json (see src/config.py); nothing is hard-coded.
  * group_id per original file: same content (SHA-256) or same "family"
    (name without (1), (2) ...) = same group. This prevents leakage between train and test.
  * Samples are generated in memory (no copy is written to disk).
    Use --write-files DIR to save them.
  * Normal scenarios: unchanged + realistic edits (small/medium/large/resave)
    + minor corruption (bit-rot ...) as a hard negative.
  * Encryption scenarios: full (AEAD + stream), preserve_header,
    partial in-place (head/middle/tail/intermittent), partial_insert.
  * A file is never compared with itself: "Data/Extra Originals" files are treated as
    full originals.
  * Extra columns: requested_fraction, encrypted_fraction_true, encryption_mode,
    edit_kind, edit_type, group_id, scenario_family, original_size, modified_size.

Run (from the project root):
    python -m src.features.build_dataset                 # all files
    python -m src.features.build_dataset --limit 10      # quick test
    python -m src.features.build_dataset --workers 4

Output: results/features/features_v6_base.csv (+ dataset_manifest.json next to it).
The same seed always gives the same rows (row order follows the sorted input files).
"""

import argparse
import hashlib
import json
import os
import random
import re
import shutil
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

from src.config import SEED, path
from src.features.content_features import (
    MODEL_FEATURE_NAMES,
    extract_features_from_bytes,
    prepare_baseline,
)
from src.features.encryption_simulator import (
    EDIT_KINDS,
    encrypt_full_aead,
    encrypt_full_stream,
    encrypt_partial_inplace,
    encrypt_partial_insertion,
    encrypt_preserve_header_bytes,
    make_minor_corruption,
    make_normal_edit,
)
from src.features.file_utils import SUPPORTED_EXTENSIONS, normalize_type, sha256_file

TYPE_FAMILY = {
    'pdf': 'pdf', 'docx': 'office_zip', 'xlsx': 'office_zip', 'pptx': 'office_zip',
    'doc': 'office_ole', 'xls': 'office_ole', 'ppt': 'office_ole',
    'jpg': 'image', 'png': 'image', 'zip': 'archive',
}
PARTIAL_FRACTIONS = (0.05, 0.10, 0.25, 0.50, 0.75)
INSERT_FRACTIONS = (0.25, 0.50)
HEADER_SIZES = (64, 128, 512, 4096)
CIPHERS = ('aes', 'chacha20')

# Column order of the CSV: metadata first, then every feature.
FIRST_COLUMNS = [
    'file_name', 'group_id', 'file_type', 'type_family', 'scenario',
    'scenario_family', 'edit_kind', 'edit_type', 'algorithm',
    'encryption_mode', 'requested_fraction', 'encrypted_fraction_true',
    'original_size', 'modified_size', 'label',
]


def extra_originals_dir() -> Path:
    """Folder with additional original files, treated as full originals.

    Returns:
        Path of "<data_dir>/Extra Originals" (may not exist).
    """
    return path('data_dir') / 'Extra Originals'


# =========================================================
# Collect files + group IDs
# =========================================================

def family_key(name: str) -> str:
    """Reduce a file name to its family so copies fall into one group.

    Args:
        name: file name, e.g. 'Lab 8 (Deadlock) (1) (1).pptx'.
    Returns:
        lower-case stem without "(n)" suffixes, e.g. 'lab 8 (deadlock)'.
    """
    stem = Path(name).stem.lower()
    stem = re.sub(r"\s*\(\d+\)", "", stem)
    return re.sub(r"\s+", " ", stem).strip()


def assign_groups(paths):
    """Group files with Union-Find: same SHA-256 or same family_key means same group.

    Grouping by content AND by name family is what keeps near-duplicate files on the
    same side of every train/test split.

    Args:
        paths: list of file Paths.
    Returns:
        (groups, sha): dicts path -> group_id ('g_xxxxxxxx') and path -> SHA-256 hex.
    """
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        parent[find(a)] = find(b)

    sha = {}
    for p in paths:
        sha[p] = sha256_file(p)
        union('file:' + str(p), 'sha:' + sha[p])
        union('file:' + str(p), 'fam:' + family_key(p.name) + '|' + normalize_type(p.suffix))
    groups = {p: 'g_' + hashlib.md5(find('file:' + str(p)).encode()).hexdigest()[:8]
              for p in paths}
    return groups, sha


def collect_originals(original_dir: Path, extra_dirs, limit=None):
    """List the supported original files, drop exact duplicates, assign group ids.

    Args:
        original_dir: main folder of original files.
        extra_dirs: iterable of additional folders (missing ones are skipped).
        limit: keep only the first N unique files (quick test), or None.
    Returns:
        list of (path, group_id, sha256) in sorted file order.
    """
    candidates = []
    for folder in [original_dir] + list(extra_dirs):
        if folder.exists():
            candidates += [f for f in sorted(folder.iterdir())
                           if f.is_file() and f.suffix.lower() in SUPPORTED_EXTENSIONS]
    groups, sha = assign_groups(candidates)
    seen, unique, dups = set(), [], 0
    for p in candidates:
        if sha[p] in seen:
            dups += 1
            continue
        seen.add(sha[p])
        unique.append((p, groups[p], sha[p]))
    if limit:
        unique = unique[:limit]
    print("Found %d candidate files -> %d unique (by content), %d exact duplicates "
          "skipped, %d groups" % (len(candidates), len(unique), dups,
                                  len({g for _, g, _ in unique})))
    return unique


def copy_to_version_store(originals):
    """Copy the originals to the version store and write manifest.json (name -> SHA-256).

    The manifest lets predict.py detect that a baseline itself was changed.

    Args:
        originals: list of (path, group_id, sha256) from collect_originals.
    Returns:
        None.
    """
    store_dir = path('version_store_dir') / 'original_versions'
    store_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = store_dir / "manifest.json"
    try:
        manifest = (json.loads(manifest_path.read_text(encoding='utf-8'))
                    if manifest_path.exists() else {})
    except ValueError:
        manifest = {}      # a corrupt manifest is rebuilt from the files below
    for p, _, sha in originals:
        dest = store_dir / p.name
        if dest.exists() and sha256_file(dest) != sha:
            # same name, different content: keep both, prefixing the hash
            dest = store_dir / ("%s__%s" % (sha[:8], p.name))
        if not dest.exists():
            shutil.copy2(str(p), str(dest))
        manifest[dest.name] = sha
    manifest_path.write_text(json.dumps(manifest, indent=1, ensure_ascii=False),
                             encoding='utf-8')


# =========================================================
# Scenario generation for one original file
# =========================================================

def _rng(seed, sha, tag):
    """Make an independent random generator per (seed, file, purpose).

    Seeding from the file hash and a tag means adding or removing a scenario never shifts
    the random draws of the others, so datasets stay comparable between runs.

    Args:
        seed: global seed (config SEED).
        sha: SHA-256 of the original file.
        tag: name of the scenario part.
    Returns:
        random.Random.
    """
    return random.Random("%s:%s:%s" % (seed, sha, tag))


def _scenario(scenario, family, label, new, edit_kind='none', edit_type='none', meta=None):
    """Build the scenario record shared by all generators.

    Args:
        scenario: scenario name (becomes the 'scenario' column).
        family: scenario family ('normal', 'full', ...).
        label: 0 normal, 1 encrypted.
        new: file content after the scenario.
        edit_kind: edit level for normal edits.
        edit_type: detailed edit label.
        meta: encryption metadata dict or None.
    Returns:
        dict consumed by process_original.
    """
    return dict(scenario=scenario, family=family, label=label, edit_kind=edit_kind,
                edit_type=edit_type, new=new, meta=meta)


def _encryption_scenario(scenario, family, out_meta):
    """Wrap an encryptor result (bytes, meta) as a label-1 scenario.

    Args:
        scenario: scenario name.
        family: scenario family.
        out_meta: (bytes, meta) tuple returned by an encrypt_* function.
    Returns:
        scenario dict.
    """
    out, meta = out_meta
    return _scenario(scenario, family, 1, out, meta=meta)


def _normal_scenarios(data, ext, sha, seed, corruption):
    """Yield the label-0 scenarios of one file.

    Args:
        data: original bytes.
        ext: normalised type.
        sha: SHA-256 of the file.
        seed: global seed.
        corruption: include the minor-corruption hard negative.
    Yields:
        scenario dicts, or {'skipped': name} when an edit could not be produced.
    """
    yield _scenario('normal_unchanged', 'normal', 0, data)
    # One extra random kind adds variety; its draw is seeded like everything else.
    kinds = list(EDIT_KINDS) + [_rng(seed, sha, 'extra_kind').choice(EDIT_KINDS)]
    for i, kind in enumerate(kinds):
        res = make_normal_edit(data, ext, kind, _rng(seed, sha, 'edit%d_%s' % (i, kind)))
        if res is None:
            yield dict(skipped='normal_minor_edit/%s' % kind)
            continue
        yield _scenario('normal_minor_edit', 'normal', 0, res[0], edit_kind=kind,
                        edit_type=res[1])
    if corruption:
        res = make_minor_corruption(data, _rng(seed, sha, 'corruption'))
        if res is not None:
            yield _scenario('normal_minor_corruption', 'normal', 0, res[0],
                            edit_kind='corruption', edit_type=res[1])


def _encryption_scenarios(data, sha, seed):
    """Yield the label-1 scenarios of one file (full, header-preserving, partial).

    Args:
        data: original bytes.
        sha: SHA-256 of the file.
        seed: global seed.
    Yields:
        scenario dicts.
    """
    yield _encryption_scenario('encrypted_aes', 'full',
                               encrypt_full_aead(data, 'aes', _rng(seed, sha, 'aes')))
    yield _encryption_scenario('encrypted_chacha20', 'full',
                               encrypt_full_aead(data, 'chacha20', _rng(seed, sha, 'chacha')))
    r = _rng(seed, sha, 'stream')
    yield _encryption_scenario('encrypted_stream_full', 'full',
                               encrypt_full_stream(data, r.choice(CIPHERS), r))
    r = _rng(seed, sha, 'preserve')
    yield _encryption_scenario(
        'encrypted_preserve_header', 'preserve_header',
        encrypt_preserve_header_bytes(
            data, r.choice(HEADER_SIZES), r.choice(CIPHERS),
            r.choice(['inplace', 'aead']), r))
    for mode in ('head', 'middle', 'tail', 'intermittent'):
        r = _rng(seed, sha, 'partial_' + mode)
        yield _encryption_scenario(
            'encrypted_partial_' + mode, 'partial_inplace',
            encrypt_partial_inplace(data, r.choice(PARTIAL_FRACTIONS), mode,
                                    r.choice(CIPHERS), r))
    r = _rng(seed, sha, 'partial_insert')
    yield _encryption_scenario('encrypted_partial_insert', 'partial_insert',
                               encrypt_partial_insertion(data, r.choice(INSERT_FRACTIONS), r))


def iter_scenarios(data, ext, sha, seed, corruption=True):
    """Yield one dict per scenario (normal first, then encryption).

    Args:
        data: original file bytes.
        ext: normalised file type.
        sha: SHA-256 of the file (seeds the per-scenario generators).
        seed: global seed.
        corruption: include the minor-corruption scenario.
    Yields:
        scenario dicts; 'new' is the file content after the scenario.
    """
    yield from _normal_scenarios(data, ext, sha, seed, corruption)
    yield from _encryption_scenarios(data, sha, seed)


def _build_row(path_, group_id, sha, ext, data, scenario, feats):
    """Merge metadata and features into one CSV row.

    Args:
        path_: original file path.
        group_id: group of the original.
        sha: SHA-256 of the original.
        ext: normalised type.
        data: original bytes.
        scenario: scenario dict.
        feats: feature dict.
    Returns:
        dict with the metadata columns followed by the feature columns.
    """
    meta = scenario['meta'] or {}
    row = dict(
        file_name=path_.name, group_id=group_id, sha256=sha[:16],
        type_family=TYPE_FAMILY.get(ext, 'text'),
        scenario=scenario['scenario'], scenario_family=scenario['family'],
        edit_kind=scenario['edit_kind'], edit_type=scenario['edit_type'],
        algorithm=meta.get('algorithm') or 'none',
        encryption_mode=meta.get('encryption_mode') or 'none',
        requested_fraction=meta.get('requested_fraction', 0.0) or 0.0,
        encrypted_fraction_true=meta.get('encrypted_fraction_true', 0.0) or 0.0,
        original_size=len(data), modified_size=len(scenario['new']),
        label=scenario['label'],
    )
    row.update(feats)
    return row


def _write_sample(write_dir, path_, scenario) -> None:
    """Save one generated sample to <write_dir>/<scenario>/<stem>__<kind><suffix>.

    Args:
        write_dir: output root folder.
        path_: original file path.
        scenario: scenario dict.
    Returns:
        None.
    """
    out = Path(write_dir) / scenario['scenario']
    out.mkdir(parents=True, exist_ok=True)
    name = "%s__%s%s" % (path_.stem, scenario['edit_kind'], path_.suffix)
    (out / name).write_bytes(scenario['new'])


def process_original(task):
    """Worker: turn one original file into feature rows.

    A failing scenario is recorded in `errors` and does not stop the others.

    Args:
        task: tuple (path, group_id, sha, seed, corruption, write_dir).
    Returns:
        (rows, skipped, errors): list of row dicts and two lists of messages.
    """
    path_, group_id, sha, seed, corruption, write_dir = task
    path_ = Path(path_)
    ext = normalize_type(path_.suffix)
    rows, skipped, errors = [], [], []
    try:
        data = path_.read_bytes()
        if not data:
            return rows, ['empty:%s' % path_.name], errors
        baseline = prepare_baseline(data)
        for scenario in iter_scenarios(data, ext, sha, seed, corruption):
            if 'skipped' in scenario:
                skipped.append('%s:%s' % (path_.name, scenario['skipped']))
                continue
            try:
                feats = extract_features_from_bytes(data, scenario['new'], ext,
                                                    baseline=baseline)
            except Exception as exc:  # one bad sample must not kill the whole file
                errors.append('%s/%s: %s' % (path_.name, scenario['scenario'], exc))
                continue
            rows.append(_build_row(path_, group_id, sha, ext, data, scenario, feats))
            if write_dir:
                _write_sample(write_dir, path_, scenario)
    except Exception:  # a worker crash is reported, not raised, so other files still run
        errors.append('%s: %s' % (path_.name, traceback.format_exc(limit=2)))
    return rows, skipped, errors


# =========================================================
# Run + validate + save
# =========================================================

def run_tasks(tasks, workers):
    """Run process_original over all tasks, serially or in a process pool.

    Results are collected in task order so the CSV does not depend on worker timing.

    Args:
        tasks: list of process_original tuples.
        workers: number of processes (<= 1 runs serially).
    Returns:
        (rows, skipped, errors) concatenated over all files.
    """
    results = [None] * len(tasks)
    started = time.time()
    if workers <= 1:
        for i, task in enumerate(tasks):
            results[i] = process_original(task)
            print("  [%d/%d] %d rows" % (i + 1, len(tasks), len(results[i][0])))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(process_original, t): i for i, t in enumerate(tasks)}
            for done, fut in enumerate(as_completed(futures), 1):
                results[futures[fut]] = fut.result()
                if done % 5 == 0 or done == len(futures):
                    print("  processed %d/%d originals (%.0fs)"
                          % (done, len(futures), time.time() - started))
    rows, skipped, errors = [], [], []
    for r, sk, er in results:
        rows += r
        skipped += sk
        errors += er
    return rows, skipped, errors


def validate_frame(df) -> None:
    """Fail loudly if the built dataset is not usable for training.

    Args:
        df: DataFrame of all rows.
    Raises:
        ValueError: missing feature columns, missing values, labels outside {0, 1},
            empty group ids, or only one class present.
    """
    missing_cols = [c for c in list(MODEL_FEATURE_NAMES) + ['label', 'group_id'] if c not in df]
    if missing_cols:
        raise ValueError("dataset is missing columns: %s" % missing_cols)
    needed = list(MODEL_FEATURE_NAMES) + ['label', 'group_id', 'file_type']
    if df[needed].isna().any().any():
        bad = df[needed].columns[df[needed].isna().any()].tolist()
        raise ValueError("dataset has missing values in: %s" % bad)
    if not set(df['label'].unique()) <= {0, 1}:
        raise ValueError("label must be 0 or 1, found %s" % sorted(df['label'].unique()))
    if (df['group_id'].astype(str).str.len() == 0).any():
        raise ValueError("empty group_id found")
    if df['label'].nunique() != 2:
        raise ValueError("dataset needs both classes, found only %s" % df['label'].unique())


def order_columns(df):
    """Put metadata columns first, then all remaining feature columns.

    Args:
        df: DataFrame of rows.
    Returns:
        DataFrame with FIRST_COLUMNS first.
    """
    return df[FIRST_COLUMNS + [c for c in df.columns if c not in FIRST_COLUMNS]]


def write_outputs(df, out, n_originals, skipped, errors, seed) -> None:
    """Write the features CSV and dataset_manifest.json next to it.

    Args:
        df: validated DataFrame.
        out: CSV path.
        n_originals: number of original files used.
        skipped: list of skipped sample messages.
        errors: list of error messages.
        seed: seed used (recorded for reproducibility).
    Returns:
        None.
    """
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False, encoding='utf-8')
    manifest = dict(
        rows=len(df), originals=n_originals, groups=int(df['group_id'].nunique()),
        by_label=df['label'].value_counts().to_dict(),
        by_scenario=df['scenario'].value_counts().to_dict(),
        by_file_type=df.drop_duplicates('file_name')['file_type'].value_counts().to_dict(),
        skipped=skipped, errors=errors, seed=seed)
    (out.parent / 'dataset_manifest.json').write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False, default=str), encoding='utf-8')


def parse_args(argv=None):
    """Read the command line; defaults come from config/config.json.

    Args:
        argv: argument list (default: sys.argv[1:]).
    Returns:
        argparse.Namespace.
    """
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--seed', type=int, default=SEED, help='random seed (default: config)')
    ap.add_argument('--workers', type=int,
                    default=max(1, min(4, (os.cpu_count() or 2) - 1)))
    ap.add_argument('--limit', type=int, default=None,
                    help='number of original files (quick test)')
    ap.add_argument('--no-corruption', action='store_true')
    ap.add_argument('--no-version-store', action='store_true')
    ap.add_argument('--write-files', default=None, help='folder to save every generated sample')
    ap.add_argument('--originals-dir', default=str(path('original_files_dir')))
    ap.add_argument('--extra-dir', action='append', default=None)
    ap.add_argument('--out', default=str(path('features_base_csv')))
    return ap.parse_args(argv)


def main(argv=None) -> None:
    """Build the dataset: collect originals, generate scenarios, validate and save.

    Args:
        argv: argument list (default: sys.argv[1:]).
    Returns:
        None.
    Raises:
        SystemExit: no originals found, no rows produced, or the dataset is invalid.
    """
    args = parse_args(argv)
    extra = [Path(x) for x in args.extra_dir] if args.extra_dir is not None \
        else [extra_originals_dir()]
    print("=" * 70)
    print("RANSDET - Dataset Builder v2 (seed %d)" % args.seed)
    print("=" * 70)
    originals = collect_originals(Path(args.originals_dir), extra, args.limit)
    if not originals:
        raise SystemExit("[ERROR] No supported original files found in %s" % args.originals_dir)
    if not args.no_version_store:
        copy_to_version_store(originals)

    tasks = [(str(p), g, s, args.seed, not args.no_corruption, args.write_files)
             for p, g, s in originals]
    started = time.time()
    all_rows, all_skipped, all_errors = run_tasks(tasks, args.workers)
    if not all_rows:
        raise SystemExit("[ERROR] No rows produced.")
    df = order_columns(pd.DataFrame(all_rows))
    validate_frame(df)
    out = Path(args.out)
    write_outputs(df, out, len(originals), all_skipped, all_errors, args.seed)

    print("\n" + "=" * 70)
    print("Saved %d rows -> %s" % (len(df), out))
    print("  Normal   (label 0): %d" % (df['label'] == 0).sum())
    print("  Encrypted(label 1): %d" % (df['label'] == 1).sum())
    print("  Groups: %d  |  skipped samples: %d  |  errors: %d" %
          (df['group_id'].nunique(), len(all_skipped), len(all_errors)))
    for message in all_errors[:10]:
        print("   [ERROR]", message)
    print("  Time: %.0fs" % (time.time() - started))


if __name__ == "__main__":
    main()
