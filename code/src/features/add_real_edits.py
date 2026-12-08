"""Add real-application saves (from src/tools/lo_edit.py or office_edit.py) to the training data.

Each manifest row is one save: baseline = the file before that save (the original for save 1,
the previous save for save k). The row becomes a normal sample (label 0) with
scenario = 'normal_real_save' and the group_id of its ROOT original file, so every version of
one original stays on the same side of the dev/holdout split and of every CV fold.

Safety: a row is used only if its root original is already in the training CSV (matched by
SHA-256). Files that are not part of the training data (for example NapierOne test files)
are refused, so test files cannot leak into training.

Run (from the project root, venv active):
    python -m src.features.add_real_edits \\
        --manifest external/train_edits/office_docx/manifest.csv \\
                   external/train_edits/lo_docx/manifest.csv
    python -m src.features.add_real_edits --manifest ... \\
        --tools word excel powerpoint --out results/features/features_office.csv

Output: a new CSV = the training CSV + the new rows (the input CSV is not modified).
Defaults: --csv results/features/features_v6_base.csv, --out results/features/features_v6_all.csv
(both from config/config.json).
"""
import argparse
import csv
from collections import Counter
from pathlib import Path

import pandas as pd

from src.config import path
from src.features.content_features import extract_features_from_bytes, prepare_baseline
from src.features.file_utils import sha256_file

HASH_LENGTH = 16          # same truncated SHA-256 length that build_dataset stores in the CSV
GROUP_COLUMNS = ['group_id', 'file_type', 'type_family', 'file_name']
MANIFEST_COLUMNS = ('status', 'original', 'edited', 'ftype', 'kind')


def sha16(file_path) -> str:
    """Return the first 16 hex characters of a file's SHA-256.

    Args:
        file_path: path of the file.
    Returns:
        16-character string (the value stored in the CSV column sha256).
    Raises:
        FileNotFoundError: if the file does not exist.
    """
    return sha256_file(file_path)[:HASH_LENGTH]


def load_training_groups(csv_path) -> tuple:
    """Read the training CSV and index its original files by SHA-256.

    Args:
        csv_path: training CSV produced by build_dataset.
    Returns:
        (dataframe, groups): the full CSV and a dict sha256 -> {group_id, file_type,
        type_family, file_name}.
    Raises:
        FileNotFoundError: the CSV does not exist.
        ValueError: required columns are missing.
    """
    csv_path = Path(csv_path)
    if not csv_path.is_file():
        raise FileNotFoundError('training CSV not found: %s (run build_dataset first)' % csv_path)
    base = pd.read_csv(csv_path)
    missing = [c for c in GROUP_COLUMNS + ['sha256'] if c not in base.columns]
    if missing:
        raise ValueError('training CSV %s is missing columns: %s' % (csv_path, missing))
    groups = base.drop_duplicates('sha256').set_index('sha256')[GROUP_COLUMNS].to_dict('index')
    return base, groups


def read_manifest(manifest_path):
    """Read one manifest CSV and check it has the columns this script needs.

    Args:
        manifest_path: path of a manifest.csv written by the edit tools.
    Returns:
        list of row dicts.
    Raises:
        FileNotFoundError: the manifest does not exist.
        ValueError: required columns are missing.
    """
    manifest_path = Path(manifest_path)
    if not manifest_path.is_file():
        raise FileNotFoundError('manifest not found: %s' % manifest_path)
    with open(manifest_path, encoding='utf-8', newline='') as handle:
        reader = csv.DictReader(handle)
        missing = [c for c in MANIFEST_COLUMNS if c not in (reader.fieldnames or [])]
        if missing:
            raise ValueError('manifest %s is missing columns: %s' % (manifest_path, missing))
        return list(reader)


def build_row(manifest_row, group, root_sha, tool, features, old_size, new_size):
    """Combine features and metadata into one normal_real_save row.

    Args:
        manifest_row: one manifest row (dict).
        group: dict with group_id, file_type, type_family, file_name of the root original.
        root_sha: truncated SHA-256 of the root original.
        tool: tool name that made the save.
        features: dict from extract_features_from_bytes.
        old_size: baseline size in bytes.
        new_size: edited size in bytes.
    Returns:
        dict row; metadata columns win over same-named feature keys.
    """
    step = int(manifest_row.get('step') or 1)
    meta = dict(
        file_name=group['file_name'], group_id=group['group_id'],
        file_type=group['file_type'], type_family=group['type_family'],
        scenario='normal_real_save', scenario_family='normal',
        edit_kind=manifest_row['kind'],
        edit_type='%s_%s_save%d' % (tool, manifest_row['kind'], step),
        label=0, sha256=root_sha, original_size=old_size, modified_size=new_size,
        file_size_before=old_size, file_size_after=new_size)
    return {**features, **meta}


def collect_rows(manifests, groups, tools):
    """Turn every usable manifest row into a feature row.

    Args:
        manifests: list of manifest paths.
        groups: dict sha256 -> group info (from load_training_groups).
        tools: list of tool names to keep, or None for all.
    Returns:
        (rows, refused, skipped): the new rows and two Counters (refused root files that
        are not training data; skipped manifest statuses).
    """
    rows, refused, skipped, sha_cache = [], Counter(), Counter(), {}
    for manifest in manifests:
        for entry in read_manifest(manifest):
            tool = entry.get('tool') or 'libreoffice'
            if tools and tool not in tools:
                continue
            if entry['status'] != 'ok':
                skipped[entry['status']] += 1
                continue
            root = entry.get('root') or entry['original']
            if root not in sha_cache:
                sha_cache[root] = sha16(root)
            group = groups.get(sha_cache[root])
            if group is None:
                refused[Path(root).name] += 1           # not a training file -> never used
                continue
            old = Path(entry['original']).read_bytes()
            new = Path(entry['edited']).read_bytes()
            features = extract_features_from_bytes(old, new, entry['ftype'],
                                                   baseline=prepare_baseline(old))
            rows.append(build_row(entry, group, sha_cache[root], tool, features,
                                  len(old), len(new)))
    return rows, refused, skipped


def parse_args(argv=None):
    """Read the command line; default paths come from config/config.json.

    Args:
        argv: argument list (default: sys.argv[1:]).
    Returns:
        argparse.Namespace.
    """
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--manifest', nargs='+', required=True)
    ap.add_argument('--csv', default=str(path('features_base_csv')),
                    help='training CSV to extend (not modified)')
    ap.add_argument('--out', default=str(path('features_csv')))
    ap.add_argument('--tools', nargs='*', default=None,
                    help='keep only these tools (libreoffice word excel powerpoint); '
                         'default: all')
    return ap.parse_args(argv)


def main(argv=None) -> None:
    """Extend the training CSV with real-save rows and write the result.

    Args:
        argv: argument list (default: sys.argv[1:]).
    Returns:
        None.
    Raises:
        SystemExit: if no usable rows were found.
    """
    args = parse_args(argv)
    base, groups = load_training_groups(args.csv)
    print('Training CSV: %s | %d rows | %d original files' % (args.csv, len(base), len(groups)))

    rows, refused, skipped = collect_rows(args.manifest, groups, args.tools)
    if refused:
        print('[refused] %d saves of %d files that are not in the training data '
              '(kept out on purpose)' % (sum(refused.values()), len(refused)))
    if skipped:
        print('[skipped] %s' % dict(skipped))
    if not rows:
        raise SystemExit('No usable rows.')
    new = pd.DataFrame(rows)
    assert (new['label'] == 0).all(), 'real saves must all be normal (label 0)'
    out = pd.concat([base, new], ignore_index=True, sort=False)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    print('\nAdded %d real-save rows from %d original files'
          % (len(new), new['group_id'].nunique()))
    kinds = new['edit_type'].str.split('_').str[0]
    print(new.groupby(['file_type', kinds]).size().rename('rows').to_string())
    print('\nSaved: %s  (%d rows)' % (args.out, len(out)))
    print('Next: python -m src.ml.train_model --csv %s' % args.out)


if __name__ == '__main__':
    main()
