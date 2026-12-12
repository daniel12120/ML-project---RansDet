"""Lists the files the model got wrong, from the threshold_study results (no retraining).

  1) normal files with score >= thr  (false alarm)        -> original file names + edit kind
  2) new encryption (hidden family) with score < thr      (missed) -> scenario + encrypted fraction

Usage (from the project root):
    python -m src.ml.error_analysis --thr 0.24
Results are saved in results/reports/threshold/ (CSV) and printed on screen.
"""
import argparse
from pathlib import Path

import pandas as pd

from src.config import path
from src.ml.eval_common import check_scores_frame, require_columns, require_file

# Edges of the "true encrypted fraction" bins used for partial in-place encryption.
FRACTION_BINS = [0, 0.03, 0.07, 0.15, 0.35, 0.6, 1.0]
LINE = '=' * 70


def load_inputs(csv_path, threshold_dir):
    """Read the feature table and the two score tables written by threshold_study.

    Args:
        csv_path: features CSV (needs file_name, group_id, scenario, edit_type, original_size).
        threshold_dir: folder holding scores_full_oof.csv and scores_hidden_family.csv.
    Returns:
        (one row per original file, corruption kind per file, full OOF scores,
        hidden-family scores).
    Raises:
        FileNotFoundError / ValueError: missing input files or columns.
    """
    cols = ['file_name', 'group_id', 'scenario', 'edit_type', 'original_size']
    allf = pd.read_csv(require_file(csv_path), usecols=cols)
    full = pd.read_csv(require_file(threshold_dir / 'scores_full_oof.csv',
                                    '- run src.ml.threshold_study first'))
    hidden = pd.read_csv(require_file(threshold_dir / 'scores_hidden_family.csv',
                                      '- run src.ml.threshold_study first'))
    require_columns(full.columns, ('label', 'p', 'group_id', 'scenario', 'edit_kind', 'file_type'),
                    'scores_full_oof.csv')
    require_columns(hidden.columns, ('label', 'p', 'scenario_family', 'hidden', 'scenario',
                                     'file_type', 'group_id', 'encrypted_fraction_true'),
                    'scores_hidden_family.csv')
    check_scores_frame(full, 'scores_full_oof.csv')
    feats = allf[['file_name', 'group_id', 'original_size']].drop_duplicates('group_id')
    # Corruption kind (bitflip / truncate_tail / zero_run): one corruption sample per original.
    corruption = (allf[allf['scenario'] == 'normal_minor_corruption']
                  [['group_id', 'edit_type']].drop_duplicates('group_id')
                  .rename(columns={'edit_type': 'corruption_type'}))
    return feats, corruption, full, hidden


def false_alarm_report(full, feats, corruption, thr, out_dir):
    """Print and save the normal files that scored at or above the threshold.

    Args:
        full: out-of-fold scores of all samples.
        feats: one row per original file (names, sizes).
        corruption: corruption kind per file.
        thr: decision threshold.
        out_dir: folder for errors_false_alarms.csv.
    """
    alarms = full[(full['label'] == 0) & (full['p'] >= thr)]
    total_normal = int((full['label'] == 0).sum())
    assert total_normal > 0, 'no normal samples in the score table'
    print(LINE)
    print("1) Normal files with score >= %.2f : %d of %d samples (%.2f%%)" % (
        thr, len(alarms), total_normal, len(alarms) / total_normal * 100))
    print("   (one sample repeats up to the number of repeats, so these counts are not distinct "
          "files)")
    table = (alarms.groupby(['group_id', 'scenario', 'edit_kind', 'file_type'])['p']
             .agg(['count', 'mean', 'max']).reset_index()
             .merge(feats, on='group_id', how='left')
             .sort_values('max', ascending=False))
    table = table.merge(corruption, on='group_id', how='left')
    # The corruption kind only makes sense for the corruption scenario.
    table.loc[table['scenario'] != 'normal_minor_corruption', 'corruption_type'] = ''
    table = table[['file_name', 'file_type', 'original_size', 'scenario', 'edit_kind',
                   'corruption_type', 'count', 'mean', 'max', 'group_id']]
    print(table.round(3).to_string(index=False))
    table.to_csv(out_dir / 'errors_false_alarms.csv', index=False)
    print("\n   By edit kind:")
    print(alarms.groupby(['scenario', 'edit_kind']).size().rename('n').to_string())
    print("\n   By file type:")
    print(alarms.groupby('file_type').size().rename('n').to_string())
    corr = full[full['scenario'] == 'normal_minor_corruption'].merge(
        corruption, on='group_id', how='left')
    corr['alarm'] = (corr['p'] >= thr).astype(int)
    print("\n   Corruption: alarm rate by corruption kind:")
    print(corr.groupby('corruption_type')['alarm'].agg(['mean', 'sum', 'count'])
          .rename(columns={'mean': 'alarm_rate', 'sum': 'alarms', 'count': 'n'})
          .round(3).to_string())


def miss_rate_table(missed, total, key):
    """Missed / total / miss-rate per value of a column.

    Args:
        missed: rows below the threshold.
        total: all encryption rows.
        key: column to group by.
    Returns:
        DataFrame with columns missed, total, miss_rate.
    """
    table = pd.concat([missed.groupby(key).size().rename('missed'),
                       total.groupby(key).size().rename('total')], axis=1).fillna(0)
    table['miss_rate'] = table['missed'] / table['total']
    return table


def missed_encryption_report(hidden, feats, thr, out_dir):
    """Print and save the hidden-family encryption samples scored below the threshold.

    Args:
        hidden: scores from the hidden-family experiment.
        feats: one row per original file.
        thr: decision threshold.
        out_dir: folder for errors_missed_encryption.csv.
    """
    enc = hidden[(hidden['label'] == 1) & (hidden['scenario_family'] == hidden['hidden'])].copy()
    assert len(enc) > 0, 'no hidden-family encryption samples in the score table'
    miss = enc[enc['p'] < thr].copy()
    print("\n" + LINE)
    print("2) Encryption (hidden family) with score < %.2f : %d of %d samples (%.2f%%)" % (
        thr, len(miss), len(enc), len(miss) / len(enc) * 100))
    print("\n   By scenario (missed / total):")
    print(miss_rate_table(miss, enc, 'scenario').round(3).to_string())
    partial = enc[enc['scenario_family'] == 'partial_inplace'].copy()
    if len(partial):
        partial['fraction_bin'] = pd.cut(partial['encrypted_fraction_true'], FRACTION_BINS)
        partial['missed'] = (partial['p'] < thr).astype(int)
        print("\n   partial_inplace: miss rate by true encrypted fraction:")
        print(partial.groupby('fraction_bin', observed=True)['missed']
              .agg(['mean', 'sum', 'count'])
              .rename(columns={'mean': 'miss_rate', 'sum': 'missed', 'count': 'n'})
              .round(3).to_string())
    print("\n   By file type:")
    print(miss_rate_table(miss, enc, 'file_type').round(3).to_string())
    detail = (miss.groupby(['group_id', 'scenario', 'file_type'])['p']
              .agg(['count', 'min', 'mean']).reset_index()
              .merge(feats, on='group_id', how='left').sort_values('mean'))
    detail.to_csv(out_dir / 'errors_missed_encryption.csv', index=False)


def main():
    """Parse arguments and print both error reports."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--thr', type=float, default=0.24)
    parser.add_argument('--csv', default=str(path('features_csv')))
    parser.add_argument('--threshold-dir', default=str(path('reports_dir') / 'threshold'),
                        help='folder with the threshold_study score files (also the output folder)')
    args = parser.parse_args()
    threshold_dir = Path(args.threshold_dir)
    pd.set_option('display.width', 200, 'display.max_columns', 30, 'display.max_rows', 200)
    feats, corruption, full, hidden = load_inputs(args.csv, threshold_dir)
    false_alarm_report(full, feats, corruption, args.thr, threshold_dir)
    missed_encryption_report(hidden, feats, args.thr, threshold_dir)
    print("\nSaved: errors_false_alarms.csv , errors_missed_encryption.csv  in %s" % threshold_dir)


if __name__ == "__main__":
    main()
