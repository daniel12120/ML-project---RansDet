"""Final-test report for RANSDET v6 (T = 0.14): recall per family, missed files, and confidence
intervals that respect the fact that one original file contributes several rows
(several saves in test (a); several ransomware families in test (b)).

Methods
  FPR (test a). Unit = one save; cluster = one original file (all its saves, all tools).
    * naive   : Clopper-Pearson on saves, assumes saves are independent (too narrow).
    * cluster : if alarms = 0 -> Clopper-Pearson upper bound on FILES with >= 1 alarm.
                Valid upper bound for the per-save rate, because P(a given save alarms)
                <= P(any save of that file alarms). Needs only files to be independent.
                if alarms > 0 -> cluster bootstrap (resample original files).
  Recall (test b). Unit = one encrypted file; cluster = one original file (8 families each).
    * per family: each original appears once per family -> exact Clopper-Pearson.
    * overall / per type: cluster bootstrap over original files (+ naive CP for comparison);
      a type with no miss uses the file-level Clopper-Pearson bound (the bootstrap would
      give [100, 100]).

Usage (from the project root):
    python -m src.ml.final_test_ci
Output: results/reports/final_test/final_test_ci.txt (+ csv files)
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import SEED, path
from src.ml.eval_common import (
    FINAL_TEST_THR,
    Reporter,
    check_scores_frame,
    clopper_pearson,
    cluster_bootstrap,
    percent,
    require_columns,
    require_file,
)

OFFICE_TYPES = ('docx', 'xlsx', 'pptx')
FPR_COLUMNS = ('source', 'ftype', 'original', 'p')
RECALL_COLUMNS = ('label', 'identical', 'ftype', 'original', 'family', 'p', 'size_old', 'size_new')


def load_saves(rep_dir, thr):
    """Read the real-save scores of the final test (set (a)).

    Args:
        rep_dir: reports folder containing real_edits/v6final_final_*/scores.csv.
        thr: decision threshold.
    Returns:
        DataFrame (simulator rows removed) with extra columns set, alarm and cluster.
    Raises:
        FileNotFoundError: if no score file exists.
    """
    frames = []
    for folder in sorted(rep_dir.glob('real_edits/v6final_final_*')):
        scores = pd.read_csv(require_file(folder / 'scores.csv'))
        require_columns(scores.columns, FPR_COLUMNS, str(folder / 'scores.csv'))
        scores = scores[scores['source'] != 'simulator'].copy()
        scores['set'] = folder.name.replace('v6final_final_', '')
        frames.append(scores)
    if not frames:
        raise FileNotFoundError('no real_edits/v6final_final_* folders in %s - run '
                                'src/ml/run_final_test.ps1 first' % rep_dir)
    saves = pd.concat(frames, ignore_index=True)
    saves['alarm'] = saves['p'] >= thr
    saves['cluster'] = saves['ftype'] + '|' + saves['original'].astype(str)
    return saves


def fpr_row(name, df, rng, n_boot, rep, rows):
    """Print one FPR table row and append its numbers to `rows`.

    Args:
        name: row label.
        df: saves of this row (needs alarm and cluster columns).
        rng: numpy Generator for the bootstrap.
        n_boot: bootstrap resamples.
        rep: Reporter.
        rows: list that collects the numbers for the CSV.
    """
    n, k = len(df), int(df['alarm'].sum())
    files = df.groupby('cluster')['alarm'].any()
    n_files, k_files = len(files), int(files.sum())
    naive_lo, naive_hi = clopper_pearson(k, n)
    if k == 0:
        # No alarm: the bootstrap would collapse to [0, 0]; use the file-level exact bound.
        cluster_lo, cluster_hi = 0.0, clopper_pearson(k_files, n_files)[1]
    else:
        cluster_lo, cluster_hi = cluster_bootstrap(
            df.assign(alarm=df['alarm'].astype(float)), 'alarm', 'cluster', rng, n_boot)
    rep.say('  %-24s %7d %7d %8d %9s  [%s, %s]  [%s, %s]' % (
        name, n, n_files, k, percent(k / n), percent(naive_lo), percent(naive_hi),
        percent(cluster_lo), percent(cluster_hi)))
    rows.append(dict(set=name, saves=n, files=n_files, alarms=k, fpr=k / n, naive_lo=naive_lo,
                     naive_hi=naive_hi, cluster_lo=cluster_lo, cluster_hi=cluster_hi))


def report_false_alarms(saves, rng, n_boot, out_dir, rep):
    """Section (a): false alarms on real saves, with naive and file-clustered intervals.

    Args:
        saves: output of load_saves.
        rng: numpy Generator.
        n_boot: bootstrap resamples.
        out_dir: folder for fpr_ci.csv.
        rep: Reporter.
    """
    rep.say('\n(a) FALSE ALARMS ON REAL SAVES - NapierOne Tiny originals 0041-0100')
    rep.say('    cluster = one original file; every file was saved several times '
            '(4 edit levels x 3 chained saves)\n')
    header = '  %-24s %7s %7s %8s %9s  %-20s  %-24s' % (
        'set', 'saves', 'files', 'alarms', 'FPR', 'naive 95% CI', 'file-clustered 95% CI')
    rep.say(header)
    rep.say('  ' + '-' * (len(header) - 2))
    rows = []
    for name, group in saves.groupby('set'):
        fpr_row(name, group, rng, n_boot, rep, rows)
    rep.say('  ' + '-' * (len(header) - 2))
    for ftype in OFFICE_TYPES:
        fpr_row('ALL tools, %s' % ftype, saves[saves['ftype'] == ftype], rng, n_boot, rep, rows)
    fpr_row('ALL Office+LO', saves[saves['ftype'].isin(OFFICE_TYPES)], rng, n_boot, rep, rows)
    fpr_row('ALL incl. PDF', saves, rng, n_boot, rep, rows)
    rep.say('\n  Note: the same original is saved by Word AND LibreOffice, so pooled rows count '
            'it as ONE file.')
    rep.say('  The file-clustered bound is the honest one: it is wide because only ~60 distinct '
            'files per type exist.')
    pd.DataFrame(rows).to_csv(out_dir / 'fpr_ci.csv', index=False)


def load_ransomware(rep_dir, thr):
    """Read the NapierOne Small scores (set (b)) and keep the real encrypted files.

    Args:
        rep_dir: reports folder containing napierone_v6final/scores.csv.
        thr: decision threshold.
    Returns:
        DataFrame with columns hit (0/1 float) and cluster added.
    Raises:
        FileNotFoundError / ValueError: missing file or columns.
    """
    scores = pd.read_csv(require_file(rep_dir / 'napierone_v6final' / 'scores.csv',
                                      '- run src/ml/run_final_test.ps1 first'))
    require_columns(scores.columns, RECALL_COLUMNS, 'napierone_v6final/scores.csv')
    check_scores_frame(scores, 'napierone_v6final/scores.csv')
    real = scores[(scores['label'] == 1) & (~scores['identical'].astype(bool))].copy()
    check_scores_frame(real, 'real ransomware rows')
    real['hit'] = (real['p'] >= thr).astype(float)
    real['cluster'] = real['ftype'] + '|' + real['original'].astype(str)
    return real


def report_family_recall(real, out_dir, rep):
    """Per-family recall with exact intervals, saved to recall_by_family_ci.csv."""
    rep.say('\n  Per family (each original appears once per family -> exact Clopper-Pearson):')
    rep.say('  %-12s %6s %6s %8s  %-20s %9s %9s' % (
        'family', 'files', 'hits', 'recall', '95% CI', 'median p', 'min p'))
    rows = []
    for family, group in real.groupby('family'):
        n, k = len(group), int(group['hit'].sum())
        low, high = clopper_pearson(k, n)
        rep.say('  %-12s %6d %6d %8s  [%s, %s] %9.3f %9.3f' % (
            family, n, k, percent(k / n), percent(low), percent(high),
            group['p'].median(), group['p'].min()))
        rows.append(dict(family=family, n=n, hits=k, recall=k / n, ci_lo=low, ci_hi=high,
                         median_p=group['p'].median(), min_p=group['p'].min()))
    pd.DataFrame(rows).to_csv(out_dir / 'recall_by_family_ci.csv', index=False)


def report_type_recall(real, rng, n_boot, rep):
    """Per-file-type recall with file-clustered bootstrap intervals."""
    rep.say('\n  Per file type (file-clustered bootstrap):')
    for ftype, group in real.groupby('ftype'):
        n, k = len(group), int(group['hit'].sum())
        if k == n:
            # No miss: the bootstrap collapses to [100, 100]; use the file-level bound instead.
            low, high = 1 - clopper_pearson(0, group['cluster'].nunique())[1], 1.0
        else:
            low, high = cluster_bootstrap(group, 'hit', 'cluster', rng, n_boot)
        rep.say('  %-6s %5d/%-5d = %8s  [%s, %s]  (%d originals)' % (
            ftype, k, n, percent(k / n), percent(low), percent(high),
            group['cluster'].nunique()))


def report_missed(real, thr, out_dir, rep):
    """List the encrypted files scored below the threshold and save missed_files.csv."""
    miss = real[real['hit'] == 0].copy()
    miss['size_change'] = miss['size_new'] - miss['size_old']
    miss = miss.sort_values('p')[['original', 'ftype', 'family', 'size_old', 'size_new',
                                  'size_change', 'p']]
    rep.say('\n  Missed files (%d), score below T = %.2f:' % (len(miss), thr))
    rep.say('  %-18s %-6s %-11s %12s %12s %8s %7s' % (
        'original', 'type', 'family', 'size before', 'size after', 'change', 'score'))
    for row in miss.itertuples():
        rep.say('  %-18s %-6s %-11s %12d %12d %+8d %7.3f' % (
            row.original, row.ftype, row.family, row.size_old, row.size_new,
            row.size_change, row.p))
    repeated = miss['original'].value_counts()
    repeated = repeated[repeated > 1]
    if len(repeated):
        rep.say('  Originals missed by more than one family: %s'
                % ', '.join('%s (%d)' % kv for kv in repeated.items()))
    miss.to_csv(out_dir / 'missed_files.csv', index=False)


def report_recall(real, thr, rng, n_boot, out_dir, rep):
    """Section (b): recall on real ransomware, overall, per family, per type, misses."""
    rep.say('\n\n(b) RECALL ON REAL RANSOMWARE - NapierOne Small originals 0101-0143 (unseen), '
            '8 families')
    rep.say('    cluster = one original file; each original is encrypted by up to 8 families\n')
    n, k = len(real), int(real['hit'].sum())
    naive_lo, naive_hi = clopper_pearson(k, n)
    low, high = cluster_bootstrap(real, 'hit', 'cluster', rng, n_boot)
    rep.say('  Overall: %d/%d = %s | naive CP [%s, %s] | file-clustered bootstrap [%s, %s] | '
            '%d original files' % (k, n, percent(k / n), percent(naive_lo), percent(naive_hi),
                                   percent(low), percent(high), real['cluster'].nunique()))
    report_family_recall(real, out_dir, rep)
    report_type_recall(real, rng, n_boot, rep)
    report_missed(real, thr, out_dir, rep)


def main():
    """Build the final-test report from the saved score files."""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--reports', default=str(path('reports_dir')))
    parser.add_argument('--thr', type=float, default=FINAL_TEST_THR)
    parser.add_argument('--seed', type=int, default=SEED)
    parser.add_argument('--boot', type=int, default=10000, help='bootstrap resamples')
    args = parser.parse_args()
    rep_dir = Path(args.reports)
    out_dir = rep_dir / 'final_test'
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    rep = Reporter()

    rep.say('RANSDET v6 - FINAL TEST REPORT (T = %.2f, fixed before the test)' % args.thr)
    rep.say('=' * 100)
    saves = load_saves(rep_dir, args.thr)
    report_false_alarms(saves, rng, args.boot, out_dir, rep)
    real = load_ransomware(rep_dir, args.thr)
    report_recall(real, args.thr, rng, args.boot, out_dir, rep)
    rep.say('\nSource: NapierOne, Edinburgh Napier University (Davies, Macfarlane, Buchanan 2022).')
    rep.save(out_dir / 'final_test_ci.txt')


if __name__ == '__main__':
    main()
