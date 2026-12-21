"""
threshold_study.py - choose the decision threshold in an honest way.

The problem:
    The model gives every file a score p between 0 and 1; the verdict is "SUSPICIOUS" when
    p >= threshold. On unseen partial_inplace encryption ROC-AUC was 0.9999 but recall was
    0.47 at 0.5, so the ranking is fine and the threshold (or calibration) is the problem.
    This script measures that and picks the threshold with a stated rule.

Steps:
    1. predict_proba scores on dev only (no holdout), two ways:
         a) "full OOF": the model saw every encryption family (how the deployed model
            behaves) -> used to measure FPR on normal files.
         b) "hidden-family": per encryption family, train without it and test on it
            -> recall on encryption it never saw (pessimistic on purpose).
       Both are grouped: one original file is never split between train and test.
    2. Histogram per scenario.
    3. Threshold table: recall / FPR / precision with 95% cluster-bootstrap CIs (resampling
       original files, not rows, because rows of one file are not independent).
    4. Pick the threshold: the lowest threshold with FPR <= target on dev (lowest = highest
       recall).
    5. Test the picked thresholds on the holdout (an indicator only) and on --eval-csv, new
       data from brand-new original files (the real independent test).

The choice uses dev only; the holdout is never used for choosing. This script does not
change the model or the threshold stored in ransdet_model.joblib.

Run from the project root (the seed must match the training seed so dev/holdout agree):
    python -m src.ml.threshold_study
    python -m src.ml.threshold_study --quick
    python -m src.ml.threshold_study --eval-csv results/features/new_features.csv
"""

import argparse
import time
import warnings
from pathlib import Path

import pandas as pd

from src.config import SEED, SPLIT
from src.ml.data import load_data, load_independent, make_holdout
from src.ml.plots import plot_hist
from src.ml.reporting import (
    DEFAULT_CSV,
    REPORTS_DIR,
    announce_run,
    run_settings,
    write_json,
)
from src.ml.threshold_report import (
    print_external,
    print_picks,
    print_sanity,
    print_threshold_table,
)
from src.ml.threshold_scores import collect_scores, evaluate_external
from src.ml.thresholds import (
    DEFAULT_BOOTSTRAP,
    DEFAULT_TARGETS,
    GRID_T,
    QUICK_BOOTSTRAP,
    REF_TARGET,
    TABLE_T,
    pick_threshold,
    rates_table,
    sanity_check,
)

# Names other scripts import from here (kept for backward compatibility).
FEATURES_CSV = DEFAULT_CSV
OUT_DIR = REPORTS_DIR / 'threshold'


def parse_args(argv=None):
    """Read command-line arguments; defaults come from config/config.json.

    Args:
        argv: list of arguments (default: sys.argv[1:]).
    Returns:
        argparse.Namespace (csv, eval_csv, out_dir, seed, repeats, boot, targets, quick,
        allow_fillna). With --quick, repeats=1 and boot=QUICK_BOOTSTRAP.
    """
    ap = argparse.ArgumentParser(description="Pick the decision threshold from dev data.")
    ap.add_argument('--csv', type=Path, default=DEFAULT_CSV, help='features CSV')
    ap.add_argument('--eval-csv', type=Path, default=None,
                    help='features.csv for brand-new original files (independent test)')
    ap.add_argument('--out-dir', type=Path, default=OUT_DIR, help='where results are written')
    ap.add_argument('--seed', type=int, default=SEED,
                    help='must match the training seed (same dev/holdout)')
    ap.add_argument('--repeats', type=int, default=SPLIT['cv_repeats'])
    ap.add_argument('--boot', type=int, default=DEFAULT_BOOTSTRAP,
                    help='bootstrap resamples')
    ap.add_argument('--targets', type=float, nargs='+', default=list(DEFAULT_TARGETS),
                    help='FPR targets to pick a threshold for')
    ap.add_argument('--quick', action='store_true')
    ap.add_argument('--allow-fillna', action='store_true',
                    help='replace NaN features with 0 instead of failing')
    args = ap.parse_args(argv)
    if args.quick:
        args.repeats, args.boot = 1, QUICK_BOOTSTRAP
    return args


def _per_family_tables(enc_hidden, normals, boot, seed):
    """Rates per hidden family on the report threshold list."""
    tables = []
    for fam, e in enc_hidden.groupby('hidden'):
        t = rates_table(e, normals, TABLE_T, boot=boot, seed=seed)
        t.insert(0, 'view', 'hidden:' + fam)
        tables.append(t)
    return tables


def _dev_tables(enc_hidden, enc_full, normals, args):
    """Build the pooled / all-seen / per-family dev tables and save them.

    Returns:
        (pooled hidden table, all-views table).
    """
    pooled = rates_table(enc_hidden, normals, TABLE_T, boot=args.boot, seed=args.seed)
    pooled.insert(0, 'view', 'hidden_family_pooled')
    seen = rates_table(enc_full, normals, TABLE_T, boot=args.boot, seed=args.seed)
    seen.insert(0, 'view', 'full_model_all_seen')
    every = pd.concat([pooled, seen] + _per_family_tables(enc_hidden, normals, args.boot,
                                                          args.seed), ignore_index=True)
    every.to_csv(args.out_dir / 'threshold_table_dev.csv', index=False)
    return pooled, every


def _pick_table(picks, grid_hidden, grid_seen):
    """DataFrame of recall/FPR (with CIs) at every picked threshold."""
    rows = []
    for name, t in picks.items():
        if t is None:
            continue
        h = grid_hidden[grid_hidden['threshold'] == t].iloc[0]
        s = grid_seen[grid_seen['threshold'] == t].iloc[0]
        rows.append(dict(target=name, threshold=t, recall_hidden=h['recall'],
                         recall_hidden_lo=h['recall_lo'], recall_hidden_hi=h['recall_hi'],
                         recall_all_seen=s['recall'], fpr=h['fpr'], fpr_lo=h['fpr_lo'],
                         fpr_hi=h['fpr_hi']))
    return pd.DataFrame(rows)


def _external_stage(args, dev, hold, df, cols, picks, report):
    """Step 5: evaluate the picked thresholds on the holdout and optional new data."""
    print("\n=== 5a) HOLDOUT - an indicator, not proof (thresholds were picked from dev "
          "before looking at it) ===")
    ext, _, n_files = evaluate_external(dev, hold, cols, picks, args.seed, args.quick, args.boot)
    ext.to_csv(args.out_dir / 'eval_holdout.csv', index=False)
    print_external(ext, picks, n_files)
    report['holdout_eval'] = ext.to_dict('records')
    if not args.eval_csv:
        return
    print("\n=== 5b) Independent data: %s ===" % args.eval_csv)
    ev, overlap = load_independent(args.eval_csv, cols, df['group_id'], args.allow_fillna)
    if overlap:
        print("  [WARN] %d group_id(s) also exist in the original data - not fully "
              "independent!" % overlap)
    ext2, _, n_files2 = evaluate_external(dev, ev, cols, picks, args.seed, args.quick, args.boot)
    ext2.to_csv(args.out_dir / 'eval_independent.csv', index=False)
    print_external(ext2, picks, n_files2)
    report['independent_eval'] = ext2.to_dict('records')
    report['independent_group_overlap'] = overlap


def main(argv=None):
    """Run the threshold study end to end.

    Args:
        argv: optional argument list (default: sys.argv[1:]).
    Raises:
        ValueError / AssertionError: on invalid data or a train/test leak (by design).
    """
    args = parse_args(argv)
    warnings.filterwarnings('ignore')
    started = time.time()
    announce_run("RANSDET - threshold study", run_settings(args), args.out_dir)
    df, cols = load_data(args.csv, allow_fillna=args.allow_fillna)
    dev, hold = make_holdout(df, args.seed)
    print("\nDev: %d rows / %d groups | Holdout: %d rows / %d groups (not used for choosing)"
          % (len(dev), dev['group_id'].nunique(), len(hold), hold['group_id'].nunique()))

    print("\n=== 1) predict_proba on dev (grouped OOF + hidden-family) ... ===")
    full, hidden = collect_scores(dev, cols, args.repeats, args.seed, args.quick)
    full.to_csv(args.out_dir / 'scores_full_oof.csv', index=False)
    hidden.to_csv(args.out_dir / 'scores_hidden_family.csv', index=False)
    normals = full[full['label'] == 0]
    enc_hidden = hidden[(hidden['label'] == 1) & (hidden['scenario_family'] == hidden['hidden'])]
    enc_full = full[full['label'] == 1]

    # FPR does not depend on the view (same normals), so the pick uses the hidden-family grid.
    grid_hidden = rates_table(enc_hidden, normals, GRID_T, boot=args.boot, seed=args.seed)
    grid_seen = rates_table(enc_full, normals, GRID_T, boot=args.boot, seed=args.seed)
    picks = {('fpr<=%g%%' % (t * 100)): pick_threshold(grid_hidden, t) for t in args.targets}
    pooled, every = _dev_tables(enc_hidden, enc_full, normals, args)

    sanity, _ = sanity_check(hidden, full, picks.get(REF_TARGET))
    sanity.to_csv(args.out_dir / 'sanity_scores_by_hidden_family.csv')
    print_sanity(sanity)
    print_threshold_table(pooled, every)
    pick_df = _pick_table(picks, grid_hidden, grid_seen)
    pick_df.to_csv(args.out_dir / 'picked_thresholds.csv', index=False)
    print_picks(picks, pick_df, dev['group_id'].nunique())
    plot_hist(full, hidden, picks, args.out_dir / 'score_histograms.png')

    report = dict(timestamp=pd.Timestamp.now().isoformat(), seed=args.seed,
                  repeats=args.repeats, n_dev_groups=int(dev['group_id'].nunique()),
                  picks=picks, picked_table=pick_df.to_dict('records'),
                  note="Chosen from dev only. These results are on simulator-generated data.")
    _external_stage(args, dev, hold, df, cols, picks, report)
    write_json(report, args.out_dir / 'threshold_report.json')
    print("\nSaved in: %s  (%.0fs)" % (args.out_dir, time.time() - started))
    print("The saved model and its threshold=0.5 were not changed. Automatic stop/isolation "
          "stays disabled")
    print("until the safety and recovery tests pass (nothing here enables it).")


if __name__ == "__main__":
    main()
