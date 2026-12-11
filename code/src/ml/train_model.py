"""
train_model.py - train and evaluate encryption-detection models without leaking test data.

  1. Group = the original file (group_id). All variants of one file stay together.
  2. A final holdout (20% of the original files) is set aside first and used only once.
  3. On the rest (dev): repeated StratifiedGroupKFold + inner tuning (nested CV), so no
     tuning ever happens on test data.
  4. Logistic Regression / KNN / Random Forest / XGBoost (if installed) / SVM (--with-svm)
     are compared on exactly the same splits.
  5. Ablation: remove features/groups and measure how much performance drops.
  6. Leave-one-scenario-family-out and leave-one-file-type-family-out (generalisation to
     encryption styles / file types the model never saw).
  7. Reports: recall / precision / FPR / FNR / F1 / PR-AUC / ROC-AUC per scenario, file type
     and encrypted fraction.

The seed, split settings and model settings come from config/config.json; command-line
arguments override them for one run. The effective settings are printed and written to
<reports dir>/run_settings.json.

Run from the project root:
    python -m src.ml.train_model             # full run
    python -m src.ml.train_model --quick     # faster (one repeat, fewer trees)
    python -m src.ml.train_model --seed 7 --repeats 2

Module layout: data.py (loading/validation), splits.py, models.py, cv.py, metrics.py,
ablation.py, train_steps.py (stages), plots.py, reporting.py.
"""

import argparse
import time
import warnings
from pathlib import Path

import pandas as pd

from src.config import SEED, SPLIT
from src.ml.ablation import run_ablation
from src.ml.data import REQUIRED_COLS, load_data, make_holdout, prepare_frame  # noqa: F401
from src.ml.metrics import agg, breakdowns, metrics, recall_at_fpr  # noqa: F401
from src.ml.models import fixed_rf, model_zoo, tuned_fit  # noqa: F401
from src.ml.plots import plot_bars  # noqa: F401
from src.ml.reporting import (  # noqa: F401
    DEFAULT_CSV,
    MODELS_DIR,
    REPORTS_DIR,
    TABLES_DIR,
    announce_run,
    run_settings,
    save_tables,
    show,
    write_json,
)
from src.ml.splits import sgkf  # noqa: F401
from src.ml.train_steps import (
    baseline_rule,
    compare_models,
    dev_breakdown,
    holdout_eval,
    importance_report,
    save_model_bundle,
    save_refit_all,
    unseen_scenario_family,
    unseen_type_family,
)

# Names other scripts import from here (kept for backward compatibility).
FEATURES_CSV = DEFAULT_CSV


def parse_args(argv=None):
    """Read command-line arguments; defaults come from config/config.json.

    Args:
        argv: list of arguments (default: sys.argv[1:]).
    Returns:
        argparse.Namespace with csv, models_dir, reports_dir, seed, repeats, quick,
        with_svm, refit_all and allow_fillna. With --quick, repeats is forced to 1.
    """
    ap = argparse.ArgumentParser(description="Train and evaluate the ransomware detector.")
    ap.add_argument('--csv', type=Path, default=DEFAULT_CSV, help='features CSV')
    ap.add_argument('--models-dir', type=Path, default=MODELS_DIR, help='where the model is saved')
    ap.add_argument('--reports-dir', type=Path, default=REPORTS_DIR, help='where reports are saved')
    ap.add_argument('--seed', type=int, default=SEED, help='one seed for every split/model')
    ap.add_argument('--repeats', type=int, default=SPLIT['cv_repeats'],
                    help='outer CV repeats')
    ap.add_argument('--quick', action='store_true', help='one repeat, fewer trees')
    ap.add_argument('--with-svm', action='store_true', help='also compare an RBF SVM')
    ap.add_argument('--refit-all', action='store_true',
                    help='also save a model trained on dev+holdout')
    ap.add_argument('--allow-fillna', action='store_true',
                    help='replace NaN features with 0 instead of failing')
    args = ap.parse_args(argv)
    if args.quick:
        args.repeats = 1
    return args


def _split_summary(df, dev, hold):
    """Print the dev/holdout sizes and return them for the run settings."""
    sizes = dict(n_rows=len(df), n_groups=int(df['group_id'].nunique()),
                 n_dev_rows=len(dev), n_dev_groups=int(dev['group_id'].nunique()),
                 n_holdout_rows=len(hold), n_holdout_groups=int(hold['group_id'].nunique()))
    print("\nDev    : %d rows / %d groups" % (sizes['n_dev_rows'], sizes['n_dev_groups']))
    print("Holdout: %d rows / %d groups (used only once, at the end)" %
          (sizes['n_holdout_rows'], sizes['n_holdout_groups']))
    return sizes


def _dev_experiments(args, zoo, dev, cols, tables_dir, reports_dir, report):
    """Stages 0-3: baseline rule, model comparison, dev breakdown and ablation.

    Returns:
        name of the best model. Results are added to ``report``.
    """
    report['rule_content_change_gt_0.5_on_dev'] = baseline_rule(dev)
    print("\n=== 1) Model comparison (nested grouped CV, %d repeat(s)) ===" % args.repeats)
    best_name, oofs, comp = compare_models(zoo, dev, cols, args.repeats, args.seed,
                                           tables_dir, reports_dir)
    report['model_comparison'] = {n: {k: float(v) for k, v in comp.loc[n].items()}
                                  for n in comp.index}
    report['best_model'] = best_name
    report['dev_recall_at_fpr'] = dev_breakdown(oofs[best_name], best_name, tables_dir)
    print("\n=== 2) Feature ablation (fixed Random Forest, same splits) ===")
    abl = run_ablation(dev, cols, args.repeats, args.seed, args.quick, tables_dir, reports_dir)
    report['ablation'] = {n: {k: float(v) for k, v in abl.loc[n].items()} for n in abl.index}
    return best_name


def _holdout_experiments(args, zoo, best_name, dev, hold, cols, tables_dir, reports_dir,
                         report):
    """Stages 4-7: holdout evaluation, unseen families, importance and model saving.

    Returns:
        (dev-only bundle, estimator, grid) so the caller can refit on all data.
    """
    est, grid = zoo[best_name]
    print("\n=== 3) Final model on HOLDOUT (original files never seen) ===")
    final, _, hold_report, hm = holdout_eval(est, grid, dev, hold, cols, args.seed, best_name,
                                             tables_dir)
    report['holdout'] = hold_report
    print("\n=== 4) Unseen encryption family (train without it, test on holdout) ===")
    report['unseen_scenario_family'] = unseen_scenario_family(est, grid, dev, hold, cols,
                                                              args.seed)
    print("\n=== 5) Unseen file-type family (on all of dev) ===")
    report['unseen_type_family'] = unseen_type_family(est, grid, dev, cols, args.seed)
    print("\n=== 6) Permutation importance (holdout, average_precision) ===")
    imp = importance_report(final, hold, cols, args.seed, tables_dir, reports_dir)
    report['permutation_importance_top10'] = {k: float(v) for k, v in imp.head(10).items()}
    bundle = save_model_bundle(final, cols, best_name, hm, args.models_dir, reports_dir)
    return bundle, est, grid


def main(argv=None):
    """Run the whole training and evaluation pipeline.

    Args:
        argv: optional argument list (default: sys.argv[1:]).
    Raises:
        ValueError / AssertionError: on invalid data or a train/test leak (by design).
    """
    args = parse_args(argv)
    warnings.filterwarnings('ignore')
    tables_dir = args.reports_dir / 'tables'
    started = time.time()
    announce_run("RANSDET - training", run_settings(args), args.reports_dir)

    df, cols = load_data(args.csv, allow_fillna=args.allow_fillna)
    dev, hold = make_holdout(df, args.seed)
    sizes = _split_summary(df, dev, hold)
    write_json(run_settings(args, sizes), args.reports_dir / 'run_settings.json')
    pos_weight = float((dev['label'] == 0).sum() / max(1, (dev['label'] == 1).sum()))
    zoo = model_zoo(args.seed, pos_weight, args.with_svm, args.quick)
    report = dict(timestamp=pd.Timestamp.now().isoformat(), seed=args.seed, features=cols,
                  repeats=args.repeats, **sizes)

    best_name = _dev_experiments(args, zoo, dev, cols, tables_dir, args.reports_dir, report)
    bundle, est, grid = _holdout_experiments(args, zoo, best_name, dev, hold, cols, tables_dir,
                                             args.reports_dir, report)
    if args.refit_all:
        save_refit_all(bundle, est, grid, df, cols, args.seed, args.models_dir)
    write_json(report, args.reports_dir / 'training_report.json')
    print("\nSaved: %s  and reports in %s  (%.0fs total)" % (
        args.models_dir / 'ransdet_model.joblib', args.reports_dir, time.time() - started))
    print("Note: these results are on simulator-generated data - not proof of real-world "
          "performance against real ransomware.")


if __name__ == "__main__":
    main()
