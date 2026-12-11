"""Stages of the training run, one function per stage (called by train_model.main)."""

import time
from datetime import datetime

import joblib
import pandas as pd
from sklearn.inspection import permutation_importance

from src.features.content_features import LOG_FEATURES
from src.ml.cv import nested_cv
from src.ml.data import check_xy, prepare_frame
from src.ml.metrics import DEFAULT_THRESHOLD, agg, breakdowns, metrics, recall_at_fpr
from src.ml.models import tuned_fit
from src.ml.plots import plot_bars, plot_confusion, plot_importance
from src.ml.reporting import save_tables, show

# Seed offsets keep the tuning splits of each stage distinct but derived from ONE seed.
HOLDOUT_FIT_OFFSET = 7
UNSEEN_FAMILY_OFFSET = 11
UNSEEN_TYPE_OFFSET = 13
REFIT_ALL_OFFSET = 17
IMPORTANCE_REPEATS = 10
LATENCY_SAMPLES = 200
BASELINE_RULE_COLUMN = 'content_change_ratio'
BASELINE_RULE_CUTOFF = 0.5
BREAKDOWN_KEYS_DEV = ('recall_by_scenario', 'fpr_by_scenario', 'fpr_by_edit_kind',
                      'recall_by_true_fraction')
BREAKDOWN_KEYS_HOLDOUT = BREAKDOWN_KEYS_DEV + ('recall_by_file_type', 'fpr_by_file_type')


def baseline_rule(dev):
    """Score a no-training rule so the models have something to beat.

    Args:
        dev: development DataFrame.
    Returns:
        metrics dict of "content_change_ratio > 0.5" on dev.
    """
    rule = metrics(dev['label'], (dev[BASELINE_RULE_COLUMN] > BASELINE_RULE_CUTOFF).astype(float))
    print("\n[Rule baseline] content_change_ratio > 0.5  on dev: recall=%.3f fpr=%.3f f1=%.3f"
          % (rule['recall'], rule['fpr'], rule['f1']))
    return rule


def compare_models(zoo, dev, cols, repeats, seed, tables_dir, reports_dir):
    """Nested grouped CV for every model, plus tables and a comparison plot.

    The best model is chosen by F1 and then by lower FPR: a missed encryption and a false
    alarm both matter, and ties should go to the model that disturbs users less.

    Args:
        zoo: OrderedDict name -> (estimator, grid).
        dev: development DataFrame (never the holdout).
        cols: feature names.
        repeats: CV repeats.
        seed: random seed.
        tables_dir: folder for CSV tables.
        reports_dir: folder for the PNG.
    Returns:
        (best model name, dict name -> out-of-fold scores, comparison mean table).
    """
    fold_tables, oofs, summary = [], {}, {}
    for name, (est, grid) in zoo.items():
        started = time.time()
        folds, oof = nested_cv(name, est, grid, dev, cols, repeats, seed)
        fold_tables.append(folds)
        oofs[name] = oof
        summary[name] = agg(folds.to_dict('records'))
        a = summary[name]
        print("  %-20s F1=%.3f±%.3f  recall=%.3f  FPR=%.3f  PR-AUC=%.3f  (%.0fs)" % (
            name, a.loc['mean', 'f1'], a.loc['std', 'f1'], a.loc['mean', 'recall'],
            a.loc['mean', 'fpr'], a.loc['mean', 'pr_auc'], time.time() - started))
    mean = pd.DataFrame({n: s.loc['mean'] for n, s in summary.items()}).T
    std = pd.DataFrame({n: s.loc['std'] for n, s in summary.items()}).T
    tables_dir.mkdir(parents=True, exist_ok=True)
    mean.to_csv(tables_dir / 'model_comparison_mean.csv')
    std.to_csv(tables_dir / 'model_comparison_std.csv')
    pd.concat(fold_tables).to_csv(tables_dir / 'model_comparison_folds.csv', index=False)
    plot_bars(mean, ['f1', 'recall', 'fpr', 'pr_auc'],
              'Model comparison (dev, grouped nested CV)', reports_dir / 'model_comparison.png')
    best = mean.sort_values(['f1', 'fpr'], ascending=[False, True]).index[0]
    print("  => best model on dev (F1, then FPR): %s" % best)
    return best, oofs, mean


def dev_breakdown(oof_best, best_name, tables_dir):
    """Save and print the out-of-fold breakdown of the best model.

    Args:
        oof_best: out-of-fold scores of the best model.
        best_name: model name (used in file names and titles).
        tables_dir: folder for the CSV tables.
    Returns:
        recall_at_fpr dict for the report.
    """
    tables = breakdowns(oof_best)
    save_tables(tables, 'dev_oof_%s' % best_name.replace(' ', '_'), tables_dir)
    for key in BREAKDOWN_KEYS_DEV:
        if key in tables:
            show('%s [%s, dev OOF]' % (key, best_name), tables[key])
    return recall_at_fpr(oof_best)


def _measure_latency(model, hold, cols):
    """Average single-sample predict_proba time in ms (model only, no feature extraction)."""
    X = prepare_frame(hold.iloc[:LATENCY_SAMPLES], cols)
    started = time.time()
    for i in range(len(X)):
        model.predict_proba(X[i:i + 1])
    return (time.time() - started) / max(1, len(X)) * 1000


def holdout_eval(est, grid, dev, hold, cols, seed, best_name, tables_dir):
    """Fit the best model on dev and score the holdout once.

    Args:
        est: unfitted best estimator.
        grid: its tuning grid.
        dev: development DataFrame.
        hold: holdout DataFrame (first and only evaluation here).
        cols: feature names.
        seed: base seed.
        best_name: model name for reporting.
        tables_dir: folder for the CSV tables.
    Returns:
        (fitted model, holdout scored DataFrame with p, report dict, metrics dict).
    """
    final, best_params = tuned_fit(est, grid, dev, cols, seed + HOLDOUT_FIT_OFFSET)
    X_hold = prepare_frame(hold, cols)
    check_xy(X_hold, hold['label'].values)
    scored = hold.copy()
    scored['p'] = final.predict_proba(X_hold)[:, 1]
    hm = metrics(hold['label'], scored['p'])
    print("  %s %s" % (best_name, best_params))
    print("  recall=%.3f precision=%.3f FPR=%.3f FNR=%.3f F1=%.3f PR-AUC=%.3f ROC-AUC=%.3f" % (
        hm['recall'], hm['precision'], hm['fpr'], hm['fnr'], hm['f1'], hm['pr_auc'],
        hm['roc_auc']))
    print("  confusion: TN=%d FP=%d FN=%d TP=%d" % (hm['tn'], hm['fp'], hm['fn'], hm['tp']))
    tables = breakdowns(scored)
    save_tables(tables, 'holdout', tables_dir)
    for key in BREAKDOWN_KEYS_HOLDOUT:
        if key in tables:
            show('%s [HOLDOUT]' % key, tables[key])
    latency_ms = _measure_latency(final, hold, cols)
    print("\n  Inference latency (model only): %.2f ms / sample" % latency_ms)
    report = dict(model=best_name, best_params=str(best_params), metrics=hm,
                  recall_at_fpr=recall_at_fpr(scored), latency_ms=latency_ms)
    return final, scored, report, hm


def unseen_scenario_family(est, grid, dev, hold, cols, seed):
    """Train without one encryption family and test on that family (+ holdout normals).

    This estimates behaviour against ransomware whose encryption style was never seen.

    Args:
        est: unfitted estimator.
        grid: tuning grid.
        dev: development DataFrame.
        hold: holdout DataFrame.
        cols: feature names.
        seed: base seed.
    Returns:
        dict family -> metrics dict.
    """
    results = {}
    families = sorted(dev.loc[dev['label'] == 1, 'scenario_family'].unique())
    for fam in families:
        train = dev[dev['scenario_family'] != fam]
        test = hold[(hold['scenario_family'] == fam) | (hold['label'] == 0)]
        if test['label'].nunique() < 2:
            continue
        model, _ = tuned_fit(est, grid, train, cols, seed + UNSEEN_FAMILY_OFFSET)
        m = metrics(test['label'], model.predict_proba(prepare_frame(test, cols))[:, 1])
        results[fam] = m
        print("  unseen=%-16s recall=%.3f FPR=%.3f PR-AUC=%.3f ROC-AUC=%.3f "
              "(n_enc=%d, n_norm=%d)" % (fam, m['recall'], m['fpr'], m['pr_auc'],
                                         m['roc_auc'], m['tp'] + m['fn'], m['tn'] + m['fp']))
    return results


def unseen_type_family(est, grid, dev, cols, seed):
    """Leave one file-type family out of training and test on it (all inside dev).

    Args:
        est: unfitted estimator.
        grid: tuning grid.
        dev: development DataFrame.
        cols: feature names.
        seed: base seed.
    Returns:
        dict type family -> metrics dict.
    """
    results = {}
    for fam in sorted(dev['type_family'].unique()):
        train, test = dev[dev['type_family'] != fam], dev[dev['type_family'] == fam]
        if test['label'].nunique() < 2 or train['label'].nunique() < 2:
            continue
        model, _ = tuned_fit(est, grid, train, cols, seed + UNSEEN_TYPE_OFFSET)
        m = metrics(test['label'], model.predict_proba(prepare_frame(test, cols))[:, 1])
        results[fam] = m
        print("  unseen=%-12s recall=%.3f FPR=%.3f PR-AUC=%.3f (groups=%d)" % (
            fam, m['recall'], m['fpr'], m['pr_auc'], test['group_id'].nunique()))
    return results


def importance_report(model, hold, cols, seed, tables_dir, reports_dir):
    """Permutation importance on the holdout, saved as CSV and PNG.

    It measures the drop in average precision when one feature is shuffled; it is not
    causal and is split between correlated features.

    Args:
        model: fitted model.
        hold: holdout DataFrame.
        cols: feature names.
        seed: random seed of the shuffling.
        tables_dir: folder for the CSV.
        reports_dir: folder for the PNG.
    Returns:
        Series of importances sorted in descending order.
    """
    result = permutation_importance(model, prepare_frame(hold, cols), hold['label'].values,
                                    scoring='average_precision', n_repeats=IMPORTANCE_REPEATS,
                                    random_state=seed, n_jobs=-1)
    imp = pd.Series(result.importances_mean, index=cols).sort_values(ascending=False)
    imp.to_csv(tables_dir / 'permutation_importance.csv', header=['importance'])
    print("  (measures the feature's effect on performance, not causality; "
          "affected by correlated features)")
    for name, value in imp.head(10).items():
        print("   %-32s %.4f" % (name, value))
    plot_importance(imp, reports_dir / 'permutation_importance.png')
    return imp


def save_model_bundle(model, cols, best_name, hm, models_dir, reports_dir):
    """Write the joblib bundle that predict.py loads and the holdout confusion matrix.

    The bundle keys are part of the contract with predict.py and must not change. The stored
    threshold stays 0.5; the deployed cut-off is chosen later by threshold_study.

    Args:
        model: fitted model (trained on dev only).
        cols: feature names, stored so prediction uses the same order.
        best_name: model name.
        hm: holdout metrics dict (for the confusion matrix figure).
        models_dir: output folder.
        reports_dir: folder for the confusion matrix PNG.
    Returns:
        the bundle dict.
    """
    plot_confusion(hm, reports_dir / 'confusion_matrix_holdout.png')
    bundle = dict(model=model, features=cols, threshold=DEFAULT_THRESHOLD,
                  model_name=best_name, log_features=list(LOG_FEATURES), version=2,
                  created=datetime.now().isoformat(), trained_on='dev only')
    models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, models_dir / 'ransdet_model.joblib')
    return bundle


def save_refit_all(bundle, est, grid, df, cols, seed, models_dir):
    """Optionally refit the best model on dev + holdout and save it separately.

    Args:
        bundle: the dev-only bundle (copied with a new model).
        est: unfitted estimator.
        grid: tuning grid.
        df: the full feature table.
        cols: feature names.
        seed: base seed.
        models_dir: output folder.
    """
    model, _ = tuned_fit(est, grid, df, cols, seed + REFIT_ALL_OFFSET)
    joblib.dump(dict(bundle, model=model, trained_on='dev+holdout'),
                models_dir / 'ransdet_model_all.joblib')

