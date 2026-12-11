"""Feature ablation: how much does performance drop when a feature group is removed?"""

from collections import OrderedDict

import pandas as pd

from src.features.content_features import BASE_FEATURE_NAMES, FEATURE_GROUPS
from src.ml.cv import repeated_cv_fixed
from src.ml.metrics import agg, breakdowns
from src.ml.models import fixed_rf
from src.ml.plots import plot_bars

# Hand-picked columns that make up the "randomness only" feature set.
RANDOMNESS_CORE = ['entropy_after', 'chi_square_after', 'compression_ratio']


def ablation_sets(cols):
    """Feature subsets compared in the ablation.

    Args:
        cols: all model feature names.
    Returns:
        OrderedDict set name -> list of feature names (order inside a set does not matter to
        the forest).
    """
    groups = FEATURE_GROUPS
    base = [c for c in BASE_FEATURE_NAMES if c in cols]

    def without(*names):
        return [c for c in cols if c not in names]

    return OrderedDict([
        ('full', cols),
        ('no_content_change_ratio', without('content_change_ratio')),
        ('no_aligned_change_group', without(*groups['change_aligned'])),
        ('no_deep_structure', without(*groups['deep_structure'])),
        ('no_aligned_and_no_deep',
         without(*(groups['change_aligned'] + groups['deep_structure']))),
        ('no_structure_at_all', without('structure_broken', *groups['deep_structure'])),
        ('base_23_only', base),
        ('base_23+shift_robust', base + groups['shift_robust']),
        ('base_23+deep_structure', base + groups['deep_structure']),
        ('base_23+new_randomness', base + groups['new_randomness']),
        ('randomness_only', RANDOMNESS_CORE + groups['new_randomness']),
    ])


def _hard_edit_stats(oof):
    """FPR on large/resave edits and recall of the smallest partial-encryption bin."""
    parts = breakdowns(oof)
    fpr_hard = parts['fpr_by_edit_kind']['fpr'].reindex(['large', 'resave']).mean()
    recall_small = (parts['recall_by_true_fraction']['recall'].iloc[0]
                    if 'recall_by_true_fraction' in parts else float('nan'))
    return float(fpr_hard), float(recall_small)


def run_ablation(dev, cols, repeats, seed, quick, tables_dir, reports_dir):
    """Run the fixed Random Forest on every feature subset with identical splits.

    Args:
        dev: development DataFrame.
        cols: all feature names.
        repeats: CV repeats.
        seed: random seed (same folds for every subset).
        quick: fewer trees.
        tables_dir: where ablation.csv is written.
        reports_dir: where ablation.png is written.
    Returns:
        DataFrame indexed by subset name (mean metrics + hard-edit statistics).
    """
    mean_metrics, hard = {}, {}
    for name, feats in ablation_sets(cols).items():
        rows, oof = repeated_cv_fixed(lambda: fixed_rf(seed, quick), dev, feats, repeats, seed)
        a = agg(rows)
        mean_metrics[name] = a.loc['mean']
        fpr_hard, recall_small = _hard_edit_stats(oof)
        hard[name] = dict(fpr_hard_edits=fpr_hard, recall_smallest_partial=recall_small,
                          n_features=len(feats))
        print("  %-26s F1=%.3f recall=%.3f FPR=%.3f | FPR(large/resave edits)=%.3f | "
              "recall(smallest partial)=%.3f" % (name, a.loc['mean', 'f1'],
                                                a.loc['mean', 'recall'], a.loc['mean', 'fpr'],
                                                fpr_hard, recall_small))
    table = pd.DataFrame(mean_metrics).T.join(pd.DataFrame(hard).T)
    tables_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(tables_dir / 'ablation.csv')
    plot_bars(table, ['f1', 'recall', 'fpr', 'fpr_hard_edits'],
              'Feature ablation (RF, dev grouped CV)', reports_dir / 'ablation.png')
    return table
