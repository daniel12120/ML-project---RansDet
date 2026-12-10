"""Repeated grouped cross-validation loops (nested and fixed-model)."""

import pandas as pd

from src.config import SPLIT
from src.ml.data import check_xy, prepare_frame
from src.ml.metrics import metrics
from src.ml.models import tuned_fit
from src.ml.splits import grouped_folds

# Columns kept next to every out-of-fold score so breakdowns can be computed afterwards.
OOF_COLUMNS = ['label', 'scenario', 'scenario_family', 'edit_kind', 'file_type',
               'encrypted_fraction_true']
# Seed offset of the inner tuning loop, so it differs from the outer split seed.
INNER_SEED_OFFSET = 100


def _oof_frame(valid, p):
    """Copy the breakdown columns of the validation rows and attach the scores ``p``."""
    out = valid[OOF_COLUMNS].copy()
    out['p'] = p
    return out


def nested_cv(name, est, grid, dev, cols, repeats, seed):
    """Nested grouped CV: outer folds measure, inner folds tune on the training part only.

    Args:
        name: model name stored in the result rows.
        est: unfitted estimator.
        grid: tuning grid.
        dev: development DataFrame (the holdout must not be passed here).
        cols: feature column names.
        repeats: how many times the outer CV is repeated with a new shuffle.
        seed: base seed; repeat r uses seed + r.
    Returns:
        (per-fold metrics DataFrame, out-of-fold scores DataFrame).
    """
    fold_rows, oof = [], []
    for r in range(repeats):
        for k, (tr, va) in enumerate(grouped_folds(dev, SPLIT['cv_n_splits'], seed + r)):
            train, valid = dev.iloc[tr], dev.iloc[va]
            model, best = tuned_fit(est, grid, train, cols, seed + INNER_SEED_OFFSET + r)
            p = model.predict_proba(prepare_frame(valid, cols))[:, 1]
            row = metrics(valid['label'], p)
            row.update(model=name, repeat=r, fold=k, best_params=str(best))
            fold_rows.append(row)
            scored = _oof_frame(valid, p)
            scored['repeat'], scored['model'] = r, name
            oof.append(scored)
    return pd.DataFrame(fold_rows), pd.concat(oof, ignore_index=True)


def repeated_cv_fixed(make_model, dev, cols, repeats, seed):
    """Repeated grouped CV of an untuned model (same folds as ``nested_cv``).

    Args:
        make_model: zero-argument factory returning a fresh unfitted model per fold.
        dev: development DataFrame.
        cols: feature column names.
        repeats: number of repeats.
        seed: base seed; repeat r uses seed + r.
    Returns:
        (list of metric dicts, out-of-fold scores DataFrame).
    """
    rows, oof = [], []
    for r in range(repeats):
        for tr, va in grouped_folds(dev, SPLIT['cv_n_splits'], seed + r):
            train, valid = dev.iloc[tr], dev.iloc[va]
            X_train = prepare_frame(train, cols)
            check_xy(X_train, train['label'].values)
            model = make_model()
            model.fit(X_train, train['label'].values)
            p = model.predict_proba(prepare_frame(valid, cols))[:, 1]
            rows.append(metrics(valid['label'], p))
            oof.append(_oof_frame(valid, p))
    return rows, pd.concat(oof, ignore_index=True)
