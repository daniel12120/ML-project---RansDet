"""Out-of-fold and hidden-family scores used to study decision thresholds."""

import pandas as pd

from src.config import SPLIT
from src.ml.data import check_xy, prepare_frame
from src.ml.models import fixed_rf
from src.ml.splits import grouped_folds
from src.ml.thresholds import rates_table

# Columns carried next to every score for the later breakdowns.
META = ['group_id', 'label', 'scenario', 'scenario_family', 'edit_kind', 'file_type',
        'encrypted_fraction_true']
EVAL_COLUMNS = ['group_id', 'label', 'scenario_family']
# Seed arithmetic: every model gets its own seed derived from the single base seed.
REPEAT_SEED_STRIDE = 1000
FOLD_SEED_STRIDE = 10
EXTERNAL_FULL_OFFSET = 5
EXTERNAL_HIDDEN_OFFSET = 50


def fit_predict(train, test, cols, seed, quick):
    """Fit the fixed Random Forest on ``train`` and score ``test``.

    Args:
        train: training DataFrame (label + features).
        test: DataFrame to score.
        cols: feature names.
        seed: model seed.
        quick: use fewer trees.
    Returns:
        1-D array of probabilities of the encrypted class.
    """
    X = prepare_frame(train, cols)
    check_xy(X, train['label'].values)
    model = fixed_rf(seed, quick)
    model.fit(X, train['label'].values)
    return model.predict_proba(prepare_frame(test, cols))[:, 1]


def encryption_families(dev):
    """Sorted encryption scenario families present among the encrypted rows of ``dev``."""
    return sorted(dev.loc[dev['label'] == 1, 'scenario_family'].unique())


def _hidden_fold_scores(trd, vad, fams, meta, cols, seed, quick):
    """Score one fold once per family, with that family removed from training."""
    parts = []
    for i, fam in enumerate(fams):
        trh = trd[trd['scenario_family'] != fam]
        vh = vad[(vad['scenario_family'] == fam) | (vad['label'] == 0)]
        if trh['label'].nunique() < 2 or vh['label'].nunique() < 2:
            continue
        h = vh[meta].copy()
        h['p'] = fit_predict(trh, vh, cols, seed + 1 + i, quick)
        h['hidden'] = fam
        parts.append(h)
    return parts


def collect_scores(dev, cols, repeats, seed, quick):
    """Grouped out-of-fold scores on dev, with and without each encryption family.

    "full" mimics the deployed model (all families seen) and measures FPR on normals;
    "hidden" removes one family from training to measure recall on unseen encryption.
    One original file never sits in both train and test.

    Args:
        dev: development DataFrame (holdout excluded).
        cols: feature names.
        repeats: CV repeats.
        seed: base seed.
        quick: use fewer trees.
    Returns:
        (full DataFrame, hidden DataFrame), both with a p column.
    """
    meta = [c for c in META if c in dev.columns]
    fams = encryption_families(dev)
    full, hidden = [], []
    for r in range(repeats):
        for k, (tr, va) in enumerate(grouped_folds(dev, SPLIT['cv_n_splits'], seed + r)):
            trd, vad = dev.iloc[tr], dev.iloc[va]
            fold_seed = seed + REPEAT_SEED_STRIDE * r + FOLD_SEED_STRIDE * k
            f = vad[meta].copy()
            f['p'] = fit_predict(trd, vad, cols, fold_seed, quick)
            f['repeat'], f['fold'] = r, k
            full.append(f)
            for h in _hidden_fold_scores(trd, vad, fams, meta, cols, fold_seed, quick):
                h['repeat'], h['fold'] = r, k
                hidden.append(h)
    return pd.concat(full, ignore_index=True), pd.concat(hidden, ignore_index=True)


def _hidden_external(dev, ev, cols, seed, quick):
    """Scores of ``ev`` encrypted rows from models trained without their own family."""
    parts = []
    for i, fam in enumerate(encryption_families(dev)):
        test = ev[(ev['scenario_family'] == fam) & (ev['label'] == 1)]
        if test.empty:
            continue
        h = test[EVAL_COLUMNS].copy()
        train = dev[dev['scenario_family'] != fam]
        h['p'] = fit_predict(train, test, cols, seed + EXTERNAL_HIDDEN_OFFSET + i, quick)
        h['hidden'] = fam
        parts.append(h)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def evaluate_external(dev, ev, cols, thr_map, seed, quick, boot):
    """Rate picked thresholds on new data: full model and hidden-family views.

    Args:
        dev: development DataFrame the models are trained on.
        ev: holdout or independent DataFrame (never used to pick thresholds).
        cols: feature names.
        thr_map: dict target name -> threshold or None.
        seed: base seed.
        quick: use fewer trees.
        boot: bootstrap resamples.
    Returns:
        (rates DataFrame with a view column, number of normal rows, number of files in ev).
    """
    full = ev[EVAL_COLUMNS].copy()
    full['p'] = fit_predict(dev, ev, cols, seed + EXTERNAL_FULL_OFFSET, quick)
    hid = _hidden_external(dev, ev, cols, seed, quick)
    nor = full[full['label'] == 0]
    thr = sorted({t for t in thr_map.values() if t is not None} | {0.5})
    out = []
    for view, enc in (('full_model (all families seen)', full[full['label'] == 1]),
                      ('hidden_family (new encryption)', hid)):
        if enc.empty or nor.empty:
            continue
        table = rates_table(enc, nor, thr, boot=boot, seed=seed)
        table.insert(0, 'view', view)
        out.append(table)
        if view.startswith('hidden'):
            for fam, e in enc.groupby('hidden'):
                per_family = rates_table(e, nor, thr, boot=boot, seed=seed)
                per_family.insert(0, 'view', 'hidden:' + fam)
                out.append(per_family)
    return pd.concat(out, ignore_index=True), len(nor), full['group_id'].nunique()
