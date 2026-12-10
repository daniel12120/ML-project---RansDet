"""Loading, validation and preprocessing of the feature table.

Every function here either returns clean data or raises ``ValueError`` with a clear message.
Nothing is silently repaired: a NaN in the features means the feature extractor has a bug and
the training run must stop, not continue on made-up zeros.
"""

import numpy as np
import pandas as pd

from src.config import SPLIT
from src.features.content_features import LOG_FEATURES, MODEL_FEATURE_NAMES
from src.ml.splits import assert_no_group_overlap, sgkf

# Columns used for grouping, stratification and the per-scenario reports.
REQUIRED_COLS = {'label', 'group_id', 'file_type', 'scenario', 'scenario_family',
                 'type_family'}


def validate_frame(df, allow_fillna=False):
    """Check that a feature table is safe to train on and return the feature column list.

    Args:
        df: DataFrame read from the features CSV (modified in place only when
            ``allow_fillna`` is True).
        allow_fillna: if True, NaN in the features is replaced with 0 and a warning is
            printed. Off by default so that broken extraction fails loudly.
    Returns:
        list of feature column names, in exactly the order of MODEL_FEATURE_NAMES (the
        order the saved model and predict.py rely on).
    Raises:
        ValueError: missing columns, empty table, NaN/inf in features, labels outside
            {0, 1}, or only one class present.
    """
    if df.empty:
        raise ValueError("the features table has no rows")
    missing = REQUIRED_COLS - set(df.columns)
    if missing:
        raise ValueError("features CSV is missing columns %s - rebuild it with "
                         "build_dataset.py" % sorted(missing))
    feature_cols = list(MODEL_FEATURE_NAMES)
    missing_feats = [c for c in feature_cols if c not in df.columns]
    if missing_feats:
        raise ValueError("features missing in the CSV: %s" % missing_feats)

    values = df[feature_cols].astype(float)
    if values.isnull().any().any():
        bad = values.columns[values.isnull().any()].tolist()
        if not allow_fillna:
            raise ValueError("NaN in feature columns %s (pass allow_fillna=True to replace "
                             "them with 0 explicitly)" % bad)
        print("[WARN] NaN in %s - replaced with 0 (allow_fillna=True)" % bad)
        df[feature_cols] = values.fillna(0)
    if not np.isfinite(df[feature_cols].astype(float).values).all():
        raise ValueError("inf values found in the feature columns")

    labels = set(df['label'].unique().tolist())
    if not labels <= {0, 1}:
        raise ValueError("labels must be 0/1 only, found %s" % sorted(labels))
    if labels != {0, 1}:
        raise ValueError("both classes (0 and 1) must be present, found %s" % sorted(labels))
    assert feature_cols == list(MODEL_FEATURE_NAMES), "feature order differs from the model"
    return feature_cols


def prepare_frame(df, cols):
    """Turn feature columns into a float matrix with the same transform as the live agent.

    Chi-square features are heavy-tailed, so they get log1p exactly as to_model_vector in
    content_features does at prediction time (a mismatch here would silently skew scores).

    Args:
        df: DataFrame containing every column in ``cols``.
        cols: feature column names, in model order.
    Returns:
        numpy array of shape (len(df), len(cols)).
    """
    X = df[cols].astype(float).copy()
    for c in cols:
        if c in LOG_FEATURES:
            X[c] = np.log1p(X[c].clip(lower=0))
    return X.values


def check_xy(X, y):
    """Assert that a feature matrix and its labels line up.

    Args:
        X: 2-D array of features.
        y: 1-D array of labels.
    Raises:
        ValueError: if the number of rows differs, X is not 2-D or X contains NaN.
    """
    if X.ndim != 2 or len(X) != len(y):
        raise ValueError("shape mismatch: X %s vs y %s" % (X.shape, np.shape(y)))
    if np.isnan(X).any():
        raise ValueError("NaN in the feature matrix")


def load_data(csv_path, allow_fillna=False):
    """Read and validate the features CSV.

    Args:
        csv_path: path of features_v6_all.csv.
        allow_fillna: see ``validate_frame``.
    Returns:
        (DataFrame with a fresh 0..n-1 index, list of feature column names).
    Raises:
        ValueError: see ``validate_frame``.
        FileNotFoundError: if the CSV does not exist.
    """
    df = pd.read_csv(csv_path)
    cols = validate_frame(df, allow_fillna=allow_fillna)
    print("Loaded %d rows | %d original-file groups | %d features" %
          (len(df), df['group_id'].nunique(), len(cols)))
    print("  label counts :", df['label'].value_counts().to_dict())
    print("  file types   :", df.drop_duplicates('group_id')['file_type'].value_counts().to_dict())
    return df.reset_index(drop=True), cols


def make_holdout(df, seed, n_splits=None):
    """Set aside whole original files as a final test set (used once, at the very end).

    Splitting by group_id keeps every variant of one file on the same side; otherwise a
    modified copy of a training file would sit in the test set and inflate the results.
    Stratifying by file_type keeps the file-type mix equal on both sides.

    Args:
        df: validated feature table.
        seed: random seed for the shuffle.
        n_splits: 1/n_splits of the groups become the holdout (default: config
            split.holdout_n_splits, i.e. 20%).
    Returns:
        (dev DataFrame, holdout DataFrame), both with fresh indexes.
    Raises:
        AssertionError: if a group appears on both sides or a side lacks a class.
    """
    n_splits = n_splits or SPLIT['holdout_n_splits']
    splitter = sgkf(n_splits, seed)
    dev_idx, hold_idx = next(splitter.split(df, df[SPLIT['stratify_by']],
                                            df[SPLIT['group_column']]))
    dev = df.iloc[dev_idx].reset_index(drop=True)
    hold = df.iloc[hold_idx].reset_index(drop=True)
    assert_no_group_overlap(dev, hold, "holdout split")
    for side, part in (('dev', dev), ('holdout', hold)):
        assert part['label'].nunique() == 2, "%s has only one class" % side
    return dev, hold


def load_independent(csv_path, cols, known_groups, allow_fillna=False):
    """Read a features CSV of brand-new files used as an independent test.

    Args:
        csv_path: path of the new features CSV.
        cols: feature names the model expects (MODEL_FEATURE_NAMES order).
        known_groups: group_ids of the original data, to detect overlap.
        allow_fillna: replace NaN features with 0 instead of failing.
    Returns:
        (DataFrame, number of group_ids that also exist in the original data). A non-zero
        overlap means the data is not fully independent; the caller should report it.
    Raises:
        ValueError: missing columns, NaN (unless allowed) or inf in the features.
    """
    ev = pd.read_csv(csv_path)
    needed = ['label', 'group_id', 'scenario_family'] + list(cols)
    missing = [c for c in needed if c not in ev.columns]
    if missing:
        raise ValueError("independent CSV is missing columns %s" % missing)
    values = ev[cols].astype(float)
    if values.isnull().any().any():
        if not allow_fillna:
            raise ValueError("NaN in the independent CSV features (use --allow-fillna)")
        ev[cols] = values.fillna(0)
    if not np.isfinite(ev[cols].astype(float).values).all():
        raise ValueError("inf values found in the independent CSV features")
    return ev, len(set(ev['group_id']) & set(known_groups))
