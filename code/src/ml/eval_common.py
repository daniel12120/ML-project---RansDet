"""Helpers shared by the evaluation scripts (napierone_eval, real_edits_eval, final_test_ci ...).

Keeping them in one place avoids the copy-pasted hashing, sequence-number, CSV-validation and
confidence-interval code that used to live in every script, and gives all scripts the same
loud failure messages.
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import beta

from src.ml.train_model import prepare_frame

# Threshold fixed BEFORE the final test (see THRESHOLD_DECISION.md). It is a pre-registered
# experimental constant, not a tunable setting: changing it would invalidate the final test.
FINAL_TEST_THR = 0.14

BUNDLE_KEYS = ('model', 'features')


def require_file(path, hint=''):
    """Fail loudly when an input file is missing.

    Args:
        path: file that must exist.
        hint: optional advice shown in the error (which script creates the file).
    Returns:
        The path as a Path object.
    Raises:
        FileNotFoundError: if the file does not exist.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError('Input file not found: %s %s' % (path, hint))
    return path


def require_columns(columns, required, what):
    """Fail loudly when a table lacks columns the script depends on.

    Args:
        columns: iterable of the column names that are present.
        required: iterable of column names that must be present.
        what: short description of the table for the error message.
    Raises:
        ValueError: listing every missing column.
    """
    missing = sorted(set(required) - set(columns))
    if missing:
        raise ValueError('%s is missing required columns: %s' % (what, missing))


def check_scores_frame(df, what, label_column='label'):
    """Sanity-check a table of model inputs/outputs before it is used for statistics.

    Args:
        df: DataFrame with at least the label column.
        what: description for error messages.
        label_column: name of the 0/1 label column.
    Raises:
        ValueError: if the table is empty or labels are not in {0, 1}.
    """
    if df.empty:
        raise ValueError('%s is empty - nothing to evaluate' % what)
    if label_column in df and not set(df[label_column].unique()) <= {0, 1}:
        raise ValueError('%s: labels must be in {0, 1}, found %s'
                         % (what, sorted(df[label_column].unique())))


def load_bundle(path):
    """Load a saved model bundle and verify it has what the evaluation needs.

    Args:
        path: .joblib file written by train_model.py.
    Returns:
        dict with at least the keys "model" and "features".
    Raises:
        FileNotFoundError: if the file is missing.
        KeyError: if the bundle lacks "model" or "features".
    """
    bundle = joblib.load(require_file(path, '- train the model first (src.ml.train_model)'))
    for key in BUNDLE_KEYS:
        if key not in bundle:
            raise KeyError('model bundle %s has no key "%s"' % (path, key))
    return bundle


def predict_scores(bundle, df):
    """Score a feature table with the bundle's model.

    Args:
        df: DataFrame containing every column listed in bundle["features"].
    Returns:
        numpy array of ransomware probabilities, one per row.
    Raises:
        ValueError: if a feature column is missing or contains NaN (a NaN would silently
            produce a wrong score in the forest).
    """
    cols = bundle['features']
    require_columns(df.columns, cols, 'feature table')
    if df[cols].isnull().any().any():
        raise ValueError('feature table contains NaN values')
    scores = bundle['model'].predict_proba(prepare_frame(df, cols))[:, 1]
    assert scores.shape == (len(df),), 'score vector does not match the number of rows'
    return scores


def rate_table(df, key, thresholds, prefix, column='p'):
    """Share of rows with score >= threshold, per group and per threshold.

    Args:
        df: table with the score column and the grouping key.
        key: column (or list of columns) to group by.
        thresholds: iterable of thresholds.
        prefix: column name prefix, e.g. "recall@" gives "recall@0.14".
        column: score column.
    Returns:
        DataFrame indexed by the group with the group size "n" and one rate column per threshold.
    """
    table = pd.DataFrame({'n': df.groupby(key).size()})
    for thr in thresholds:
        table['%s%g' % (prefix, thr)] = df.groupby(key)[column].apply(
            lambda s, t=thr: (s >= t).mean())
    return table


class Reporter:
    """Collects report lines while printing them, so the same text is shown and saved."""

    def __init__(self):
        """Start with an empty report."""
        self.lines = []

    def say(self, text=''):
        """Print one line and remember it for the report file."""
        self.lines.append(text)
        print(text)

    def save(self, path):
        """Write every remembered line to a UTF-8 text file (parent folders are created)."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('\n'.join(self.lines) + '\n', encoding='utf-8')


def clopper_pearson(k, n, alpha=0.05):
    """Exact (Clopper-Pearson) two-sided confidence interval for a proportion.

    Args:
        k: number of successes.
        n: number of trials (n > 0).
        alpha: 1 - confidence level.
    Returns:
        (low, high) as fractions in [0, 1].
    """
    assert n > 0 and 0 <= k <= n, 'need 0 <= k <= n and n > 0'
    low = 0.0 if k == 0 else beta.ppf(alpha / 2, k, n - k + 1)
    high = 1.0 if k == n else beta.ppf(1 - alpha / 2, k + 1, n - k)
    return low, high


def cluster_bootstrap(df, column, cluster, rng, n_boot):
    """95% bootstrap interval of a rate, resampling whole clusters.

    One original file yields several rows (saves, families); rows of the same file are not
    independent, so the file - not the row - is the resampling unit.

    Args:
        df: table with a numeric 0/1 column and a cluster column.
        column: 0/1 outcome column.
        cluster: column identifying the original file.
        rng: numpy Generator (seeded by the caller for reproducibility).
        n_boot: number of bootstrap resamples.
    Returns:
        (2.5th percentile, 97.5th percentile) of the resampled rate.
    """
    grouped = df.groupby(cluster)[column].agg(['sum', 'count'])
    sums = grouped['sum'].to_numpy(float)
    counts = grouped['count'].to_numpy(float)
    picks = rng.integers(0, len(grouped), size=(n_boot, len(grouped)))
    rates = sums[picks].sum(1) / counts[picks].sum(1)
    return np.percentile(rates, 2.5), np.percentile(rates, 97.5)


def percent(value):
    """Format a fraction as a percentage string with two decimals."""
    return '%.2f%%' % (100 * value)
