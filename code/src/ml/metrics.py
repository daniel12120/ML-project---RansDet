"""Evaluation metrics and per-slice breakdowns for the encryption detector."""

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

DEFAULT_THRESHOLD = 0.5
# Encrypted fraction bins for partial in-place encryption (upper edges, then labels).
FRACTION_BINS = [0, 0.07, 0.15, 0.35, 0.6, 1.0]
FRACTION_LABELS = ['<=7%', '7-15%', '15-35%', '35-60%', '>60%']
SUMMARY_KEYS = ['recall', 'precision', 'fpr', 'fnr', 'f1', 'pr_auc', 'roc_auc']


def _ratio(numerator, denominator):
    """Return numerator/denominator, or NaN when the denominator is zero."""
    return numerator / denominator if denominator else float('nan')


def metrics(y, p, thr=DEFAULT_THRESHOLD):
    """Confusion counts and rates for scores ``p`` against labels ``y``.

    Args:
        y: array-like of 0/1 labels (1 = encrypted).
        p: array-like of scores in [0, 1], same length as ``y``.
        thr: a file is flagged when p >= thr.
    Returns:
        dict with n, tp, fp, tn, fn, recall, precision, fpr, fnr, f1, accuracy, pr_auc,
        roc_auc. Rates with an empty denominator are NaN; the AUCs are NaN when ``y`` has a
        single class.
    Raises:
        ValueError: if y and p differ in length.
    """
    y = np.asarray(y)
    p = np.asarray(p)
    if len(y) != len(p):
        raise ValueError("y and p differ in length: %d vs %d" % (len(y), len(p)))
    pred = (p >= thr).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    both_classes = len(set(y.tolist())) == 2
    return dict(
        n=len(y), tp=tp, fp=fp, tn=tn, fn=fn,
        recall=_ratio(tp, tp + fn),
        precision=_ratio(tp, tp + fp),
        fpr=_ratio(fp, fp + tn),
        fnr=_ratio(fn, fn + tp),
        f1=_ratio(2 * tp, 2 * tp + fp + fn),
        accuracy=_ratio(tp + tn, len(y)),
        pr_auc=float(average_precision_score(y, p)) if both_classes else float('nan'),
        roc_auc=float(roc_auc_score(y, p)) if both_classes else float('nan'),
    )


def agg(rows):
    """Mean and standard deviation of the main metrics over CV folds.

    Args:
        rows: list of dicts as returned by ``metrics``.
    Returns:
        DataFrame with index ['mean', 'std'] and one column per metric in SUMMARY_KEYS.
    """
    d = pd.DataFrame(rows)
    return pd.DataFrame({'mean': d[SUMMARY_KEYS].mean(), 'std': d[SUMMARY_KEYS].std()}).T


def _rate_table(group, column, name):
    """Mean of ``pred`` and row count per ``column`` (mean is recall or FPR by context)."""
    return group.groupby(column)['pred'].agg(['mean', 'count']).rename(columns={'mean': name})


def breakdowns(d, thr=DEFAULT_THRESHOLD):
    """Recall / FPR sliced by scenario, edit kind, file type and encrypted fraction.

    Args:
        d: DataFrame with label, p, scenario, scenario_family, edit_kind, file_type and
            encrypted_fraction_true.
        thr: decision threshold.
    Returns:
        dict of name -> DataFrame (columns: recall or fpr, count). The key
        'recall_by_true_fraction' exists only if partial_inplace rows are present.
    """
    d = d.copy()
    d['pred'] = (d['p'] >= thr).astype(int)
    enc = d[d['label'] == 1]
    nor = d[d['label'] == 0]
    minor_edits = nor[nor['scenario'] == 'normal_minor_edit']
    out = {
        'recall_by_scenario': _rate_table(enc, 'scenario', 'recall'),
        'fpr_by_scenario': _rate_table(nor, 'scenario', 'fpr'),
        'fpr_by_edit_kind': _rate_table(minor_edits, 'edit_kind', 'fpr'),
        'recall_by_file_type': _rate_table(enc, 'file_type', 'recall'),
        'fpr_by_file_type': _rate_table(nor, 'file_type', 'fpr'),
    }
    part = enc[enc['scenario_family'] == 'partial_inplace'].copy()
    if len(part):
        part['fraction_bin'] = pd.cut(part['encrypted_fraction_true'], FRACTION_BINS,
                                      labels=FRACTION_LABELS)
        out['recall_by_true_fraction'] = part.groupby('fraction_bin', observed=True)[
            'pred'].agg(['mean', 'count']).rename(columns={'mean': 'recall'})
    return out


def recall_at_fpr(d, targets=(0.01, 0.05)):
    """Recall at the threshold that keeps the false-positive rate at a target.

    The threshold is the (1 - target) quantile of the normal-file scores, so the target FPR
    is measured on the same data.

    Args:
        d: DataFrame with label and p.
        targets: FPR targets (fractions).
    Returns:
        dict 'recall@FPR<=N%' -> {threshold, recall}.
    """
    nor = d[d['label'] == 0]['p'].values
    enc = d[d['label'] == 1]['p'].values
    res = {}
    for target in targets:
        thr = float(np.quantile(nor, 1 - target)) if len(nor) else 1.0
        res['recall@FPR<=%.0f%%' % (target * 100)] = dict(
            threshold=thr, recall=float((enc > thr).mean()) if len(enc) else float('nan'))
    return res
