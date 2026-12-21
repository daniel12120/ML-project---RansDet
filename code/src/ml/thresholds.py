"""Threshold statistics: rates per threshold, cluster-bootstrap CIs and the picking rule."""

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

# Thresholds shown in the report tables and searched when picking (0.01 steps).
TABLE_T = np.array([0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50,
                    0.60, 0.70, 0.80, 0.90])
GRID_T = np.round(np.arange(0.01, 1.0, 0.01), 2)
# FPR targets a threshold is picked for.
DEFAULT_TARGETS = (0.05, 0.02, 0.01, 0.005, 0.0)
DEFAULT_BOOTSTRAP = 1000
QUICK_BOOTSTRAP = 300
CI_LOW, CI_HIGH = 2.5, 97.5
REF_TARGET = 'fpr<=1%'
FLOAT_TOLERANCE = 1e-12


def group_matrix(d, thresholds):
    """Count, for each original file, the rows scored at or above each threshold.

    Rows of one file are not independent, so all later resampling works on these per-file
    counts instead of single rows.

    Args:
        d: DataFrame with group_id and p.
        thresholds: 1-D array of thresholds.
    Returns:
        (DataFrame files x thresholds of hit counts, Series of rows per file).
    """
    codes, uniq = pd.factorize(d['group_id'])
    n_groups = len(uniq)
    hits = np.zeros((n_groups, len(thresholds)))
    p = d['p'].values
    for j, t in enumerate(thresholds):
        hits[:, j] = np.bincount(codes, weights=(p >= t).astype(float), minlength=n_groups)
    rows = np.bincount(codes, minlength=n_groups).astype(float)
    return pd.DataFrame(hits, index=uniq), pd.Series(rows, index=uniq)


def _bootstrap_rates(enc_hits, enc_rows, nor_hits, nor_rows, boot, seed):
    """Resample files with replacement and return (recall, fpr) samples per threshold."""
    n_groups = enc_hits.shape[0]
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n_groups, size=(boot, n_groups))
    weights = np.stack([np.bincount(r, minlength=n_groups) for r in draws]).astype(float)
    with np.errstate(divide='ignore', invalid='ignore'):
        recall = (weights @ enc_hits) / (weights @ enc_rows)[:, None]
        fpr = (weights @ nor_hits) / (weights @ nor_rows)[:, None]
    return recall, fpr


def rates_table(enc, nor, thr, boot=DEFAULT_BOOTSTRAP, seed=0):
    """Recall (on ``enc``) and FPR (on ``nor``) per threshold with 95% bootstrap CIs.

    The CI is a cluster bootstrap at the original-file level because variants of one file
    are correlated; a row-level bootstrap would give intervals that are too narrow.

    Args:
        enc: encrypted-row scores (group_id, p).
        nor: normal-row scores (group_id, p).
        thr: iterable of thresholds.
        boot: number of bootstrap resamples.
        seed: bootstrap seed.
    Returns:
        DataFrame with threshold, recall(+_lo/_hi), fpr(+_lo/_hi), precision, tp, fn, fp, tn.
    """
    thr = np.asarray(thr, dtype=float)
    enc_hits, enc_rows = group_matrix(enc, thr)
    nor_hits, nor_rows = group_matrix(nor, thr)
    ids = sorted(set(enc_hits.index) | set(nor_hits.index))
    eh, nh = (m.reindex(ids, fill_value=0).values for m in (enc_hits, nor_hits))
    en, nn = (m.reindex(ids, fill_value=0).values for m in (enc_rows, nor_rows))

    tp, fp = eh.sum(0), nh.sum(0)
    n_enc, n_nor = en.sum(), nn.sum()
    recall = tp / n_enc if n_enc else np.full(len(thr), np.nan)
    fpr = fp / n_nor if n_nor else np.full(len(thr), np.nan)
    precision = np.where(tp + fp > 0, tp / np.maximum(tp + fp, 1), np.nan)
    rb, fb = _bootstrap_rates(eh, en, nh, nn, boot, seed)

    def pct(a, q):
        return np.nanpercentile(a, q, axis=0)

    return pd.DataFrame(dict(
        threshold=thr,
        recall=recall, recall_lo=pct(rb, CI_LOW), recall_hi=pct(rb, CI_HIGH),
        fpr=fpr, fpr_lo=pct(fb, CI_LOW), fpr_hi=pct(fb, CI_HIGH),
        precision=precision, tp=tp.astype(int), fn=(n_enc - tp).astype(int),
        fp=fp.astype(int), tn=(n_nor - fp).astype(int)))


def pick_threshold(tab, target):
    """Choose the lowest threshold whose FPR is at or below ``target``.

    Recall only falls as the threshold rises, so the lowest threshold that still meets the
    FPR budget has the highest recall. The choice is made on dev data only.

    Args:
        tab: rates_table output over a fine grid.
        target: maximum allowed FPR (fraction).
    Returns:
        the threshold, or None if no threshold on the grid meets the target.
    """
    ok = tab[tab['fpr'] <= target + FLOAT_TOLERANCE]
    return None if ok.empty else float(ok['threshold'].min())


def _family_row(fam, h, normals_scores, thr_ref):
    """One sanity-check row for a hidden encryption family."""
    e = h[(h['label'] == 1) & (h['scenario_family'] == fam)]['p'].values
    y = np.r_[np.ones(len(e)), np.zeros(len(normals_scores))]
    both = len(e) and len(normals_scores)
    auc = roc_auc_score(y, np.r_[e, normals_scores]) if both else float('nan')
    return dict(
        hidden_family=fam, n_enc=len(e), n_norm=len(normals_scores), roc_auc=auc,
        recall_at_0_5=float((e >= 0.5).mean()),
        recall_at_ref=float((e >= thr_ref).mean()) if thr_ref is not None else float('nan'),
        enc_min=float(e.min()), enc_p10=float(np.quantile(e, .10)),
        enc_median=float(np.median(e)), enc_p90=float(np.quantile(e, .90)),
        norm_median=float(np.median(normals_scores)),
        norm_p99=float(np.quantile(normals_scores, .99)),
        norm_max=float(normals_scores.max()))


def sanity_check(hidden, full, thr_ref):
    """AUC, recall@0.5 and score gaps on identical samples, per hidden family.

    High AUC with low recall@0.5 means the ranking is fine and only the threshold is wrong.

    Args:
        hidden: hidden-family scores (hidden column).
        full: out-of-fold scores of the full model.
        thr_ref: reference threshold or None.
    Returns:
        (DataFrame indexed by hidden_family, 99th percentile of normal scores).
    """
    normals = full[full['label'] == 0]['p'].values
    rows = [_family_row(fam, h, h[h['label'] == 0]['p'].values, thr_ref)
            for fam, h in hidden.groupby('hidden')]
    return pd.DataFrame(rows).set_index('hidden_family'), float(np.quantile(normals, .99))
