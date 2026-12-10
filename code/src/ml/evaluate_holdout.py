"""
evaluate_holdout.py - reproduces the main result of the report (Table 1, Figure 1, Figure 2).

What it does:
  1. Loads features/output/features_v6_all.csv and makes the dev/holdout split with
     train_model.make_holdout (whole original files, StratifiedGroupKFold, seed 42):
     dev = 95 files / 2672 rows, holdout = 23 files / 659 rows.
  2. Trains the final recipe (Random Forest, 300 trees, class_weight=balanced_subsample,
     seed 42) on dev only and scores the holdout.
  3. Baseline: Shannon entropy of the new file. Its cut-off is the lowest value with
     at most 1% false alarms on the dev normal rows (holdout is never used to choose it).
  4. Compares both at their thresholds on the same holdout rows.

Run (from the project folder, venv active):
    python -m src.ml.evaluate_holdout
Output (results/holdout/): table1_holdout.csv, holdout_scores.csv,
    fig1_holdout_confusion.png, fig2_holdout_roc_pr.png
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

from src.config import MODEL, SEED, path
from src.ml.data import load_data, make_holdout, prepare_frame
from src.ml.splits import assert_no_group_overlap


def parse_args():
    """Command-line settings. Returns argparse.Namespace."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--csv', default=str(path('features_csv')))
    ap.add_argument('--seed', type=int, default=SEED, help='split and model seed')
    ap.add_argument('--threshold', type=float, default=0.14, help='model threshold (from the threshold study)')
    ap.add_argument('--fpr-target', type=float, default=0.01, help='max dev false alarm rate for the baseline cut-off')
    ap.add_argument('--trees', type=int, default=int(MODEL['n_estimators']))
    ap.add_argument('--out', default=str(path('reports_dir') / 'holdout'))
    return ap.parse_args()


def baseline_cutoff(score, y, target):
    """Lowest cut-off whose false alarm rate on the normal rows (y == 0) is <= target.
    Inputs: score array, label array, target rate. Output: float cut-off."""
    for c in np.unique(score):
        if ((score >= c) & (y == 0)).sum() / (y == 0).sum() <= target:
            return float(c)
    raise ValueError('no cut-off reaches the target')


def confusion(y, score, cut):
    """Counts and rates of 'score >= cut' against labels y (1 = encrypted). Output: dict."""
    pred = score >= cut
    tp = int((pred & (y == 1)).sum()); fp = int((pred & (y == 0)).sum())
    fn = int((~pred & (y == 1)).sum()); tn = int((~pred & (y == 0)).sum())
    return dict(cutoff=cut, TP=tp, FP=fp, FN=fn, TN=tn, recall=tp / (tp + fn), false_alarm_rate=fp / (fp + tn),
                precision=tp / (tp + fp) if tp + fp else float('nan'),
                roc_auc=roc_auc_score(y, score), average_precision=average_precision_score(y, score))


def plot_figures(y, scores, res, out):
    """Writes Figure 1 (confusion matrices) and Figure 2 (ROC and precision-recall) to out."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from sklearn.metrics import precision_recall_curve, roc_curve
    names = {'random_forest': ('Random Forest', '#2563eb'), 'entropy_baseline': ('Entropy baseline', '#ea580c')}
    fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.9), dpi=300)
    for ax, k in zip(axs, names):
        r = res[k]
        m = np.array([[r['TN'], r['FP']], [r['FN'], r['TP']]])
        ax.imshow([[1, 0], [0, 1]], cmap=ListedColormap(['#fde2d4', '#d0e0f8']), vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(m[i, j]), ha='center', va='center', fontsize=15, fontweight='bold')
        ax.set_xticks([0, 1]); ax.set_xticklabels(['Normal', 'Encrypted'])
        ax.set_yticks([0, 1]); ax.set_yticklabels(['Normal', 'Encrypted'])
        ax.set_xlabel('Predicted'); ax.set_ylabel('Truth')
        ax.set_title('%s, %s = %.4g' % (names[k][0], 'threshold' if k == 'random_forest' else 'cut-off', r['cutoff']), fontsize=7.5)
    fig.suptitle('Confusion matrices on the holdout set (%d saves: %d encrypted, %d normal)' % (len(y), (y == 1).sum(), (y == 0).sum()), fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.95)); fig.savefig(out / 'fig1_holdout_confusion.png'); plt.close(fig)
    fig, axs = plt.subplots(1, 2, figsize=(6.6, 3.0), dpi=300)
    for k, (lab, c) in names.items():
        f, t, _ = roc_curve(y, scores[k])
        axs[0].plot(f, t, color=c, lw=1.6, label='%s, AUC %.3f' % (lab, res[k]['roc_auc']))
        axs[0].plot(res[k]['false_alarm_rate'], res[k]['recall'], 'o', color=c, ms=5, mec='white')
        p, rc, _ = precision_recall_curve(y, scores[k])
        axs[1].plot(rc, p, color=c, lw=1.6, label='%s, AP %.3f' % (lab, res[k]['average_precision']))
        axs[1].plot(res[k]['recall'], res[k]['precision'], 'o', color=c, ms=5, mec='white')
    axs[0].plot([0, 1], [0, 1], ls=':', color='#9ca3af', lw=0.8)
    axs[0].set_xlabel('False alarm rate'); axs[0].set_ylabel('Recall'); axs[0].set_title('ROC curve', fontsize=7.5)
    axs[1].axhline(y.mean(), ls=':', color='#9ca3af', lw=0.8)
    axs[1].set_xlabel('Recall'); axs[1].set_ylabel('Precision'); axs[1].set_ylim(0, 1.05)
    axs[1].set_title('Precision-recall curve', fontsize=7.5)
    for ax in axs:
        ax.legend(loc='lower right' if ax is axs[0] else 'lower left', frameon=False, fontsize=7)
        ax.grid(color='#e5e7eb', lw=0.6)
    fig.suptitle('Random Forest vs entropy baseline on the holdout set (dots: chosen threshold or cut-off)', fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.94)); fig.savefig(out / 'fig2_holdout_roc_pr.png'); plt.close(fig)


def main():
    """Runs the evaluation and writes the outputs. Fails loudly on a bad split."""
    a = parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    df, cols = load_data(a.csv)
    dev, hold = make_holdout(df, a.seed)
    assert_no_group_overlap(dev, hold, 'evaluate_holdout')
    assert len(cols) == 44, 'expected 44 features, got %d' % len(cols)
    assert dev.label.nunique() == 2 and hold.label.nunique() == 2, 'both classes needed in each split'
    print('dev: %d files, %d rows %s | holdout: %d files, %d rows %s' % (
        dev.group_id.nunique(), len(dev), dev.label.value_counts().to_dict(),
        hold.group_id.nunique(), len(hold), hold.label.value_counts().to_dict()))
    yd, yh = dev.label.values, hold.label.values
    model = RandomForestClassifier(n_estimators=a.trees, class_weight='balanced_subsample',
                                   n_jobs=-1, random_state=a.seed)
    model.fit(prepare_frame(dev, cols), yd)
    scores = {'random_forest': model.predict_proba(prepare_frame(hold, cols))[:, 1],
              'entropy_baseline': hold['entropy_after'].values.astype(float)}
    cut = baseline_cutoff(dev['entropy_after'].values.astype(float), yd, a.fpr_target)
    res = {'random_forest': confusion(yh, scores['random_forest'], a.threshold),
           'entropy_baseline': confusion(yh, scores['entropy_baseline'], cut)}
    table = pd.DataFrame(res).T
    table.to_csv(out / 'table1_holdout.csv')
    s = hold[['group_id', 'file_type', 'scenario', 'scenario_family', 'edit_kind', 'label', 'entropy_after']].copy()
    s['rf_score'] = scores['random_forest']
    s.to_csv(out / 'holdout_scores.csv', index=False)
    plot_figures(yh, scores, res, out)
    pd.set_option('display.width', 200)
    print(table.round(4).to_string())
    rf, en = res['random_forest'], res['entropy_baseline']
    print('Extra attacks detected: %d | extra false alerts: %d | recall +%.1f percentage points' % (
        rf['TP'] - en['TP'], rf['FP'] - en['FP'], 100 * (rf['recall'] - en['recall'])))
    print('Saved to', out)


if __name__ == '__main__':
    main()
