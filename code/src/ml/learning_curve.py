"""Overfitting check for the RANSDET v6 Random Forest: learning curve + validation curve.

Both curves use only the DEVELOPMENT part of the v6 feature table (same holdout split as
train_model, seed from config/config.json) and grouped cross-validation (StratifiedGroupKFold on
group_id = original file), so a file's rows are never split between training and validation.

  Learning curve   : train on 20%..100% of the training-fold FILES, score on the validation fold.
  Validation curve : full training fold, model complexity varied with max_depth (2 .. None).

Scores (lower is better):
  * log loss        - continuous; shows over-confidence on unseen files
  * balanced error  - (FPR per save + miss rate) / 2 at the production threshold T = 0.14
                      (FPR scope 'saves' = normals without minor_corruption, as in threshold_study)
"Train" scores are measured on the rows the forest was trained on (in-sample).

Usage (from the project root):
    python -m src.ml.learning_curve [--csv results/features/features_v6_all.csv] [--repeats 2]
Output: results/reports/overfitting/ (learning_curve.png, validation_curve.png, *.csv, summary.txt)
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedGroupKFold

from src.config import MODEL, SEED, SPLIT, path
from src.features.content_features import LOG_FEATURES, MODEL_FEATURE_NAMES
from src.ml.eval_common import FINAL_TEST_THR, check_scores_frame, require_columns, require_file

FRACS = (0.2, 0.35, 0.5, 0.65, 0.8, 1.0)
DEPTHS = (2, 4, 6, 10, 16, None)
BLUE, ORANGE = '#257de0', '#f47230'
REQUIRED = ('label', 'group_id', 'file_type', 'scenario')
# Seeds of the CV repeats and of the per-fold forests. They are offsets, not the project seed,
# so the curves stay comparable with the ones already reported.
CV_SEED_BASE = 100
FOLD_SEED_STRIDE = 1000
MIN_TRAIN_FILES = 2
SUMMARY_COLUMNS = ['train_log_loss_mean', 'val_log_loss_mean', 'train_bal_error_mean',
                   'val_bal_error_mean', 'val_fpr_mean', 'val_miss_mean']


def prepare(df, cols):
    """Build the model matrix (log1p on the chi-square style features, like train_model).

    Args:
        df: feature table.
        cols: feature column names, in model order.
    Returns:
        float numpy array of shape (rows, len(cols)).
    """
    if df[cols].isnull().any().any():
        # Same behaviour as train_model.load_data: missing features become 0, but say so.
        print('[WARN] NaN in the features - replaced with 0')
    X = df[cols].astype(float).fillna(0).copy()
    for col in cols:
        if col in LOG_FEATURES:
            X[col] = np.log1p(X[col].clip(lower=0))
    return X.values


def dev_split(df, seed=SEED):
    """Drop the holdout files: same rule as train_model.make_holdout.

    The holdout is 20% of the original files, stratified on file type, so the curves never see
    the files reserved for the final holdout test.

    Args:
        df: full feature table with group_id and file_type.
        seed: split seed.
    Returns:
        Development rows only (index reset).
    """
    groups = df.drop_duplicates('group_id')[['group_id', 'file_type']].reset_index(drop=True)
    splitter = StratifiedGroupKFold(SPLIT['holdout_n_splits'], shuffle=True, random_state=seed)
    _, hold = next(splitter.split(groups, groups['file_type'], groups['group_id']))
    hold_ids = set(groups.iloc[hold]['group_id'])
    dev = df[~df['group_id'].isin(hold_ids)].reset_index(drop=True)
    assert not set(dev['group_id']) & hold_ids, 'holdout files leaked into the dev set'
    return dev


def scores(y, p, fpr_mask, thr=FINAL_TEST_THR):
    """Log loss, FPR, miss rate and balanced error at the threshold.

    Args:
        y: 0/1 labels.
        p: predicted probabilities.
        fpr_mask: boolean mask of the negatives that count for the FPR.
        thr: decision threshold.
    Returns:
        dict with log_loss, bal_error, fpr, miss (NaN when a class is absent).
    """
    y = np.asarray(y)
    pred = p >= thr
    pos = y == 1
    neg = (y == 0) & fpr_mask
    fpr = pred[neg].mean() if neg.any() else np.nan
    miss = (~pred[pos]).mean() if pos.any() else np.nan
    return dict(log_loss=log_loss(y, np.clip(p, 1e-6, 1 - 1e-6), labels=[0, 1]),
                bal_error=np.nanmean([fpr, miss]), fpr=fpr, miss=miss)


def make_forest(seed, depth=None):
    """Random forest with the production settings from config (only the depth varies).

    Args:
        seed: random_state of the forest.
        depth: max_depth or None.
    Returns:
        Unfitted RandomForestClassifier.
    """
    # balanced_subsample (not config's "balanced") is what the reported curves used.
    return RandomForestClassifier(
        n_estimators=MODEL['n_estimators'], min_samples_leaf=MODEL['min_samples_leaf'],
        max_depth=depth, class_weight='balanced_subsample', n_jobs=MODEL['n_jobs'],
        random_state=seed)


def fit_and_score(X, y, mask, train_idx, val_idx, seed, depth):
    """Fit one forest and score it on its training rows and on the validation rows.

    Args:
        X, y, mask: model matrix, labels, FPR mask.
        train_idx, val_idx: row positions of the fold.
        seed: forest seed.
        depth: max_depth.
    Returns:
        (train scores dict, validation scores dict).
    """
    forest = make_forest(seed, depth).fit(X[train_idx], y[train_idx])
    train = scores(y[train_idx], forest.predict_proba(X[train_idx])[:, 1], mask[train_idx])
    val = scores(y[val_idx], forest.predict_proba(X[val_idx])[:, 1], mask[val_idx])
    return train, val


def run(df, X, y, mask, repeats, mode):
    """Run the grouped CV for the learning curve or the validation curve.

    Args:
        df: dev table (group_id, label).
        X, y, mask: model matrix, labels, FPR mask.
        repeats: number of CV repeats.
        mode: "learning" (vary training size) or "validation" (vary max_depth).
    Returns:
        DataFrame with one row per repeat x fold x setting.
    """
    rows = []
    groups = df['group_id'].values
    n_splits = SPLIT['cv_n_splits']
    settings = ([('frac', f, None) for f in FRACS] if mode == 'learning'
                else [('depth', 1.0, d) for d in DEPTHS])
    for rep in range(repeats):
        cv = StratifiedGroupKFold(n_splits, shuffle=True, random_state=CV_SEED_BASE + rep)
        for fold, (tr, va) in enumerate(cv.split(X, df['label'].values, groups)):
            fold_seed = FOLD_SEED_STRIDE * rep + fold
            rng = np.random.default_rng(fold_seed)
            tr_groups = np.unique(groups[tr])
            rng.shuffle(tr_groups)
            for _kind, frac, depth in settings:
                n_keep = max(MIN_TRAIN_FILES, int(round(frac * len(tr_groups))))
                keep = set(tr_groups[:n_keep])
                sub = tr[np.isin(groups[tr], list(keep))]
                if len(np.unique(y[sub])) < 2:
                    continue          # a one-class training set cannot be scored
                assert not set(groups[sub]) & set(groups[va]), 'train/validation overlap'
                st, sv = fit_and_score(X, y, mask, sub, va, fold_seed, depth)
                rows.append(dict(repeat=rep, fold=fold, frac=frac,
                                 depth='None' if depth is None else depth,
                                 n_files=len(keep), n_rows=len(sub),
                                 **{'train_' + k: v for k, v in st.items()},
                                 **{'val_' + k: v for k, v in sv.items()}))
            print('  %s curve: repeat %d fold %d done' % (mode, rep + 1, fold + 1), flush=True)
    return pd.DataFrame(rows)


def draw_panel(ax, summary, x, metric, ylabel):
    """Draw train and validation mean +/- 1 SD for one metric on an axis."""
    for split, color, name in (('train', BLUE, 'Train (seen files)'),
                               ('val', ORANGE, 'Validation (unseen files)')):
        mean = summary[split + '_' + metric + '_mean']
        std = summary[split + '_' + metric + '_std']
        ax.fill_between(x, np.maximum(mean - std, 0), mean + std, color=color, alpha=0.15,
                        linewidth=0)
        ax.plot(x, mean, color=color, linewidth=2, marker='o', markersize=5, label=name)
        ax.annotate(name.split(' ')[0], (x[-1], mean.iloc[-1]),
                    xytext=(6, 7 if split == 'val' else -7), textcoords='offset points',
                    va='center', fontsize=9, color='#333333')
    ax.set_ylabel(ylabel)
    ax.grid(axis='y', color='#e6e6e6', linewidth=0.8)
    ax.set_ylim(bottom=0)


def plot(summary, xlabels, title, xlabel, out_path, note):
    """Save a two-panel (log loss / balanced error) curve figure.

    Args:
        summary: output of summarize().
        xlabels: tick labels, one per row of the summary.
        title, xlabel, note: texts of the figure.
        out_path: PNG file to write.
    """
    import matplotlib
    matplotlib.use('Agg')   # no display on the evaluation machine
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.edgecolor': '#9c9c9c', 'axes.labelcolor': '#333333',
                         'xtick.color': '#555555', 'ytick.color': '#555555'})
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), dpi=150)
    x = np.arange(len(summary))
    draw_panel(axes[0], summary, x, 'log_loss', 'Log loss (lower is better)')
    draw_panel(axes[1], summary, x, 'bal_error',
               'Balanced error at T = %.2f' % FINAL_TEST_THR)
    for ax in axes:
        ax.set_xticks(x, xlabels)
        ax.set_xlabel(xlabel)
    axes[0].legend(frameon=False, loc='upper right')
    fig.suptitle(title, fontsize=12, x=0.01, ha='left')
    fig.text(0.01, 0.005, note, fontsize=8, color='#666666')
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    fig.savefig(out_path)
    plt.close(fig)


def summarize(df, key):
    """Mean and SD of every train_/val_ column per setting.

    Args:
        df: output of run().
        key: column that identifies the setting ("frac" or "depth").
    Returns:
        DataFrame with one row per setting.
    """
    grouped = df.groupby(key, sort=False)
    out = grouped[[c for c in df.columns if c.startswith(('train_', 'val_'))]].agg(['mean', 'std'])
    out.columns = ['%s_%s' % c for c in out.columns]
    out['n_files'] = grouped['n_files'].mean().round(0)
    out['n_rows'] = grouped['n_rows'].mean().round(0)
    return out.reset_index()


def load_dev_data(csv_path, seed):
    """Read the feature CSV, validate it and return the dev split.

    Args:
        csv_path: features CSV.
        seed: holdout seed.
    Returns:
        (dev DataFrame, feature column names).
    Raises:
        FileNotFoundError / ValueError: missing file, missing columns, bad labels.
    """
    df = pd.read_csv(require_file(csv_path))
    require_columns(df.columns, REQUIRED, str(csv_path))
    check_scores_frame(df, str(csv_path))
    cols = [c for c in MODEL_FEATURE_NAMES if c in df.columns]
    assert cols, 'none of the model features is in %s' % csv_path
    return dev_split(df, seed), cols


def write_summary(out, lc_summary, vc_summary, repeats, t0):
    """Write summary.txt and print it."""
    lines = ['RANSDET v6 overfitting check (dev data only, grouped CV, T = %.2f)'
             % FINAL_TEST_THR, '',
             'Learning curve (mean over folds):',
             lc_summary[['frac', 'n_files'] + SUMMARY_COLUMNS].round(4).to_string(index=False), '',
             'Validation curve (mean over folds):',
             vc_summary[['depth'] + SUMMARY_COLUMNS].round(4).to_string(index=False), '',
             'Done in %.0f s (%d repeats)' % (time.time() - t0, repeats)]
    (out / 'summary.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('\n'.join(lines))


def main():
    """Compute both curves, save CSVs, figures and the text summary."""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--csv', default=str(path('features_csv')))
    parser.add_argument('--out-dir', default=str(path('reports_dir') / 'overfitting'))
    parser.add_argument('--repeats', type=int, default=2)
    parser.add_argument('--seed', type=int, default=SEED)
    args = parser.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    df, cols = load_dev_data(args.csv, args.seed)
    X, y = prepare(df, cols), df['label'].values.astype(int)
    assert X.shape == (len(df), len(cols)), 'feature matrix shape mismatch'
    mask = (df['scenario'] != 'normal_minor_corruption').values
    print('Dev data: %d rows, %d original files, %d features'
          % (len(df), df['group_id'].nunique(), len(cols)))

    lc = run(df, X, y, mask, args.repeats, 'learning')
    lc.to_csv(out / 'learning_curve_folds.csv', index=False)
    lc_summary = summarize(lc, 'frac')
    lc_summary.to_csv(out / 'learning_curve.csv', index=False)
    plot(lc_summary,
         ['%d\n(%d%%)' % (n, 100 * f) for n, f in zip(lc_summary['n_files'], lc_summary['frac'])],
         'RANSDET v6 - learning curve (Random Forest, grouped CV on dev files)',
         'Training original files (share of the training fold)', out / 'learning_curve.png',
         'Mean of %d x 5-fold StratifiedGroupKFold; band = +/- 1 SD. Split by original file.'
         % args.repeats)

    vc = run(df, X, y, mask, args.repeats, 'validation')
    vc.to_csv(out / 'validation_curve_folds.csv', index=False)
    vc_summary = summarize(vc, 'depth')
    vc_summary.to_csv(out / 'validation_curve.csv', index=False)
    plot(vc_summary, [str(d) for d in vc_summary['depth']],
         'RANSDET v6 - validation curve (model complexity = max_depth; production uses None)',
         'max_depth of each tree', out / 'validation_curve.png',
         'Full training fold; mean of %d x 5-fold grouped CV; band = +/- 1 SD.' % args.repeats)
    write_summary(out, lc_summary, vc_summary, args.repeats, t0)


if __name__ == '__main__':
    main()
