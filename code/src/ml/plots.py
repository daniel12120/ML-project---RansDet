"""Matplotlib figures written to the reports folder (headless backend)."""

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

BAR_BLUE = '#3b82f6'
BAR_GREEN = '#10b981'
HIST_NORMAL = '#3b82f6'
HIST_ENCRYPTED = '#ef4444'
DPI = 130


def _save(fig, path, dpi=DPI):
    """Tighten the layout, write the figure and free its memory."""
    fig.tight_layout()
    fig.savefig(path, dpi=dpi)
    plt.close(fig)


def plot_bars(table, metrics_list, title, path):
    """Horizontal bar chart, one panel per metric, one bar per row of ``table``.

    Args:
        table: DataFrame indexed by model/variant name with the metric columns.
        metrics_list: column names to plot (values assumed in [0, 1]).
        title: figure title.
        path: output PNG path.
    """
    fig, axes = plt.subplots(1, len(metrics_list), figsize=(4.2 * len(metrics_list), 4.5))
    axes = np.atleast_1d(axes)
    for ax, name in zip(axes, metrics_list):
        v = table[name].astype(float)
        ax.barh(range(len(v)), v.values, color=BAR_BLUE)
        ax.set_yticks(range(len(v)))
        ax.set_yticklabels(v.index, fontsize=8)
        ax.invert_yaxis()
        ax.set_title(name.upper())
        ax.set_xlim(0, 1.05)
        for i, x in enumerate(v.values):
            ax.text(min(x + 0.01, 0.98), i, "%.3f" % x, va='center', fontsize=7)
    fig.suptitle(title)
    _save(fig, path)


def plot_importance(importance, path, top=15):
    """Bar chart of the largest permutation importances.

    Args:
        importance: Series sorted in descending order.
        path: output PNG path.
        top: number of features shown.
    """
    fig, ax = plt.subplots(figsize=(7, 6))
    importance.head(top)[::-1].plot.barh(ax=ax, color=BAR_GREEN)
    ax.set_title('Permutation importance (holdout)')
    _save(fig, path)


def plot_confusion(m, path):
    """Confusion matrix image from the counts in a ``metrics`` dict.

    Args:
        m: dict with tn, fp, fn, tp.
        path: output PNG path.
    """
    cm = np.array([[m['tn'], m['fp']], [m['fn'], m['tp']]])
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.imshow(cm, cmap='Blues')
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, v, ha='center', va='center')
    ax.set_xticks([0, 1])
    ax.set_xticklabels(['Normal', 'Encrypted'])
    ax.set_yticks([0, 1])
    ax.set_yticklabels(['Normal', 'Encrypted'])
    ax.set_xlabel('Predicted')
    ax.set_ylabel('Actual')
    ax.set_title('Holdout confusion matrix')
    _save(fig, path)


def _histogram_panels(full, hidden):
    """Collect (title, scores, colour) per scenario: normals first, then hidden-family rows."""
    nor = full[full['label'] == 0]
    panels = [('normal: ' + s, nor[nor['scenario'] == s]['p'].values, HIST_NORMAL)
              for s in sorted(nor['scenario'].unique())]
    for fam, h in hidden.groupby('hidden'):
        enc = h[(h['label'] == 1) & (h['scenario_family'] == fam)]
        for s in sorted(enc['scenario'].unique()):
            panels.append(('%s  [family "%s" hidden]' % (s, fam),
                           enc[enc['scenario'] == s]['p'].values, HIST_ENCRYPTED))
    return panels


def plot_hist(full, hidden, picks, path):
    """Score histograms per scenario with the chosen thresholds drawn as dashed lines.

    Args:
        full: out-of-fold scores (all encryption families seen) with a p column.
        hidden: scores from models that did not see the encryption family (hidden column).
        picks: dict target name -> threshold or None.
        path: output PNG path.
    """
    panels = _histogram_panels(full, hidden)
    n_cols = 3
    n_rows = int(np.ceil(len(panels) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5.2 * n_cols, 2.3 * n_rows),
                             sharex=True)
    axes = np.atleast_1d(axes).ravel()
    bins = np.linspace(0, 1, 51)
    for ax, (title, values, colour) in zip(axes, panels):
        ax.hist(values, bins=bins, color=colour, alpha=.85)
        ax.set_yscale('log')
        ax.set_title(title + '  (n=%d)' % len(values), fontsize=8)
        ax.axvline(0.5, color='grey', ls=':', lw=1)
        for thr in picks.values():
            if thr is not None:
                ax.axvline(thr, color='k', ls='--', lw=1)
    for ax in axes[len(panels):]:
        ax.axis('off')
    fig.suptitle('Score distributions on dev (blue = normal, full OOF | red = encrypted, '
                 'family hidden)\ndotted = 0.5 | dashed = thresholds picked for each FPR '
                 'target', fontsize=10)
    fig.supxlabel('predict_proba')
    _save(fig, path, dpi=120)
