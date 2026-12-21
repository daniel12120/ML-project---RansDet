"""Console output of the threshold study (kept apart from the computations)."""


def _indent(text):
    """Indent every line of ``text`` by two spaces."""
    return "  " + text.replace("\n", "\n  ")


def _fmt(x):
    """Format a float with three decimals."""
    return '%.3f' % x


def print_sanity(sanity):
    """Print the AUC / recall consistency check and how to read it.

    Args:
        sanity: DataFrame from thresholds.sanity_check.
    """
    print("\n  Check that AUC and Recall are computed on the same samples "
          "(hidden-family, dev):")
    print(_indent(sanity.round(3).to_string()))
    print("\n  Reading: high roc_auc + low recall_at_0_5 = the ranking is fine and the 0.5 "
          "threshold is the problem,")
    print("  provided enc_min/enc_p10 are above norm_p99 (i.e. there is a separating gap).")


def print_threshold_table(pooled, every):
    """Print the pooled threshold table and recall per hidden family.

    Args:
        pooled: rates table of the pooled hidden-family view.
        every: concatenated tables including 'hidden:<family>' views.
    """
    print("\n=== 2/3) Threshold table on dev - hidden-family pooled (Recall) and full-OOF "
          "normals (FPR) ===")
    cols = ['threshold', 'recall', 'recall_lo', 'recall_hi', 'fpr', 'fpr_lo', 'fpr_hi',
            'precision']
    print(_indent(pooled[cols].to_string(index=False, float_format=_fmt)))
    print("  (precision here depends on the normal:encrypted ratio in this data, not the "
          "real-world ratio -")
    print("   in reality normal files are far more common, so real precision will be lower.)")
    print("\n  Recall per hidden encryption family (point estimate):")
    fam = every[every['view'].str.startswith('hidden:')]
    print(_indent(fam.pivot(index='threshold', columns='view', values='recall')
                  .round(3).to_string()))


def print_picks(picks, pick_df, n_groups):
    """Print the picked thresholds and the sample-size warning.

    Args:
        picks: dict target name -> threshold or None.
        pick_df: DataFrame from the picking step.
        n_groups: number of original files in dev.
    """
    print("\n=== 4) Picking the threshold from dev (lowest threshold with FPR <= target) ===")
    by_target = pick_df.set_index('target') if len(pick_df) else pick_df
    for name, t in picks.items():
        if t is None:
            print("  %-10s -> no threshold on the grid reaches the target" % name)
            continue
        r = by_target.loc[name]
        print("  %-10s -> thr=%.2f | Recall(hidden)=%.3f [%.3f-%.3f] | Recall(all seen)=%.3f "
              "| FPR=%.4f [%.4f-%.4f]" % (name, t, r['recall_hidden'], r['recall_hidden_lo'],
                                          r['recall_hidden_hi'], r['recall_all_seen'],
                                          r['fpr'], r['fpr_lo'], r['fpr_hi']))
    print("\n  Sample-size warning: dev has %d original files. Even if FPR = 0 on dev, the "
          "upper bound of the" % n_groups)
    print("  95%% CI for FPR will not go below about 3/%d = %.1f%% (rule of three, if files "
          "are independent)." % (n_groups, 300.0 / n_groups))
    print("  So we cannot claim a lower FPR before testing on more files and more types.")


def _picked_for(picks):
    """Map threshold -> list of target names that picked it."""
    inverse = {}
    for name, t in picks.items():
        if t is not None:
            inverse.setdefault(t, []).append(name)
    return inverse


def print_external(ext, picks, n_groups):
    """Print holdout / independent results per view and per hidden family.

    Args:
        ext: rates table with a view column.
        picks: dict target name -> threshold or None.
        n_groups: number of original files in the evaluated data.
    """
    print("  (%d original files in this data - the CI is wide when the count is small)"
          % n_groups)
    inverse = _picked_for(picks)
    cols = ['threshold', 'picked_for', 'recall', 'recall_lo', 'recall_hi', 'fpr', 'fpr_lo',
            'fpr_hi', 'tp', 'fn', 'fp', 'tn']
    for view, g in ext.groupby('view', sort=False):
        if view.startswith('hidden:'):
            continue
        print("\n  [%s]" % view)
        g = g.copy()
        g['picked_for'] = g['threshold'].map(
            lambda t: ','.join(inverse.get(t, [])) + (' (0.5)' if t == 0.5 else ''))
        print(_indent(g[cols].to_string(index=False, float_format=_fmt)))
    fam = ext[ext['view'].str.startswith('hidden:')]
    if not fam.empty:
        print("\n  Recall per hidden family:")
        print(_indent(fam.pivot(index='threshold', columns='view', values='recall')
                      .round(3).to_string()))
