"""Grouped, stratified cross-validation splits shared by every experiment."""

from sklearn.model_selection import StratifiedGroupKFold

from src.config import SPLIT

# Folds of the inner tuning loop (grid search inside one training part).
INNER_SPLITS = 3


def sgkf(n_splits, seed):
    """Build the splitter used everywhere in the project.

    Shuffled so that the fold assignment depends on the seed, grouped so that one original
    file never lands in both train and test.

    Args:
        n_splits: number of folds.
        seed: random seed (same seed -> identical folds).
    Returns:
        a StratifiedGroupKFold instance.
    """
    return StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)


def assert_no_group_overlap(train, test, where="split"):
    """Fail loudly if any original file appears in both train and test.

    Args:
        train: DataFrame with a group column.
        test: DataFrame with a group column.
        where: label used in the error message.
    Raises:
        AssertionError: if the group_id sets intersect.
    """
    col = SPLIT['group_column']
    shared = set(train[col]) & set(test[col])
    assert not shared, "leakage in %s: %d group(s) in train and test" % (where, len(shared))


def grouped_folds(df, n_splits, seed):
    """Yield (train_index, test_index) positions of grouped, file-type-stratified folds.

    Each fold is checked: no shared groups and both classes on both sides (a fold with one
    class would make recall/FPR meaningless).

    Args:
        df: DataFrame with the stratify and group columns and a label column.
        n_splits: number of folds.
        seed: random seed.
    Yields:
        (train_positions, test_positions) numpy arrays for ``df.iloc``.
    Raises:
        AssertionError: on group overlap or a single-class side.
    """
    splitter = sgkf(n_splits, seed)
    for train_pos, test_pos in splitter.split(df, df[SPLIT['stratify_by']],
                                              df[SPLIT['group_column']]):
        train, test = df.iloc[train_pos], df.iloc[test_pos]
        assert_no_group_overlap(train, test, "CV fold")
        assert train['label'].nunique() == 2, "a CV training part has only one class"
        assert test['label'].nunique() == 2, "a CV test part has only one class"
        yield train_pos, test_pos


def inner_splits(df, seed):
    """Materialise the inner folds for GridSearchCV (it needs a reusable list).

    Args:
        df: the training part only; tuning must never see the outer test part.
        seed: random seed.
    Returns:
        list of (train_positions, test_positions).
    """
    return list(sgkf(INNER_SPLITS, seed).split(df, df[SPLIT['stratify_by']],
                                               df[SPLIT['group_column']]))
