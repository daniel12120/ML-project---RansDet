"""Model definitions and grouped hyper-parameter tuning."""

from collections import OrderedDict

from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.config import MODEL
from src.ml.data import check_xy, prepare_frame
from src.ml.splits import inner_splits

# Search spaces of the model comparison (not run settings, so they live next to the models).
LOGREG_GRID = {'clf__C': [0.1, 1, 10]}
KNN_GRID = {'clf__n_neighbors': [5, 15], 'clf__weights': ['distance']}
RF_GRID = {'min_samples_leaf': [1, 3], 'max_depth': [None, 10]}
XGB_GRID = {'max_depth': [3, 6], 'learning_rate': [0.05, 0.1]}
SVM_GRID = {'clf__C': [1, 10]}
# The ablation RF is cheaper than the compared RF; its trees are 2/3 of the configured count.
ABLATION_TREE_FRACTION = 2 / 3
ABLATION_MIN_SAMPLES_LEAF = 2
XGB_TREES = 250
XGB_TREES_QUICK = 150
LOGREG_MAX_ITER = 5000


def _trees(quick, full):
    """Tree count: ``full`` normally, half of it in --quick mode."""
    return int(full) // 2 if quick else int(full)


def model_zoo(seed, pos_weight, with_svm=False, quick=False):
    """Candidate models with their tuning grids.

    Every model receives the same seed so reruns are identical. Scaling is inside the
    pipelines so it is fitted on training data only (no leakage into the test part).

    Args:
        seed: random seed passed to every model.
        pos_weight: normal:encrypted ratio, used by XGBoost's scale_pos_weight.
        with_svm: add the (slow) RBF SVM.
        quick: use fewer trees.
    Returns:
        OrderedDict name -> (estimator, param_grid).
    """
    zoo = OrderedDict()
    zoo['Logistic Regression'] = (
        Pipeline([('scaler', StandardScaler()),
                  ('clf', LogisticRegression(max_iter=LOGREG_MAX_ITER,
                                             class_weight='balanced'))]),
        LOGREG_GRID)
    zoo['KNN'] = (Pipeline([('scaler', StandardScaler()), ('clf', KNeighborsClassifier())]),
                  KNN_GRID)
    zoo['Random Forest'] = (
        RandomForestClassifier(n_estimators=_trees(quick, MODEL['n_estimators']),
                               class_weight='balanced_subsample', n_jobs=1,
                               random_state=seed),
        RF_GRID)
    try:
        from xgboost import XGBClassifier
        zoo['XGBoost'] = (
            XGBClassifier(n_estimators=XGB_TREES_QUICK if quick else XGB_TREES, subsample=0.8,
                          colsample_bytree=0.8, scale_pos_weight=pos_weight,
                          eval_metric='logloss', n_jobs=1, random_state=seed),
            XGB_GRID)
    except ImportError:
        print("[INFO] xgboost not installed - skipped (pip install xgboost)")
    if with_svm:
        zoo['SVM (RBF)'] = (
            Pipeline([('scaler', StandardScaler()),
                      ('clf', SVC(probability=True, class_weight='balanced',
                                  random_state=seed))]),
            SVM_GRID)
    return zoo


def fixed_rf(seed, quick=False):
    """Untuned Random Forest used for ablation, CV scores and the threshold study.

    Args:
        seed: random seed.
        quick: halve the number of trees.
    Returns:
        an unfitted RandomForestClassifier.
    """
    full = round(MODEL['n_estimators'] * ABLATION_TREE_FRACTION)
    return RandomForestClassifier(n_estimators=_trees(quick, full),
                                  min_samples_leaf=ABLATION_MIN_SAMPLES_LEAF,
                                  class_weight='balanced_subsample', n_jobs=MODEL['n_jobs'],
                                  random_state=seed)


def tuned_fit(est, grid, df, cols, seed):
    """Grid search with an inner grouped CV, then refit on all of ``df``.

    Tuning sees only ``df`` (the training part), so the outer test data never influences
    the chosen hyper-parameters.

    Args:
        est: unfitted estimator (cloned, not modified).
        grid: parameter grid for GridSearchCV.
        df: training DataFrame with label, file_type and group_id.
        cols: feature column names.
        seed: seed of the inner split.
    Returns:
        (best fitted estimator, best parameter dict).
    """
    X, y = prepare_frame(df, cols), df['label'].values
    check_xy(X, y)
    search = GridSearchCV(clone(est), grid, cv=inner_splits(df, seed),
                          scoring='average_precision', n_jobs=-1, refit=True)
    search.fit(X, y)
    return search.best_estimator_, search.best_params_
