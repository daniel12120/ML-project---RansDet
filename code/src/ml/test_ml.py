"""Quick tests for the ML helpers (synthetic data only).

Run from the project root:
    python -m unittest src.ml.test_ml
"""

import os
import tempfile
import unittest

import numpy as np
import pandas as pd

from src.features.content_features import MODEL_FEATURE_NAMES
from src.ml.data import load_data, make_holdout, prepare_frame, validate_frame
from src.ml.metrics import metrics
from src.ml.splits import assert_no_group_overlap, sgkf
from src.ml.thresholds import pick_threshold

FEATURES = list(MODEL_FEATURE_NAMES)


def synthetic_frame(n_groups=40, rows_per_group=4, seed=0):
    """Small valid feature table: n_groups files, rows_per_group variants each."""
    rng = np.random.default_rng(seed)
    rows = []
    for g in range(n_groups):
        file_type = ['docx', 'pdf', 'txt', 'jpg'][g % 4]
        for v in range(rows_per_group):
            row = {c: float(rng.random()) for c in FEATURES}
            row.update(group_id='g%d' % g, file_type=file_type, type_family='fam%d' % (g % 2),
                       scenario='s', scenario_family='f', label=(g + v) % 2,
                       edit_kind='large', encrypted_fraction_true=0.5)
            rows.append(row)
    return pd.DataFrame(rows)


class MetricsTest(unittest.TestCase):
    """Metrics on a hand-made example."""

    def test_confusion_and_rates(self):
        y = [1, 1, 1, 0, 0, 0, 0, 0]
        p = [0.9, 0.8, 0.2, 0.7, 0.1, 0.1, 0.2, 0.3]
        m = metrics(y, p, thr=0.5)
        self.assertEqual((m['tp'], m['fn'], m['fp'], m['tn']), (2, 1, 1, 4))
        self.assertAlmostEqual(m['recall'], 2 / 3)
        self.assertAlmostEqual(m['fpr'], 1 / 5)
        self.assertAlmostEqual(m['precision'], 2 / 3)
        self.assertAlmostEqual(m['accuracy'], 6 / 8)

    def test_single_class_gives_nan_auc(self):
        m = metrics([0, 0], [0.1, 0.2])
        self.assertTrue(np.isnan(m['roc_auc']))

    def test_length_mismatch_fails(self):
        with self.assertRaises(ValueError):
            metrics([0, 1], [0.5])

    def test_pick_threshold_is_lowest_meeting_target(self):
        tab = pd.DataFrame({'threshold': [0.1, 0.2, 0.3], 'fpr': [0.5, 0.04, 0.0]})
        self.assertEqual(pick_threshold(tab, 0.05), 0.2)
        self.assertIsNone(pick_threshold(tab.assign(fpr=0.9), 0.05))


class SplitTest(unittest.TestCase):
    """Holdout split: no leakage and reproducible."""

    def test_holdout_has_no_group_overlap(self):
        dev, hold = make_holdout(synthetic_frame(), seed=1)
        self.assertFalse(set(dev['group_id']) & set(hold['group_id']))
        self.assertEqual(len(dev) + len(hold), 160)

    def test_same_seed_same_split(self):
        df = synthetic_frame()
        dev1, _ = make_holdout(df, seed=5)
        dev2, _ = make_holdout(df, seed=5)
        pd.testing.assert_frame_equal(dev1, dev2)
        folds1 = [t.tolist() for _, t in sgkf(5, 3).split(df, df['file_type'], df['group_id'])]
        folds2 = [t.tolist() for _, t in sgkf(5, 3).split(df, df['file_type'], df['group_id'])]
        self.assertEqual(folds1, folds2)

    def test_overlap_check_fails_loudly(self):
        df = synthetic_frame()
        with self.assertRaises(AssertionError):
            assert_no_group_overlap(df.iloc[:10], df.iloc[5:15])


class LoadDataTest(unittest.TestCase):
    """load_data must fail loudly on bad input."""

    def _write(self, df):
        handle, path = tempfile.mkstemp(suffix='.csv')
        os.close(handle)
        self.addCleanup(os.remove, path)
        df.to_csv(path, index=False)
        return path

    def test_valid_file_loads_in_model_order(self):
        df, cols = load_data(self._write(synthetic_frame()))
        self.assertEqual(cols, FEATURES)
        self.assertEqual(prepare_frame(df, cols).shape, (len(df), len(FEATURES)))

    def test_missing_column_fails(self):
        df = synthetic_frame().drop(columns=[FEATURES[0]])
        with self.assertRaises(ValueError):
            load_data(self._write(df))

    def test_nan_fails_unless_allowed(self):
        df = synthetic_frame()
        df.loc[3, FEATURES[1]] = np.nan
        with self.assertRaises(ValueError):
            load_data(self._write(df))
        filled, _ = load_data(self._write(df), allow_fillna=True)
        self.assertEqual(filled.loc[3, FEATURES[1]], 0)

    def test_bad_labels_fail(self):
        df = synthetic_frame()
        df.loc[0, 'label'] = 2
        with self.assertRaises(ValueError):
            validate_frame(df)
        with self.assertRaises(ValueError):
            validate_frame(synthetic_frame().assign(label=0))


if __name__ == '__main__':
    unittest.main()
