"""Unit tests for content_features (basic behaviour and determinism).

Run (from the project root):
    python -m unittest src.features.test_features
"""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.config import SEED
from src.features.content_features import (
    MODEL_FEATURE_NAMES,
    analyze_windows,
    calculate_compression_ratio,
    extract_all_features,
    extract_features_from_bytes,
)


class FeatureTests(unittest.TestCase):
    """Behaviour of the feature functions on small synthetic inputs."""

    def test_unchanged_and_optional_baseline(self):
        """An unchanged file has zero change features; baseline columns are opt-in."""
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 'a.txt'
            p.write_bytes('Plain readable text line\n'.encode() * 1000)
            f = extract_all_features(p, p, 'txt')
            self.assertEqual(f['content_change_ratio'], 0)
            self.assertEqual(f['compression_ratio_delta'], 0)
            self.assertEqual(f['window_change_ratio_max'], 0)
            self.assertEqual(f['structure_broken'], 0)
            self.assertNotIn('entropy_before', f)
            self.assertTrue(set(MODEL_FEATURE_NAMES) <= f.keys())
            with_baseline = extract_all_features(p, p, 'txt', include_baseline=True)
            self.assertIn('chi_square_before', with_baseline)

    def test_localized_fixed_length_change(self):
        """Random bytes written over one block are visible in the window features."""
        old = b'A' * 32768
        replacement = np.random.default_rng(SEED).integers(
            0, 256, 4096, dtype=np.uint8).tobytes()
        new = old[:12288] + replacement + old[16384:]
        f = analyze_windows(old, new)
        self.assertGreater(f['window_change_ratio_max'], .98)
        self.assertGreater(f['window_entropy_delta_max'], 7.8)
        self.assertEqual(len(old), len(new))

    def test_empty_growth_and_validation(self):
        """Empty/growing inputs are handled; bad arguments and missing files fail loudly."""
        self.assertEqual(analyze_windows(b'', b'')['window_count'], 0)
        self.assertEqual(analyze_windows(b'', b'abc')['window_change_ratio_max'], 1)
        self.assertEqual(analyze_windows(b'abc', b'')['window_change_ratio_max'], 1)
        self.assertEqual(analyze_windows(b'abc', b'abc')['window_count'], 1)
        with self.assertRaises(ValueError):
            analyze_windows(b'a', b'a', 4, 5)
        with self.assertRaises(FileNotFoundError):
            extract_all_features('missing-original', 'missing-current', 'txt')

    def test_compression(self):
        """Constant data compresses to ~0, random data does not compress."""
        noise = np.random.default_rng(0).integers(0, 256, 32768, dtype=np.uint8).tobytes()
        self.assertLess(calculate_compression_ratio(b'A' * 32768), .01)
        self.assertGreater(calculate_compression_ratio(noise), .99)
        self.assertEqual(calculate_compression_ratio(b''), 0)

    def test_extraction_is_deterministic(self):
        """The same bytes give identical features on every call (no hidden randomness)."""
        old = b'Plain readable text line\n' * 500
        new = np.random.default_rng(SEED).integers(0, 256, 4096, dtype=np.uint8).tobytes()
        first = extract_features_from_bytes(old, new, 'txt')
        second = extract_features_from_bytes(old, new, 'txt')
        self.assertEqual(first, second)
        self.assertEqual(list(first), list(second))      # same feature order too


if __name__ == '__main__':
    unittest.main()
