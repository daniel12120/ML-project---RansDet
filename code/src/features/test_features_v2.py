"""Tests for v2 features, simulator, dataset builder and predict baseline checks.

Run (from the project root):
    python -m unittest src.features.test_features_v2 -v
"""
import io
import json
import os
import random
import tempfile
import unittest
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

import src.features.content_features as cf
import src.features.encryption_simulator as sim
from src.config import SEED
from src.features import build_dataset as bd
from src.features.file_utils import normalize_type, sha256_file, supported_type
from src.features.integrity_rules import append_only_bytes, append_only_files, apply_rules


def text_blob(n_lines=3000):
    """Make deterministic text of n_lines lines (each line seeded by its index).

    Args:
        n_lines: number of lines.
    Returns:
        bytes of the text.
    """
    words = "alpha beta gamma delta epsilon zeta eta theta iota kappa".split()
    return "\n".join(" ".join(random.Random(i).choice(words) for _ in range(12))
                     for i in range(n_lines)).encode()


def random_bytes(n, seed=0):
    """Make n reproducible high-entropy bytes.

    Args:
        n: length.
        seed: numpy seed.
    Returns:
        bytes.
    """
    return np.random.default_rng(seed).integers(0, 256, n, dtype=np.uint8).tobytes()


class PartialEncryption(unittest.TestCase):
    """encrypt_partial_* report the true encrypted fraction and keep byte positions."""

    def test_inplace_preserves_positions_and_reports_true_fraction(self):
        data = text_blob()
        for mode in ('head', 'middle', 'tail', 'intermittent'):
            for frac in (0.1, 0.25, 0.5):
                out, meta = sim.encrypt_partial_inplace(data, frac, mode, 'aes',
                                                        random.Random(1))
                self.assertEqual(len(out), len(data) + 16)       # nonce appended at the end
                self.assertEqual(meta['modified_size'], len(out))
                ccr = cf._change_ratio_bytes(data, out)
                # change ratio ~= the true encrypted fraction (+ 16 bytes)
                self.assertAlmostEqual(ccr, meta['encrypted_fraction_true'], delta=0.01)
                self.assertAlmostEqual(meta['encrypted_fraction_true'], frac, delta=0.03)

    def test_legacy_insertion_inflates_aligned_change(self):
        data = text_blob()
        out, _ = sim.encrypt_partial_insertion(data, 0.25, random.Random(1))
        self.assertEqual(len(out), len(data) + 28)
        # overstates the true value 0.25 because the shifted tail no longer lines up
        self.assertGreater(cf._change_ratio_bytes(data, out), 0.45)

    def test_roundtrip_possible_with_metadata(self):
        data = text_blob(200)
        out, meta = sim.encrypt_partial_inplace(data, 0.5, 'middle', 'aes', random.Random(3))
        key, nonce = bytes.fromhex(meta['key_hex']), bytes.fromhex(meta['nonce_hex'])
        self.assertEqual(out[-16:], nonce)
        dec = sim._make_encryptor('aes', key, nonce)
        n = len(data)
        k = int(n * 0.5)
        start = (n - k) // 2
        buf = bytearray(out[:-16])
        buf[start:start + k] = dec.update(bytes(buf[start:start + k]))
        self.assertEqual(bytes(buf), data)

    def test_same_seed_gives_same_bytes(self):
        """Determinism: a fixed seed reproduces the encrypted sample exactly."""
        data = text_blob(100)
        first = sim.encrypt_full_aead(data, 'chacha20', random.Random(SEED))
        second = sim.encrypt_full_aead(data, 'chacha20', random.Random(SEED))
        self.assertEqual(first, second)

    def test_bad_arguments_fail_loudly(self):
        data = text_blob(10)
        with self.assertRaises(TypeError):
            sim.encrypt_full_aead('not bytes')
        with self.assertRaises(ValueError):
            sim.encrypt_full_stream(data, 'rot13')
        with self.assertRaises(ValueError):
            sim.encrypt_partial_inplace(data, 0.0)
        with self.assertRaises(ValueError):
            sim.encrypt_partial_inplace(data, 1.5)
        with self.assertRaises(ValueError):
            sim.encrypt_partial_inplace(data, 0.5, 'sideways')
        with self.assertRaises(ValueError):
            sim.encrypt_preserve_header_bytes(data, -1)
        with self.assertRaises(ValueError):
            sim.make_normal_edit(data, 'txt', 'gigantic', random.Random(1))

    def test_missing_source_file_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                sim.encrypt_file(str(Path(tmp) / 'nope.txt'), str(Path(tmp) / 'out.bin'))


class CDC(unittest.TestCase):
    """Content-defined chunking is robust to insertions and deletions."""

    def test_insertion_and_deletion_are_shift_robust(self):
        data = text_blob()
        inserted = data[:100000] + b"NEW PARAGRAPH " * 50 + data[100000:]
        deleted_data = data[:60000] + data[90000:]
        self.assertGreater(cf._change_ratio_bytes(data, inserted), 0.4)  # aligned diff is fooled
        new_un, _ = cf.cdc_unmatched(data, inserted)
        self.assertLess(new_un, 0.08)
        new_un, old_un = cf.cdc_unmatched(data, deleted_data)
        self.assertLess(new_un, 0.08)
        deleted = 30000 / len(data)
        self.assertGreaterEqual(old_un, deleted * 0.9)  # approximate: counts the deleted part
        self.assertLess(old_un, deleted + 0.12)         # + effect of chunk boundaries

    def test_identical_is_zero_and_random_is_one(self):
        data = text_blob()
        self.assertEqual(cf.cdc_unmatched(data, data), (0.0, 0.0))
        new_un, _ = cf.cdc_unmatched(data, random_bytes(len(data)))
        self.assertGreater(new_un, 0.99)

    def test_multiset_keeps_duplicate_counts(self):
        # Old behaviour: {A,A,B} vs {A,B} became a set => 0. Correct: one copy of A vanished.
        a, b = ('a' * 8).encode(), ('b' * 8).encode()
        old = [(a, 10), (a, 10), (b, 10)]
        self.assertAlmostEqual(cf._unmatched_fraction(old, Counter([a, b])), 10 / 30)
        self.assertEqual(cf._unmatched_fraction([(a, 10), (b, 10)], Counter([a, a, b])), 0.0)


class DeepStructure(unittest.TestCase):
    """deep_structure separates valid, damaged and undecidable files."""

    def make_docx(self):
        import docx
        document = docx.Document()
        for i in range(200):
            document.add_paragraph("hello world %d" % i)
        buffer = io.BytesIO()
        document.save(buffer)
        return buffer.getvalue()

    def test_valid_docx_then_encrypted_variants(self):
        data = self.make_docx()
        self.assertEqual(cf.deep_structure(data, 'docx')[0], cf.VALID)
        enc, _ = sim.encrypt_full_stream(data, 'aes', random.Random(1))
        self.assertEqual(cf.deep_structure(enc, 'docx')[0], cf.INVALID)
        enc, _ = sim.encrypt_preserve_header_bytes(data, 128, 'aes', 'inplace',
                                                   random.Random(1))
        self.assertEqual(cf.deep_structure(enc, 'docx')[0], cf.INVALID)

    def test_unknown_is_not_invalid(self):
        self.assertEqual(cf.deep_structure(b'whatever', 'xyz'), (cf.UNKNOWN, -1.0))
        # even if the handler itself raises an unexpected exception => UNKNOWN, not INVALID
        original = cf._deep_png

        def boom(data, ext):
            raise RuntimeError('boom')

        cf._deep_png = boom
        try:
            self.assertEqual(cf.deep_structure(b'x', 'png'), (cf.UNKNOWN, -1.0))
        finally:
            cf._deep_png = original

    def test_cannot_check_is_unknown(self):
        original = cf._deep_pdf

        def raiser(data, ext):
            raise cf._CannotCheck('no lib')

        cf._deep_pdf = raiser
        try:
            self.assertEqual(cf.deep_structure(b'%PDF-1.4', 'pdf'), (cf.UNKNOWN, -1.0))
        finally:
            cf._deep_pdf = original

    def test_png_crc(self):
        from PIL import Image
        buffer = io.BytesIO()
        Image.new('RGB', (64, 64), (200, 10, 10)).save(buffer, 'PNG')
        png = buffer.getvalue()
        self.assertEqual(cf.deep_structure(png, 'png')[0], cf.VALID)
        bad = bytearray(png)
        bad[40] ^= 0xFF
        self.assertEqual(cf.deep_structure(bytes(bad), 'png')[0], cf.INVALID)

    def test_text(self):
        self.assertEqual(cf.deep_structure(text_blob(50), 'txt')[0], cf.VALID)
        self.assertEqual(cf.deep_structure(random_bytes(5000, 1), 'txt')[0], cf.INVALID)


class NormalEdits(unittest.TestCase):
    """make_normal_edit produces changed, still-valid files."""

    def test_all_kinds_valid_and_changed(self):
        import docx
        document = docx.Document()
        for i in range(80):
            document.add_paragraph("para %d lorem ipsum" % i)
        buffer = io.BytesIO()
        document.save(buffer)
        samples = {'docx': buffer.getvalue(), 'txt': text_blob(300),
                   'json': b'{"a": 1, "b": [1, 2, 3]}'}
        for ext, data in samples.items():
            for kind in sim.EDIT_KINDS:
                res = sim.make_normal_edit(data, ext, kind, random.Random(5))
                self.assertIsNotNone(res, (ext, kind))
                self.assertNotEqual(res[0], data)
                self.assertNotEqual(cf.deep_structure(res[0], ext)[0], cf.INVALID)

    def test_json_stays_json(self):
        res = sim.make_normal_edit(b'{"a": 1, "b": [1, 2, 3]}', 'json', 'large',
                                   random.Random(2))
        json.loads(res[0].decode('utf-8'))

    def test_edit_is_reproducible(self):
        data = text_blob(200)
        first = sim.make_normal_edit(data, 'txt', 'medium', random.Random(SEED))
        second = sim.make_normal_edit(data, 'txt', 'medium', random.Random(SEED))
        self.assertEqual(first, second)


class BytesPathParity(unittest.TestCase):
    """Path-based and bytes-based extraction agree; missing inputs fail loudly."""

    def test_same_features_from_paths_and_bytes(self):
        old = text_blob()
        new, _ = sim.encrypt_partial_inplace(old, .25, 'middle', 'aes', random.Random(1))
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp) / 'a.txt', Path(tmp) / 'b.txt'
            a.write_bytes(old)
            b.write_bytes(new)
            from_paths = cf.extract_all_features(a, b, 'txt')
            from_bytes = cf.extract_features_from_bytes(old, new, 'txt')
            self.assertEqual(from_paths, from_bytes)
            self.assertTrue(set(cf.MODEL_FEATURE_NAMES) <= from_bytes.keys())
            with self.assertRaises(FileNotFoundError):
                cf.extract_all_features(a, Path(tmp) / 'missing.txt', 'txt')

    def test_cached_baseline_gives_identical_features(self):
        old = text_blob()
        new = old + b"tail"
        self.assertEqual(
            cf.extract_features_from_bytes(old, new, 'txt'),
            cf.extract_features_from_bytes(old, new, 'txt', baseline=cf.prepare_baseline(old)))

    def test_vector_raises_on_missing_feature(self):
        with self.assertRaises(KeyError):
            cf.to_model_vector({'entropy_after': 1.0}, ('entropy_after', 'nope'))


class IntegrityAndFileUtils(unittest.TestCase):
    """append_only rule, score check and file helpers."""

    def test_append_only_bytes(self):
        self.assertTrue(append_only_bytes(b'abc', b'abcdef'))
        self.assertFalse(append_only_bytes(b'abc', b'abc'))
        self.assertFalse(append_only_bytes(b'', b'abc'))
        self.assertFalse(append_only_bytes(b'abc', b'xbcdef'))

    def test_append_only_files_and_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            old, new = Path(tmp) / 'o.bin', Path(tmp) / 'n.bin'
            old.write_bytes(b'x' * 3000000)
            new.write_bytes(b'x' * 3000000 + b'tail')
            self.assertTrue(append_only_files(old, new))
            new.write_bytes(b'y' + b'x' * 2999999 + b'tail')
            self.assertFalse(append_only_files(old, new))
            with self.assertRaises(FileNotFoundError):
                append_only_files(old, Path(tmp) / 'missing.bin')

    def test_apply_rules(self):
        self.assertEqual(apply_rules(0.9, True), (0.0, 'append_only'))
        self.assertEqual(apply_rules(0.9, False), (0.9, None))
        with self.assertRaises(ValueError):
            apply_rules(1.5, False)

    def test_file_utils(self):
        self.assertEqual(normalize_type('.JPEG'), 'jpg')
        self.assertEqual(supported_type('.Docx'), 'docx')
        self.assertIsNone(supported_type('.exe'))
        self.assertIsNone(supported_type(None))
        with self.assertRaises(FileNotFoundError):
            sha256_file('definitely-missing-file')


class BuildDataset(unittest.TestCase):
    """build_dataset: grouping, determinism per seed and validation of the result."""

    def test_family_key_and_groups(self):
        self.assertEqual(bd.family_key('Lab 8 (Deadlock) (1) (1).pptx'), 'lab 8 (deadlock)')
        with tempfile.TemporaryDirectory() as tmp:
            first, second = Path(tmp) / 'Report.txt', Path(tmp) / 'Report (1).txt'
            other = Path(tmp) / 'Other.txt'
            first.write_bytes(b'one')
            second.write_bytes(b'two')
            other.write_bytes(b'three')
            groups, _ = bd.assign_groups([first, second, other])
            self.assertEqual(groups[first], groups[second])
            self.assertNotEqual(groups[first], groups[other])

    def test_same_seed_same_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            file_path = Path(tmp) / 'a.txt'
            file_path.write_bytes(text_blob(200))
            sha = sha256_file(file_path)
            task = (str(file_path), 'g_test', sha, SEED, True, None)
            rows_1, _, errors_1 = bd.process_original(task)
            rows_2, _, errors_2 = bd.process_original(task)
            self.assertEqual(errors_1, [])
            self.assertEqual(errors_2, [])
            self.assertGreater(len(rows_1), 5)
            self.assertEqual(pd.DataFrame(rows_1).to_dict('list'),
                             pd.DataFrame(rows_2).to_dict('list'))

    def test_validate_frame_catches_bad_data(self):
        with tempfile.TemporaryDirectory() as tmp:
            file_path = Path(tmp) / 'a.txt'
            file_path.write_bytes(text_blob(200))
            task = (str(file_path), 'g_test', sha256_file(file_path), SEED, True, None)
            frame = pd.DataFrame(bd.process_original(task)[0])
        bd.validate_frame(frame)                                  # a good frame passes
        with self.assertRaises(ValueError):
            bd.validate_frame(frame.drop(columns=['entropy_after']))
        broken = frame.copy()
        broken.loc[0, 'entropy_after'] = float('nan')
        with self.assertRaises(ValueError):
            bd.validate_frame(broken)
        broken = frame.copy()
        broken.loc[0, 'label'] = 2
        with self.assertRaises(ValueError):
            bd.validate_frame(broken)
        with self.assertRaises(ValueError):
            bd.validate_frame(frame[frame['label'] == 0])         # one class only


class PredictBaseline(unittest.TestCase):
    """predict.baseline_problem never accepts a file as its own baseline."""

    def test_never_compares_file_with_itself(self):
        from src.core import predict
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / 'x.txt'
            f.write_bytes(text_blob(50))
            self.assertEqual(predict.baseline_problem(f, None), predict.BASELINE_MISSING)
            self.assertEqual(predict.baseline_problem(f, Path(tmp) / 'nope.txt'),
                             predict.BASELINE_MISSING)
            self.assertEqual(predict.baseline_problem(f, f), predict.INVALID_BASELINE)
            link = Path(tmp) / 'link.txt'
            try:
                os.symlink(f, link)
                self.assertEqual(predict.baseline_problem(f, link), predict.INVALID_BASELINE)
            except (OSError, NotImplementedError):
                pass                                  # symlinks need privileges on Windows
            sub = Path(tmp) / 'sub'
            sub.mkdir()
            copy = sub / 'x.txt'
            copy.write_bytes(f.read_bytes())
            self.assertIsNone(predict.baseline_problem(f, copy))     # separate copy = accepted
            (sub / 'manifest.json').write_text(json.dumps({'x.txt': 'deadbeef'}))
            self.assertEqual(predict.baseline_problem(f, copy),
                             predict.INVALID_BASELINE)               # hash mismatch


if __name__ == '__main__':
    unittest.main()
