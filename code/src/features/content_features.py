"""
content_features.py  (v2)
=========================
Features that compare an old file (baseline) with the current file.

Design (v2):
  * All computations run on bytes (extract_features_from_bytes); the path-based version
    (extract_all_features) is only a wrapper that reads both files.
    Training and prediction therefore use exactly the same code.
  * Entropy / chi-square use numpy.bincount (much faster, same formulas).
  * Feature groups (kept separate so ablation is possible):
      - shift_robust : cdc_new_unmatched, cdc_old_unmatched
            share of content with no counterpart on the other side, even if it shifted.
      - deep_structure : deep_valid (1 / 0 / -1) , deep_fail_ratio
            real structure check (ZIP/Office/PDF/PNG/JPEG/Text), not just the first 4 bytes.
            1 = check passed, 0 = check found damage, -1 = could not decide.
      - new_randomness : cramers_v_after, chi_square_pvalue,
                         serial_correlation_after

Important: none of these features is "proof" of ransomware on its own.
"""

import collections
import hashlib
import io
import logging
import math
import struct
import zipfile
import zlib
from pathlib import Path
from xml.etree import ElementTree

import numpy as np

# =========================================================
# File signatures (magic bytes) - legacy check
# =========================================================

FILE_SIGNATURES = {
    'pdf':  [b'%PDF'],
    'jpg':  [b'\xff\xd8\xff'],
    'jpeg': [b'\xff\xd8\xff'],
    'png':  [b'\x89PNG'],
    'zip':  [b'PK\x03\x04'],
    'docx': [b'PK\x03\x04'],
    'xlsx': [b'PK\x03\x04'],
    'pptx': [b'PK\x03\x04'],
    'doc':  [b'\xd0\xcf\x11\xe0'],
    'xls':  [b'\xd0\xcf\x11\xe0'],
    'ppt':  [b'\xd0\xcf\x11\xe0'],
}

TEXT_TYPES = {'txt', 'log', 'csv', 'json', 'xml', 'md', 'ini', 'cfg', 'py',
              'js', 'html', 'css', 'ipynb'}

# Sample size used for compression (zlib is slow on large files)
COMPRESSION_SAMPLE_LIMIT = 8 * 1024 * 1024


# =========================================================
# 1. Entropy / Chi-square  (numpy.bincount)
# =========================================================

def _byte_counts(data: bytes) -> np.ndarray:
    return np.bincount(np.frombuffer(data, dtype=np.uint8), minlength=256)


def calculate_entropy(data: bytes) -> float:
    """Shannon entropy (0..8). 8 = fully random."""
    if not data:
        return 0.0
    counts = _byte_counts(data)
    p = counts[counts > 0] / len(data)
    return round(float(-(p * np.log2(p)).sum()), 6)


def entropy_delta(old_file_path: str, new_file_path: str) -> float:
    old = Path(old_file_path).read_bytes()
    new = Path(new_file_path).read_bytes()
    return round(calculate_entropy(new) - calculate_entropy(old), 6)


def get_entropy(file_path: str) -> float:
    return calculate_entropy(Path(file_path).read_bytes())


def _chi_square_raw(data: bytes) -> float:
    if not data:
        return 0.0
    expected = len(data) / 256.0
    counts = _byte_counts(data).astype(np.float64)
    return float(np.sum((counts - expected) ** 2 / expected))


def calculate_chi_square(data: bytes) -> float:
    """Chi-square of the byte distribution / 256.
    The division only rescales; it does not remove the dependence on sample size.
    (For truly random data the value is ~255/256 whatever the size)."""
    return round(_chi_square_raw(data) / 256.0, 6)


def get_chi_square(file_path: str) -> float:
    return calculate_chi_square(Path(file_path).read_bytes())


def _chi2_sf(x: float, k: int = 255) -> float:
    """p-value = P(chi2_k >= x)."""
    try:
        from scipy.stats import chi2
        return float(chi2.sf(x, k))
    except Exception:  # fallback: Wilson-Hilferty
        z = ((x / k) ** (1.0 / 3.0) - (1 - 2.0 / (9 * k))) / math.sqrt(2.0 / (9 * k))
        return 0.5 * math.erfc(z / math.sqrt(2.0))


def extra_byte_stats(data: bytes) -> dict:
    """
    cramers_v_after          : effect size independent of file length (~0 for random data).
    chi_square_pvalue        : uniformly spread between 0 and 1 for truly random data.
    serial_correlation_after : correlation of each byte with the next (~0 for random data).
    """
    n = len(data)
    if n < 3:
        return {'cramers_v_after': 0.0, 'chi_square_pvalue': 1.0,
                'serial_correlation_after': 0.0}
    chi_raw = _chi_square_raw(data)
    a = np.frombuffer(data[:4_000_000], dtype=np.uint8).astype(np.float64)
    sc = 0.0
    if a.std() > 0:
        sc = float(np.corrcoef(a[:-1], a[1:])[0, 1])
    return {
        'cramers_v_after': round(math.sqrt(chi_raw / (n * 255.0)), 6),
        'chi_square_pvalue': round(_chi2_sf(chi_raw), 6),
        'serial_correlation_after': round(sc, 6),
    }


# =========================================================
# 2. Content change (aligned) - compares the same offsets
# =========================================================

def _change_ratio_bytes(old: bytes, new: bytes) -> float:
    """Share of bytes that differ at the same offset + size difference / larger size.
    Not equal to the encrypted fraction: any insertion/deletion shifts everything after it."""
    size = max(len(old), len(new))
    if not size:
        return 0.0
    common = min(len(old), len(new))
    changed = int(np.count_nonzero(
        np.frombuffer(old[:common], dtype=np.uint8) !=
        np.frombuffer(new[:common], dtype=np.uint8)))
    return round((changed + abs(len(old) - len(new))) / size, 6)


def content_change_ratio(old_file_path: str, new_file_path: str) -> float:
    return _change_ratio_bytes(Path(old_file_path).read_bytes(),
                               Path(new_file_path).read_bytes())


# =========================================================
# 3. Content-Defined Chunking (shift-robust)
# =========================================================

def _cdc_chunks(data: bytes, bits: int = 9, min_size: int = 64,
                max_size: int = 8192):
    """Split the file into chunks whose boundaries depend on content (not on offset).
    Average chunk size ~ 2**bits bytes."""
    n = len(data)
    if n == 0:
        return []
    if n <= min_size + 8:
        return [(0, n)]
    arr = np.frombuffer(data, dtype=np.uint8)
    mult = np.uint64(0x9E3779B97F4A7C15)
    shift = np.uint64(64 - bits)
    cuts, last, seg = [], 0, 1 << 20
    for s in range(0, n - 7, seg):
        e = min(s + seg, n - 7)
        h = np.zeros(e - s, dtype=np.uint64)
        for k in range(8):
            h |= arr[s + k:e + k].astype(np.uint64) << np.uint64(8 * k)
        with np.errstate(over='ignore'):
            h = (h * mult) >> shift
        for c in (np.nonzero(h == 0)[0] + s + 8).tolist():
            while c - last > max_size:
                last += max_size
                cuts.append(last)
            if c - last >= min_size:
                cuts.append(c)
                last = c
    while n - last > max_size:
        last += max_size
        cuts.append(last)
    if not cuts or cuts[-1] != n:
        cuts.append(n)
    b = [0] + cuts
    return list(zip(b[:-1], b[1:]))


def _chunk_fingerprints(data: bytes):
    """[(fingerprint, length), ...] - repeated chunks stay repeated."""
    mv = memoryview(data)
    out = []
    for s, e in _cdc_chunks(data):
        fp = hashlib.blake2b(mv[s:e], digest_size=8).digest()
        out.append((fp, e - s))
    return out


def _unmatched_fraction(src, other_counter) -> float:
    """Share of bytes in src with no counterpart in other (multiset, not set)."""
    remaining = collections.Counter(other_counter)
    total = sum(length for _, length in src)
    if total == 0:
        return 0.0
    unmatched = 0
    for fp, ln in src:
        if remaining[fp] > 0:
            remaining[fp] -= 1
        else:
            unmatched += ln
    return unmatched / total


def cdc_unmatched(old: bytes, new: bytes, old_fps=None):
    """(new_unmatched, old_unmatched) using multiset matching.
    old_fps: fingerprints of the old file if already computed (cache)."""
    if old_fps is None:
        old_fps = _chunk_fingerprints(old)
    new_fps = _chunk_fingerprints(new)
    old_counter = collections.Counter(fp for fp, _ in old_fps)
    new_counter = collections.Counter(fp for fp, _ in new_fps)
    return (round(_unmatched_fraction(new_fps, old_counter), 6),
            round(_unmatched_fraction(old_fps, new_counter), 6))


# =========================================================
# 4. Structure: legacy header check + deep structure
# =========================================================

def _check_text_bytes(sample: bytes) -> int:
    if not sample:
        return 0
    ctrl = sum(1 for b in sample if b < 9 or b in (11, 12) or 14 <= b <= 31)
    return 1 if ctrl / len(sample) > 0.03 else 0


def structure_broken_bytes(data: bytes, file_type: str) -> int:
    """Legacy check: leading magic bytes, or the share of control bytes for text."""
    ext = file_type.lower().strip('.')
    if ext in TEXT_TYPES:
        return _check_text_bytes(data[:4096])
    signatures = FILE_SIGNATURES.get(ext)
    if signatures is None:
        return 0
    return 0 if any(data.startswith(s) for s in signatures) else 1


def structure_broken(file_path: str, file_type: str) -> int:
    with open(file_path, 'rb') as f:
        head = f.read(4096)
    return structure_broken_bytes(head, file_type)


# ---- Deep structure ------------------------------------------------
# VALID   = the check completed and the structure is sound
# INVALID = the check completed and found structural damage
# UNKNOWN = could not decide (unsupported type / missing library / password-protected file)
# No "except Exception => INVALID": any unexpected error = UNKNOWN.

VALID, INVALID, UNKNOWN = 1, 0, -1


class _CannotCheck(Exception):
    """A reason that prevents a verdict (missing library, password, unsupported compression...)."""


_OFFICE_TYPES = {'docx', 'xlsx', 'pptx'}
_ZIP_TYPES = _OFFICE_TYPES | {'zip'}


def _deep_zip(data: bytes, ext: str):
    try:
        zf = zipfile.ZipFile(io.BytesIO(data))
        names = zf.namelist()
    except (zipfile.BadZipFile, EOFError, struct.error, ValueError):
        return INVALID, 1.0
    if not names:
        return INVALID, 1.0
    if ext in _OFFICE_TYPES and '[Content_Types].xml' not in names:
        return INVALID, 1.0
    checked = bad = 0
    for name in names:
        try:
            zf.read(name)          # verifies the CRC and decompresses
            checked += 1
        except (zipfile.BadZipFile, zlib.error, EOFError, struct.error):
            checked += 1
            bad += 1
        except (RuntimeError, NotImplementedError):
            continue               # password-encrypted member / unsupported compression
    if checked == 0:
        raise _CannotCheck('no checkable zip members')
    return (VALID if bad == 0 else INVALID), bad / checked


def _deep_pdf(data: bytes, ext: str):
    try:
        import pikepdf
    except ImportError as e:
        raise _CannotCheck(str(e))
    logging.getLogger('pikepdf').setLevel(logging.CRITICAL)
    if not data.lstrip(b'\x00 \t\r\n')[:5].startswith(b'%PDF'):
        return INVALID, 1.0
    try:
        pdf = pikepdf.open(io.BytesIO(data))
    except pikepdf.PasswordError:
        raise _CannotCheck('password protected pdf')
    except pikepdf.PdfError:
        return INVALID, 1.0
    with pdf:
        if len(pdf.pages) == 0:
            return INVALID, 1.0
        total = bad = 0
        for obj in pdf.objects:
            if not isinstance(obj, pikepdf.Stream):
                continue
            # Only check streams pikepdf is expected to decode (Flate/LZW/ASCII).
            # Images (DCT/JPX/JBIG2/CCITT) fail read_bytes even when they are fine.
            flt = obj.get('/Filter', None)
            names = ([str(f) for f in flt] if isinstance(flt, pikepdf.Array)
                     else ([str(flt)] if flt is not None else []))
            if any(n in ('/DCTDecode', '/JPXDecode', '/JBIG2Decode',
                         '/CCITTFaxDecode', '/Crypt') for n in names):
                continue
            total += 1
            try:
                obj.read_bytes()
            except (pikepdf.PdfError, ValueError, zlib.error):
                bad += 1
            if total >= 3000:
                break
    ratio = bad / total if total else 0.0
    return (VALID if bad == 0 else INVALID), ratio


def _png_fail_ratio(d: bytes) -> float:
    if d[:8] != b'\x89PNG\r\n\x1a\n':
        return 1.0
    pos, total, bad, iend = 8, 0, 0, False
    while pos + 12 <= len(d):
        ln = int.from_bytes(d[pos:pos + 4], 'big')
        typ = d[pos + 4:pos + 8]
        end = pos + 8 + ln + 4
        total += 1
        if end > len(d):
            bad += 1
            break
        crc = int.from_bytes(d[end - 4:end], 'big')
        if (zlib.crc32(d[pos + 4:end - 4]) & 0xffffffff) != crc:
            bad += 1
        if typ == b'IEND':
            iend = True
            break
        pos = end
    if not iend:
        bad += 1
        total += 1
    return bad / max(total, 1)


def _deep_png(data: bytes, ext: str):
    r = _png_fail_ratio(data)
    return (VALID if r == 0 else INVALID), r


def _deep_jpeg(data: bytes, ext: str):
    try:
        from PIL import Image
    except ImportError as e:
        raise _CannotCheck(str(e))
    try:
        im = Image.open(io.BytesIO(data))
        im.load()
    except (OSError, SyntaxError, ValueError, EOFError):
        return INVALID, 1.0
    return VALID, 0.0


def _deep_text(data: bytes, ext: str):
    s = data[:2_000_000]
    if not s:
        return VALID, 0.0
    ctrl = sum(1 for b in s if b < 9 or b in (11, 12) or 14 <= b <= 31) / len(s)
    # UTF-16 (BOM) is valid text: decode it first
    if s[:2] in (b'\xff\xfe', b'\xfe\xff'):
        try:
            s.decode('utf-16')
            return VALID, 0.0
        except UnicodeDecodeError:
            pass
    bad_utf8 = s.decode('utf-8', 'replace').count('�') / len(s)
    # Old cp1256/latin-1 files can give a high bad_utf8 without being encrypted;
    # control bytes are the stronger randomness signal.
    ratio = max(ctrl, bad_utf8 if ctrl > 0.0005 else 0.0)
    return (VALID if ratio < 0.01 else INVALID), ratio


def _deep_ole(data: bytes, ext: str):
    if data[:8] != b'\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1':
        return INVALID, 1.0
    try:
        import olefile
    except ImportError:
        raise _CannotCheck('olefile not installed')
    try:
        ole = olefile.OleFileIO(io.BytesIO(data))
        ole.close()
    except (OSError, ValueError, struct.error):
        return INVALID, 1.0
    return VALID, 0.0


def deep_structure(data: bytes, file_type: str):
    """Return (status, fail_ratio):
         status     : 1 VALID / 0 INVALID / -1 UNKNOWN
         fail_ratio : 0..1 (share of damaged internal units) or -1 if UNKNOWN."""
    ext = file_type.lower().strip('.')
    if ext in _ZIP_TYPES:
        handler = _deep_zip
    elif ext == 'pdf':
        handler = _deep_pdf
    elif ext == 'png':
        handler = _deep_png
    elif ext in ('jpg', 'jpeg'):
        handler = _deep_jpeg
    elif ext in TEXT_TYPES:
        handler = _deep_text
    elif ext in ('doc', 'xls', 'ppt'):
        handler = _deep_ole
    else:
        return UNKNOWN, -1.0
    try:
        status, ratio = handler(data, ext)
        return status, round(float(ratio), 6)
    except _CannotCheck:
        return UNKNOWN, -1.0
    except Exception:           # unexpected error = could not decide (not INVALID)
        return UNKNOWN, -1.0


# =========================================================
# 5. Compression + overlapping windows
# =========================================================

def calculate_compression_ratio(data: bytes) -> float:
    """zlib(level=6) size / original size (on the first COMPRESSION_SAMPLE_LIMIT bytes).
    Can exceed 1. Compressed and encrypted files both do not compress."""
    if not data:
        return 0.0
    sample = data[:COMPRESSION_SAMPLE_LIMIT]
    return round(len(zlib.compress(sample, level=6)) / len(sample), 6)


def analyze_windows(old_data: bytes, new_data: bytes,
                    window_size: int = 4096, step_size: int = 2048,
                    old_entropies=None) -> dict:
    """Same-offset overlapping windows (the last window can be shorter).
    old_entropies: window entropies of the old file if already computed (cache)."""
    if (isinstance(window_size, bool) or not isinstance(window_size, int) or
            isinstance(step_size, bool) or not isinstance(step_size, int) or
            window_size <= 0 or not 0 < step_size <= window_size):
        raise ValueError('Require integer window_size >= step_size > 0')
    rows = {name: [] for name in (
        'entropy_after', 'entropy_delta', 'chi_square_after', 'change_ratio')}
    total = max(len(old_data), len(new_data))
    start, idx = 0, 0
    while start < total:
        old = old_data[start:start + window_size]
        new = new_data[start:start + window_size]
        after = calculate_entropy(new)
        if old_entropies is not None and idx < len(old_entropies):
            before = old_entropies[idx]
        else:
            before = calculate_entropy(old)
        rows['entropy_after'].append(after)
        rows['entropy_delta'].append(after - before)
        rows['chi_square_after'].append(calculate_chi_square(new))
        rows['change_ratio'].append(_change_ratio_bytes(old, new))
        idx += 1
        if start + window_size >= total:
            break
        start += step_size
    result = {'window_count': len(rows['change_ratio'])}
    for name, values in rows.items():
        for stat, operation in [('mean', np.mean), ('std', np.std),
                                ('min', np.min), ('max', np.max)]:
            result[f'window_{name}_{stat}'] = (
                round(float(operation(values)), 6) if values else 0.0)
    return result


def _window_entropies(data: bytes, window_size: int, step_size: int):
    out, start = [], 0
    while start < len(data):
        out.append(calculate_entropy(data[start:start + window_size]))
        if start + window_size >= len(data):
            break
        start += step_size
    return out


# =========================================================
# 5b. Content-integrity features (OOXML: docx / xlsx / pptx)
# These read the CURRENT file's internal parts and compare them to the trusted
# baseline's parts. They answer "is the real content still there?", not just
# "did the container survive?". A full save keeps content readable; encrypting
# part contents (even if the ZIP is rebuilt with correct CRCs) makes the
# decompressed parts high-entropy and, for XML parts, unparseable.
# These are MODEL FEATURES (and a shadow-mode signal), never a rule that
# overrides the model. For non-OOXML files every value is a neutral 0.0.
# =========================================================

CI_FEATURE_NAMES = (
    'ci_is_ooxml_zip', 'ci_crc_fail_ratio', 'ci_xml_parse_fail_ratio',
    'ci_media_decode_fail_ratio', 'ci_part_change_max', 'ci_part_change_mean',
    'ci_xml_entropy_max', 'ci_text_entropy_after',
)
_CI_OOXML = {'docx', 'xlsx', 'pptx'}
_CI_MAX_MEMBERS = 10000
_CI_MAX_UNCOMPRESSED = 1 << 30            # 1 GiB total
_CI_XML_SUFFIXES = ('.xml', '.rels')
_CI_IMG_SUFFIXES = ('.png', '.jpg', '.jpeg', '.gif', '.bmp', '.tif', '.tiff')
_CI_TEXT = __import__('re').compile(rb'>([^<>]+)<')
_CI_MAIN = __import__('re').compile(
    r'^(word/document\.xml|xl/worksheets/sheet\d+\.xml|xl/sharedStrings\.xml|ppt/slides/slide\d+\.xml)$')


def _ci_neutral():
    return {k: 0.0 for k in CI_FEATURE_NAMES}


def ooxml_part_map(data: bytes):
    """{member name: decompressed bytes} for an OOXML ZIP, or None if it is not a
    readable ZIP / too large / a member fails its CRC. Used for the baseline cache
    and for the current file. Never raises."""
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            infos = [i for i in zf.infolist() if not i.is_dir()]
            if not infos or len(infos) > _CI_MAX_MEMBERS:
                return None
            if sum(i.file_size for i in infos) > _CI_MAX_UNCOMPRESSED:
                return None
            if '[Content_Types].xml' not in {i.filename for i in infos}:
                return None
            out = {}
            for i in infos:
                out[i.filename] = zf.read(i)       # raises on CRC mismatch / bad data
            return out
    except Exception:  # noqa: BLE001
        return None


def ooxml_content_features(new_data: bytes, file_type: str, baseline_parts=None) -> dict:
    """Content-integrity features for the current file vs the baseline's parts."""
    if file_type not in _CI_OOXML:
        return _ci_neutral()
    parts = ooxml_part_map(new_data)
    if parts is None:
        # Not a readable OOXML package any more (full encryption, broken CRC, ...).
        r = _ci_neutral()
        # it still claims to be a docx/xlsx/pptx but its content is unreadable:
        r['ci_xml_parse_fail_ratio'] = 1.0
        r['ci_crc_fail_ratio'] = 1.0
        return r
    res = _ci_neutral()
    res['ci_is_ooxml_zip'] = 1.0
    try:
        from PIL import Image  # noqa: N812
    except ImportError:
        Image = None
    xml_total = xml_fail = img_total = img_fail = 0
    xml_entropies, text_bytes = [], bytearray()
    for name, data in parts.items():
        low = name.lower()
        if low.endswith(_CI_XML_SUFFIXES):
            xml_total += 1
            if data:
                # XML only: media parts are high-entropy even in normal files.
                xml_entropies.append(calculate_entropy(data))
            try:
                ElementTree.fromstring(data)
            except Exception:  # noqa: BLE001
                xml_fail += 1
            if _CI_MAIN.match(name):
                for m in _CI_TEXT.findall(data):
                    text_bytes += m
        elif Image is not None and low.endswith(_CI_IMG_SUFFIXES) and data:
            img_total += 1
            try:
                with Image.open(io.BytesIO(data)) as im:
                    im.verify()
            except Exception:  # noqa: BLE001
                img_fail += 1
    res['ci_xml_parse_fail_ratio'] = round(xml_fail / xml_total, 6) if xml_total else 0.0
    res['ci_media_decode_fail_ratio'] = round(img_fail / img_total, 6) if img_total else 0.0
    res['ci_xml_entropy_max'] = round(max(xml_entropies), 6) if xml_entropies else 0.0
    res['ci_text_entropy_after'] = calculate_entropy(bytes(text_bytes))
    if baseline_parts:
        changes = [_change_ratio_bytes(baseline_parts[n], parts[n])
                   for n in parts if n in baseline_parts]
        if changes:
            res['ci_part_change_max'] = round(max(changes), 6)
            res['ci_part_change_mean'] = round(float(np.mean(changes)), 6)
    return res


# =========================================================
# 5c. PDF content-integrity features
# Compare the CURRENT pdf's content with the trusted baseline's content:
#   * stream_keep_ratio : share of the baseline's streams (decoded content, or raw bytes for
#                         images) still present byte-identical in the current file. Normal saves
#                         (comments, page add/delete, full rewrite, recompression) keep most of
#                         them; encrypting byte ranges destroys the streams it touches.
#   * text_keep_ratio   : share of the baseline's words still extractable from the current file.
#   * page_ratio, new_stream_fail_ratio, text_entropy_after, opens.
# MODEL FEATURES only (never a rule). Neutral 0.0 for non-PDF files.
# =========================================================

PDF_FEATURE_NAMES = (
    'pdf_opens', 'pdf_page_ratio', 'pdf_stream_keep_ratio', 'pdf_new_stream_fail_ratio',
    'pdf_text_keep_ratio', 'pdf_text_entropy_after',
)
_PDF_MAX_STREAMS = 3000
_PDF_TEXT_PAGES = 5
_PDF_TEXT_CHARS = 200_000
_PDF_IMG_FILTERS = ('/DCTDecode', '/JPXDecode', '/JBIG2Decode', '/CCITTFaxDecode')
_PDF_WORD = __import__('re').compile('[A-Za-z\u0600-\u06FF]{3,}')   # Latin + Arabic words


def _pdf_neutral():
    return {k: 0.0 for k in PDF_FEATURE_NAMES}


def pdf_summary(data: bytes):
    """Content summary of a PDF, or None if it does not open. Never raises."""
    if not data.lstrip(b'\x00 \t\r\n')[:5].startswith(b'%PDF'):
        return None
    try:
        import pikepdf
    except ImportError:
        return None
    logging.getLogger('pikepdf').setLevel(logging.CRITICAL)
    try:
        pdf = pikepdf.open(io.BytesIO(data))
    except Exception:  # noqa: BLE001  (broken / password protected)
        return None
    hashes, total, bad = set(), 0, 0
    try:
        with pdf:
            pages = len(pdf.pages)
            if pages == 0:
                return None
            for obj in pdf.objects:
                if not isinstance(obj, pikepdf.Stream):
                    continue
                total += 1
                flt = obj.get('/Filter', None)
                names = ([str(f) for f in flt] if isinstance(flt, pikepdf.Array)
                         else ([str(flt)] if flt is not None else []))
                try:
                    b = (obj.read_raw_bytes() if any(n in _PDF_IMG_FILTERS for n in names)
                         else obj.read_bytes())
                    hashes.add(hashlib.blake2b(b, digest_size=8).digest())
                except Exception:  # noqa: BLE001
                    bad += 1
                if total >= _PDF_MAX_STREAMS:
                    break
    except Exception:  # noqa: BLE001
        return None
    text = ''
    try:
        import pypdf
        logging.getLogger('pypdf').setLevel(logging.CRITICAL)
        rd = pypdf.PdfReader(io.BytesIO(data), strict=False)
        parts = []
        for pg in rd.pages[:_PDF_TEXT_PAGES]:
            try:
                parts.append(pg.extract_text() or '')
            except Exception:  # noqa: BLE001
                pass
            if sum(map(len, parts)) > _PDF_TEXT_CHARS:
                break
        text = ''.join(parts)[:_PDF_TEXT_CHARS]
    except Exception:  # noqa: BLE001
        text = ''
    return dict(pages=pages, hashes=hashes, fail_ratio=(bad / total if total else 0.0),
                words=set(w.lower() for w in _PDF_WORD.findall(text)),
                text_entropy=calculate_entropy(text.encode('utf-8', 'ignore')))


def pdf_content_features(new_data: bytes, file_type: str, baseline_summary=None) -> dict:
    if file_type != 'pdf':
        return _pdf_neutral()
    cur = pdf_summary(new_data)
    res = _pdf_neutral()
    if cur is None:
        return res                                  # does not open: pdf_opens = 0, the rest 0
    res['pdf_opens'] = 1.0
    res['pdf_new_stream_fail_ratio'] = round(cur['fail_ratio'], 6)
    res['pdf_text_entropy_after'] = cur['text_entropy']
    if baseline_summary:
        if baseline_summary['pages']:
            res['pdf_page_ratio'] = round(cur['pages'] / baseline_summary['pages'], 6)
        if baseline_summary['hashes']:
            res['pdf_stream_keep_ratio'] = round(
                len(baseline_summary['hashes'] & cur['hashes'])
                / len(baseline_summary['hashes']), 6)
        if baseline_summary['words']:
            res['pdf_text_keep_ratio'] = round(
                len(baseline_summary['words'] & cur['words']) / len(baseline_summary['words']), 6)
        else:
            res['pdf_text_keep_ratio'] = 1.0 if not cur['words'] else 0.0
    return res


# =========================================================
# 6. Feature lists / groups
# =========================================================

BASE_FEATURE_NAMES = (
    'entropy_after', 'entropy_delta', 'content_change_ratio',
    'chi_square_after', 'structure_broken', 'compression_ratio',
    'compression_ratio_delta',
) + tuple(f'window_{name}_{stat}' for name in (
    'entropy_after', 'entropy_delta', 'chi_square_after', 'change_ratio'
) for stat in ('mean', 'std', 'min', 'max'))

FEATURE_GROUPS = {
    'change_aligned': ['content_change_ratio', 'window_change_ratio_mean',
                       'window_change_ratio_std', 'window_change_ratio_min',
                       'window_change_ratio_max'],
    'shift_robust': ['cdc_new_unmatched', 'cdc_old_unmatched'],
    'deep_structure': ['deep_valid', 'deep_fail_ratio'],
    'new_randomness': ['cramers_v_after', 'chi_square_pvalue',
                       'serial_correlation_after'],
    'content_integrity': list(CI_FEATURE_NAMES),
    'pdf_integrity': list(PDF_FEATURE_NAMES),
}

EXTRA_FEATURE_NAMES = tuple(
    f for g in ('shift_robust', 'deep_structure', 'new_randomness', 'content_integrity',
                'pdf_integrity')
    for f in FEATURE_GROUPS[g])

MODEL_FEATURE_NAMES = BASE_FEATURE_NAMES + EXTRA_FEATURE_NAMES

# Columns with huge values (chi-square up to thousands) -> log1p before scale-sensitive models
LOG_FEATURES = tuple(f for f in MODEL_FEATURE_NAMES if 'chi_square_after' in f)


def to_model_vector(feats: dict, names=MODEL_FEATURE_NAMES) -> np.ndarray:
    """Turn a feature dict into the numeric vector the model expects.

    The same transform runs in training and prediction; chi-square columns get log1p.

    Args:
        feats: feature name -> value, as returned by extract_features_from_bytes.
        names: ordered feature names (default MODEL_FEATURE_NAMES; the order is the
            column order the trained model was fitted on).
    Returns:
        1-D float numpy array, one value per name.
    Raises:
        KeyError: if a feature is missing (never silently filled with 0).
    """
    row = []
    for n in names:
        v = float(feats[n])
        if n in LOG_FEATURES:
            v = math.log1p(max(v, 0.0))
        row.append(v)
    return np.array(row, dtype=float)


# =========================================================
# 7. Public extraction API
# =========================================================

def prepare_baseline(old_data: bytes, window_size: int = 4096,
                     step_size: int = 2048) -> dict:
    """Compute everything that depends only on the old file, once, for reuse.

    Args:
        old_data: bytes of the baseline file.
        window_size: window length in bytes for the windowed entropy.
        step_size: stride in bytes between windows.
    Returns:
        dict with entropy, compression, window_entropies, cdc_fps, ooxml_parts and
        pdf_summary; pass it as ``baseline=`` to extract_features_from_bytes.
    """
    return {
        'entropy': calculate_entropy(old_data),
        'compression': calculate_compression_ratio(old_data),
        'window_entropies': _window_entropies(old_data, window_size, step_size),
        'cdc_fps': _chunk_fingerprints(old_data),
        'ooxml_parts': ooxml_part_map(old_data),
        'pdf_summary': pdf_summary(old_data),
    }


def extract_features_from_bytes(old_data: bytes, new_data: bytes,
                                file_type: str, *, window_size: int = 4096,
                                step_size: int = 2048,
                                include_baseline: bool = False,
                                baseline: dict = None) -> dict:
    """Compute all features of a (baseline, current) pair; the one path for training and prediction.

    Args:
        old_data: bytes of the baseline file.
        new_data: bytes of the current file.
        file_type: extension such as 'pdf' or '.docx' (case and leading dot ignored).
        window_size: window length in bytes for window features.
        step_size: stride in bytes between windows.
        include_baseline: also return entropy_before and chi_square_before.
        baseline: result of prepare_baseline(old_data) to skip recomputing it.
    Returns:
        dict feature name -> value (contains every name in MODEL_FEATURE_NAMES).
    """
    ft = file_type.lower().strip('.')
    if baseline is None:
        baseline = prepare_baseline(old_data, window_size, step_size)
    before = baseline['entropy']
    after = calculate_entropy(new_data)
    compression = calculate_compression_ratio(new_data)
    new_un, old_un = cdc_unmatched(old_data, new_data, baseline['cdc_fps'])
    d_status, d_ratio = deep_structure(new_data, ft)
    result = {
        'file_type': ft,
        'file_size_before': len(old_data),
        'file_size_after': len(new_data),
        'entropy_after': after,
        'entropy_delta': round(after - before, 6),
        'content_change_ratio': _change_ratio_bytes(old_data, new_data),
        'chi_square_after': calculate_chi_square(new_data),
        'structure_broken': structure_broken_bytes(new_data, ft),
        'compression_ratio': compression,
        'compression_ratio_delta': round(compression - baseline['compression'], 6),
        'cdc_new_unmatched': new_un,
        'cdc_old_unmatched': old_un,
        'deep_valid': d_status,
        'deep_fail_ratio': d_ratio,
    }
    result.update(extra_byte_stats(new_data))
    result.update(analyze_windows(old_data, new_data, window_size, step_size,
                                  baseline['window_entropies']))
    result.update(ooxml_content_features(new_data, ft, baseline.get('ooxml_parts')))
    result.update(pdf_content_features(new_data, ft, baseline.get('pdf_summary')))
    if include_baseline:
        result.update(entropy_before=before,
                      chi_square_before=calculate_chi_square(old_data))
    return result


def extract_all_features(original_path, current_path, file_type: str,
                         **kwargs) -> dict:
    """Read both files and call extract_features_from_bytes.

    Args:
        original_path: path of the baseline file.
        current_path: path of the current file.
        file_type: extension such as 'pdf'.
        **kwargs: forwarded to extract_features_from_bytes.
    Returns:
        feature dict (see extract_features_from_bytes).
    Raises:
        FileNotFoundError: if either file is missing (never returns zeros instead).
    """
    old_data = Path(original_path).read_bytes()
    new_data = Path(current_path).read_bytes()
    return extract_features_from_bytes(old_data, new_data, file_type, **kwargs)
