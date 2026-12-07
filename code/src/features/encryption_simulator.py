"""
encryption_simulator.py  (v2)
=============================
Safe simulator for generating training data. No real ransomware is used.
All new functions work on bytes and return (bytes, metadata); they do not write
to disk - build_dataset decides whether to save anything.

Important: keys come from random.Random(seed) so the data is reproducible.
This is not secure encryption and is not meant for recovering files - it only tests the detector.
(To recover: the metadata contains key_hex / nonce_hex).

Command line (destructive, asks for confirmation):
    python -m src.features.encryption_simulator <folder>

What v2 provides:
  * encrypt_partial_inplace : partial encryption over the same bytes (no shifting).
      modes: head / middle / tail / intermittent
      Returns encrypted_fraction_true (the actual fraction) + size before/after.
  * encrypt_partial_insertion : the old method (nonce+tag inside the file), kept as a separate
      scenario that measures the effect of shifting.
  * make_normal_edit : "normal" edits with format-aware libraries (text / docx / xlsx /
      pptx / pdf / jpg / png / zip) at four levels: small / medium / large / resave.
      Each edit is checked (deep_structure) to still be valid before it is accepted
      as a normal sample.
  * make_minor_corruption : minor corruption (bit-rot / truncated tail / zero run) - normal samples
      (label 0) used to check the model does not rely only on "the file is damaged".

The old functions (encrypt_file, simulate_minor_edit, ...) are still available unchanged.
"""

import io
import json
import random
import re
import shutil
import zipfile
from pathlib import Path

from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
from cryptography.hazmat.primitives.ciphers.aead import AESGCM, ChaCha20Poly1305

from src.features.content_features import INVALID, deep_structure

# =========================================================
# Helpers
# =========================================================

ALGORITHMS = ('aes', 'chacha20')


def _check_bytes(data, name: str = 'data') -> None:
    """Fail loudly when a function receives something that is not bytes.

    Args:
        data: value to check.
        name: argument name used in the error message.
    Raises:
        TypeError: if data is not bytes or bytearray.
    """
    if not isinstance(data, (bytes, bytearray)):
        raise TypeError('%s must be bytes, got %s' % (name, type(data).__name__))


def _check_algo(algo: str) -> None:
    """Reject unknown cipher names instead of silently falling back to AES.

    Args:
        algo: cipher name.
    Raises:
        ValueError: if algo is not in ALGORITHMS.
    """
    if algo not in ALGORITHMS:
        raise ValueError('algo must be one of %s, got %r' % (ALGORITHMS, algo))


def _check_fraction(fraction: float) -> None:
    """Raise ValueError unless 0 < fraction <= 1.

    Args:
        fraction: requested share of the file to encrypt.
    Raises:
        ValueError: if the value is outside (0, 1].
    """
    if not 0 < fraction <= 1:
        raise ValueError('fraction must be in (0, 1], got %r' % (fraction,))


def _rand_bytes(rng, n: int) -> bytes:
    """Draw n bytes from a seeded random.Random so the output is reproducible.

    Args:
        rng: random.Random instance (never os.urandom: runs must repeat exactly).
        n: number of bytes.
    Returns:
        bytes of length n.
    """
    return rng.getrandbits(8 * n).to_bytes(n, 'big')


def _make_encryptor(algo: str, key: bytes, nonce16: bytes):
    """Create a stream-cipher encryptor.

    Args:
        algo: 'aes' (CTR mode) or 'chacha20'.
        key: 32-byte key.
        nonce16: 16-byte nonce / initial counter block.
    Returns:
        cryptography encryptor with update() and finalize().
    """
    if algo == 'chacha20':
        cipher = Cipher(algorithms.ChaCha20(key, nonce16), mode=None)
    else:
        cipher = Cipher(algorithms.AES(key), modes.CTR(nonce16))
    return cipher.encryptor()


def _aead_cipher(algo: str, key: bytes):
    """Return the AEAD object (ChaCha20-Poly1305 or AES-GCM) for algo.

    Args:
        algo: 'aes' or 'chacha20'.
        key: 32-byte key.
    Returns:
        object with encrypt(nonce, data, aad).
    """
    return ChaCha20Poly1305(key) if algo == 'chacha20' else AESGCM(key)


def _meta(**kw):
    """Build the metadata dict returned with every simulated sample.

    Args:
        **kw: any of the known keys; unknown keys are kept, missing ones get defaults.
    Returns:
        dict with requested_fraction, encrypted_fraction_true, encryption_mode, algorithm,
        original_size, modified_size, header_size, key_hex and nonce_hex.
    """
    base = dict(requested_fraction=None, encrypted_fraction_true=None,
                encryption_mode='', algorithm='', original_size=None,
                modified_size=None, header_size=0, key_hex='', nonce_hex='')
    base.update(kw)
    return base


def _empty_meta(fraction: float, mode: str, algo: str):
    """Metadata for the degenerate case of empty input (nothing is encrypted).

    Args:
        fraction: requested fraction.
        mode: encryption_mode label.
        algo: algorithm label.
    Returns:
        metadata dict with sizes 0 and encrypted_fraction_true 0.0.
    """
    return _meta(requested_fraction=fraction, encrypted_fraction_true=0.0,
                 encryption_mode=mode, algorithm=algo, original_size=0, modified_size=0)


def _full_meta(mode: str, algo: str, original: int, out: bytes, key: bytes, nonce: bytes,
               fraction: float = 1.0, **extra):
    """Metadata for a sample where `fraction` of the file was encrypted.

    Args:
        mode: encryption_mode label.
        algo: algorithm label.
        original: size of the input in bytes.
        out: the produced sample (its length becomes modified_size).
        key: key used (stored so a test can decrypt the sample).
        nonce: nonce used.
        fraction: requested and true encrypted fraction.
        **extra: more metadata keys, e.g. header_size.
    Returns:
        metadata dict.
    """
    return _meta(requested_fraction=fraction, encrypted_fraction_true=fraction,
                 encryption_mode=mode, algorithm=algo, original_size=original,
                 modified_size=len(out), key_hex=key.hex(), nonce_hex=nonce.hex(), **extra)


# =========================================================
# Encryption (all functions: bytes -> (bytes, meta))
# =========================================================

def encrypt_full_aead(data: bytes, algo: str = 'aes', rng=None):
    """Encrypt the whole file with an AEAD cipher: nonce(12) + ciphertext + tag(16).

    Args:
        data: file content.
        algo: 'aes' (AES-GCM) or 'chacha20' (ChaCha20-Poly1305).
        rng: random.Random for key and nonce (fresh unseeded one if None).
    Returns:
        (bytes, meta); the output is 28 bytes longer than the input.
    Raises:
        TypeError: data is not bytes. ValueError: unknown algo.
    """
    _check_bytes(data)
    _check_algo(algo)
    rng = rng or random.Random()
    key, nonce = _rand_bytes(rng, 32), _rand_bytes(rng, 12)
    out = nonce + _aead_cipher(algo, key).encrypt(nonce, data, None)
    return out, _full_meta('full_aead', algo, len(data), out, key, nonce)


def encrypt_full_stream(data: bytes, algo: str = 'aes', rng=None):
    """Encrypt the whole file in place with a stream cipher and append the 16-byte nonce.

    Args:
        data: file content.
        algo: 'aes' (CTR) or 'chacha20'.
        rng: random.Random for key and nonce.
    Returns:
        (bytes, meta); the output is 16 bytes longer than the input.
    Raises:
        TypeError: data is not bytes. ValueError: unknown algo.
    """
    _check_bytes(data)
    _check_algo(algo)
    rng = rng or random.Random()
    key, nonce = _rand_bytes(rng, 32), _rand_bytes(rng, 16)
    enc = _make_encryptor(algo, key, nonce)
    out = enc.update(data) + enc.finalize() + nonce
    return out, _full_meta('full_stream', algo, len(data), out, key, nonce)


def encrypt_preserve_header_bytes(data: bytes, header_size: int = 128,
                                  algo: str = 'aes', style: str = 'inplace',
                                  rng=None):
    """Keep the first header_size bytes readable and encrypt the rest.

    Args:
        data: file content.
        header_size: number of leading bytes left untouched (must be >= 0).
        algo: 'aes' or 'chacha20'.
        style: 'inplace' (stream cipher, nonce at the end) or 'aead'
            (header + nonce + ciphertext + tag, like the old simulator).
        rng: random.Random for key and nonce.
    Returns:
        (bytes, meta). Files not longer than header_size are fully encrypted instead,
        because there would be nothing left to encrypt.
    Raises:
        TypeError: data is not bytes. ValueError: unknown algo or negative header_size.
    """
    _check_bytes(data)
    _check_algo(algo)
    if header_size < 0:
        raise ValueError('header_size must be >= 0, got %r' % (header_size,))
    rng = rng or random.Random()
    n = len(data)
    if n <= header_size:
        return encrypt_full_stream(data, algo, rng)
    head, rest = data[:header_size], data[header_size:]
    key = _rand_bytes(rng, 32)
    if style == 'aead':
        nonce = _rand_bytes(rng, 12)
        out = head + nonce + _aead_cipher(algo, key).encrypt(nonce, rest, None)
    else:
        nonce = _rand_bytes(rng, 16)
        enc = _make_encryptor(algo, key, nonce)
        out = head + enc.update(rest) + enc.finalize() + nonce
    return out, _full_meta('preserve_header_' + style, algo, n, out, key, nonce,
                           fraction=(n - header_size) / n, header_size=header_size)


def _partial_ranges(n: int, k: int, mode: str, fraction: float, rng):
    """Choose which byte ranges encrypt_partial_inplace encrypts.

    Args:
        n: file size in bytes (> 0).
        k: number of bytes to encrypt for head/middle/tail.
        mode: 'head', 'middle', 'tail' or 'intermittent'.
        fraction: requested fraction (sets the period for 'intermittent').
        rng: random.Random (only 'intermittent' consumes randomness).
    Returns:
        list of (start, end) pairs.
    Raises:
        ValueError: unknown mode.
    """
    if mode == 'head':
        return [(0, k)]
    if mode == 'tail':
        return [(n - k, n)]
    if mode == 'middle':
        start = (n - k) // 2
        return [(start, start + k)]
    if mode == 'intermittent':      # encrypt `chunk` bytes out of every `period` bytes
        chunk = rng.choice([16, 64, 512, 4096])
        chunk = min(chunk, max(1, n // 4))
        period = max(chunk + 1, int(chunk / max(fraction, 1e-6)))
        return [(s, min(s + chunk, n)) for s in range(0, n, period)]
    raise ValueError('unknown partial mode: %s' % mode)


def encrypt_partial_inplace(data: bytes, fraction: float = 0.25,
                            mode: str = 'middle', algo: str = 'aes',
                            rng=None):
    """Encrypt part of the file over the same bytes (no shifting) and append a 16-byte nonce.

    Args:
        data: file content.
        fraction: share of the file to encrypt, in (0, 1].
        mode: 'head', 'middle', 'tail' or 'intermittent'.
        algo: 'aes' or 'chacha20'.
        rng: random.Random for key, nonce and the intermittent chunk size.
    Returns:
        (bytes, meta); encrypted_fraction_true = bytes actually encrypted / original size.
    Raises:
        TypeError: data is not bytes. ValueError: bad fraction, algo or mode.
    """
    _check_bytes(data)
    _check_algo(algo)
    _check_fraction(fraction)
    rng = rng or random.Random()
    n = len(data)
    if n == 0:
        return data, _empty_meta(fraction, 'partial_' + mode, algo)
    k = max(1, min(n, int(n * fraction)))
    ranges = _partial_ranges(n, k, mode, fraction, rng)
    key, nonce = _rand_bytes(rng, 32), _rand_bytes(rng, 16)
    enc = _make_encryptor(algo, key, nonce)
    buf, done = bytearray(data), 0
    for start, end in ranges:
        buf[start:end] = enc.update(bytes(buf[start:end]))
        done += end - start
    out = bytes(buf) + nonce
    meta = _full_meta('partial_' + mode, algo, n, out, key, nonce, fraction=fraction)
    meta['encrypted_fraction_true'] = done / n
    return out, meta


def encrypt_partial_insertion(data: bytes, fraction: float = 0.25, rng=None):
    """Old method: AES-GCM-encrypt a middle chunk and insert nonce+ciphertext+tag in its place.

    The rest of the file shifts by 28 bytes, which is why it is kept as its own scenario
    (it measures how much byte shifting inflates an aligned comparison).

    Args:
        data: file content.
        fraction: share of the file to encrypt, in (0, 1].
        rng: random.Random for key and nonce.
    Returns:
        (bytes, meta).
    Raises:
        TypeError: data is not bytes. ValueError: bad fraction.
    """
    _check_bytes(data)
    _check_fraction(fraction)
    rng = rng or random.Random()
    n = len(data)
    if n == 0:
        return data, _empty_meta(fraction, 'partial_insert', 'aes')
    k = max(1, int(n * fraction))
    start = n // 2 - k // 2
    end = start + k
    key, nonce = _rand_bytes(rng, 32), _rand_bytes(rng, 12)
    out = data[:start] + nonce + AESGCM(key).encrypt(nonce, data[start:end], None) + data[end:]
    meta = _full_meta('partial_insert', 'aes', n, out, key, nonce, fraction=fraction)
    meta['encrypted_fraction_true'] = k / n
    return out, meta


# =========================================================
# Normal edits
# =========================================================

EDIT_KINDS = ('small', 'medium', 'large', 'resave')

_WORDS = ("system backup report update review data server file user note "
          "check task meeting budget draft final version summary").split()


def _fake_line(rng, pool, structured=False):
    """Make one plausible new line of text.

    Args:
        rng: random.Random.
        pool: existing lines of the file; when given, a line is imitated with new numbers
            so the edit looks like the document's own style.
        structured: always imitate a pool line (csv/log files).
    Returns:
        str: a modified copy of a pool line, or a short random sentence.
    """
    if pool and (structured or rng.random() < 0.6):
        base = rng.choice(pool).rstrip("\r\n")
        return re.sub(r"\d+", lambda m: str(rng.randint(0, 9999)), base)
    return " ".join(rng.choice(_WORDS) for _ in range(rng.randint(5, 14)))


def _decode_text(data: bytes):
    """Decode bytes as text, trying utf-8, cp1256 (Arabic) and finally latin-1.

    Args:
        data: file bytes.
    Returns:
        (text, encoding_name). latin-1 never fails, so this always succeeds.
    """
    for enc in ("utf-8", "cp1256", "latin-1"):
        try:
            return data.decode(enc), enc
        except UnicodeDecodeError:
            continue
    return data.decode("latin-1"), "latin-1"


def _edit_json_text(text: str, ext: str, kind: str, rng):
    """Edit parsed JSON (or a notebook) so the result is still valid JSON.

    Args:
        text: JSON document.
        ext: 'json' or 'ipynb' (notebooks get cell-level edits).
        kind: 'small', 'medium' or 'large' (other kinds change nothing here).
        rng: random.Random.
    Returns:
        str: re-serialised JSON with a random indent.
    Raises:
        ValueError: text is not valid JSON.
    """
    obj = json.loads(text)
    indent = rng.choice([1, 2, 4])
    if ext == 'ipynb' and isinstance(obj, dict) and isinstance(obj.get('cells'), list):
        cells = obj['cells']

        def new_cell():
            return {"cell_type": "markdown", "metadata": {},
                    "source": [_fake_line(rng, [])]}
        if kind == 'small':
            cells.insert(rng.randint(0, len(cells)), new_cell())
        elif kind == 'medium':
            for _ in range(rng.randint(5, 15)):
                cells.insert(rng.randint(0, len(cells)), new_cell())
        elif kind == 'large':
            if rng.random() < 0.5 and len(cells) > 3:
                del cells[len(cells) // 2:]
            else:
                cells.extend([dict(c) for c in cells])
    elif isinstance(obj, list):
        if kind == 'small':
            obj.append(obj[-1] if obj else {})
        elif kind == 'medium':
            obj.extend(obj[:rng.randint(1, max(1, len(obj)))] or [{}])
        elif kind == 'large':
            obj.extend(obj * 2)
    elif isinstance(obj, dict):
        if kind == 'small':
            obj['updated_note'] = _fake_line(rng, [])
        elif kind == 'medium':
            for i in range(rng.randint(5, 20)):
                obj['note_%d' % i] = _fake_line(rng, [])
        elif kind == 'large':
            obj['archive'] = {'copy_%d' % i: dict(obj) for i in range(5)}
    return json.dumps(obj, indent=indent, ensure_ascii=False)


def _edit_lines(lines, kind, structured, rng):
    """Insert, replace or delete lines according to the edit level.

    Args:
        lines: text lines (the list is modified in place for small/medium).
        kind: 'small', 'medium' or 'large'.
        structured: imitate existing lines (csv/log).
        rng: random.Random; the call order is fixed so datasets stay reproducible.
    Returns:
        list of lines after the edit.
    """
    if kind == 'small':
        for _ in range(rng.randint(1, 5)):
            lines.insert(rng.randint(0, len(lines)), _fake_line(rng, lines, structured))
    elif kind == 'medium':
        for _ in range(rng.randint(10, 50)):
            lines.insert(rng.randint(0, len(lines)), _fake_line(rng, lines, structured))
        if lines:
            for i in rng.sample(range(len(lines)), max(1, len(lines) // 20)):
                lines[i] = _fake_line(rng, lines, structured)
    elif kind == 'large':
        if rng.random() < 0.5 and len(lines) > 4:
            lines = lines[:max(1, int(len(lines) * rng.uniform(0.4, 0.7)))]
        else:
            pos = rng.randint(0, len(lines))
            lines[pos:pos] = list(lines)          # paste a copy of the content
    return lines


def _resave_text(lines, nl, ext, rng):
    """Re-save text the way another editor would: other line ending, BOM or UTF-16.

    Args:
        lines: text lines.
        nl: the file's original newline sequence.
        ext: file type, used in the label.
        rng: random.Random.
    Returns:
        (bytes, edit_type_label).
    """
    choice = rng.choice(['crlf', 'bom', 'utf16'])
    body = nl.join(lines)
    if choice == 'crlf':
        alt = "\n" if nl == "\r\n" else "\r\n"
        return alt.join(lines).encode('utf-8', 'replace'), '%s_resave_eol' % ext
    if choice == 'bom':
        return b'\xef\xbb\xbf' + body.encode('utf-8', 'replace'), '%s_resave_bom' % ext
    return body.encode('utf-16'), '%s_resave_utf16' % ext


def edit_text(data: bytes, ext: str, kind: str, rng):
    """Edit a text-like file (txt, log, csv, json, xml, md, ipynb).

    Args:
        data: original file bytes.
        ext: file type without dot.
        kind: one of EDIT_KINDS.
        rng: random.Random.
    Returns:
        (new_bytes, edit_type_label). Invalid JSON falls back to plain-text editing.
    """
    text, enc = _decode_text(data)
    nl = "\r\n" if "\r\n" in text else "\n"
    if ext in ('json', 'ipynb'):
        try:
            if kind == 'resave':
                obj = json.loads(text)
                out = json.dumps(obj, indent=rng.choice([1, 2, 4]),
                                 ensure_ascii=rng.random() < 0.5)
            else:
                out = _edit_json_text(text, ext, kind, rng)
            return out.encode('utf-8'), '%s_%s' % (ext, kind)
        except (ValueError, TypeError):
            pass                       # not valid JSON: continue as plain text
    lines = text.splitlines()
    if kind == 'resave':
        return _resave_text(lines, nl, ext, rng)
    lines = _edit_lines(lines, kind, ext in ('csv', 'log'), rng)
    # latin-1 is only the decoder's last resort; writing it back as utf-8 keeps text readable.
    out_enc = 'utf-8' if enc == 'latin-1' else enc
    return nl.join(lines).encode(out_enc, 'replace'), '%s_%s' % (ext, kind)


def edit_docx(data: bytes, ext: str, kind: str, rng):
    """Edit a .docx by adding or removing paragraphs and saving (the whole ZIP is rewritten).

    Args:
        data: original file bytes.
        ext: file type without dot, lower case ('docx').
        kind: one of EDIT_KINDS (small, medium, large, resave).
        rng: random.Random, the only source of randomness.
    Returns:
        (new_bytes, edit_type_label).
    Raises:
        Exception: any parsing/library error; make_normal_edit catches it and retries.
    """
    import docx
    d = docx.Document(io.BytesIO(data))
    pool = [p.text for p in d.paragraphs if p.text.strip()] or _WORDS
    n = {'small': rng.randint(1, 3), 'medium': rng.randint(10, 30),
         'large': rng.randint(100, 300), 'resave': 0}[kind]
    for _ in range(n):
        d.add_paragraph(_fake_line(rng, pool))
    if kind == 'large':
        paras = list(d.paragraphs)
        if len(paras) > 6:
            for p in rng.sample(paras, len(paras) // 3):
                p._element.getparent().remove(p._element)
    d.core_properties.revision = (d.core_properties.revision or 1) + 1
    out = io.BytesIO()
    d.save(out)                        # save = the whole ZIP is rewritten
    return out.getvalue(), 'docx_%s' % kind


def edit_xlsx(data: bytes, ext: str, kind: str, rng):
    """Edit an .xlsx by changing cells, appending rows, or adding/removing data.

    Args:
        data: original file bytes.
        ext: file type without dot, lower case ('xlsx').
        kind: one of EDIT_KINDS (small, medium, large, resave).
        rng: random.Random, the only source of randomness.
    Returns:
        (new_bytes, edit_type_label).
    Raises:
        Exception: any parsing/library error; make_normal_edit catches it and retries.
    """
    import openpyxl
    wb = openpyxl.load_workbook(io.BytesIO(data))
    ws = wb.active
    max_row, max_col = ws.max_row or 1, ws.max_column or 1
    if kind == 'small':
        for _ in range(rng.randint(1, 5)):
            ws.cell(row=rng.randint(1, max_row + 1),
                    column=rng.randint(1, max_col), value=rng.randint(0, 99999))
    elif kind == 'medium':
        for _ in range(rng.randint(20, 100)):
            src = [c.value for c in ws[rng.randint(1, max_row)]]
            ws.append([v + rng.randint(1, 9) if isinstance(v, (int, float)) and
                       not isinstance(v, bool) else v for v in src])
    elif kind == 'large':
        if rng.random() < 0.5 and max_row > 6:
            ws.delete_rows(2, max_row // 3)
        else:
            ns = wb.create_sheet('extra_%d' % rng.randint(1, 999))
            for _ in range(rng.randint(500, 2000)):
                ns.append([rng.randint(0, 99999) for _ in range(rng.randint(3, 8))])
    out = io.BytesIO()
    wb.save(out)
    return out.getvalue(), 'xlsx_%s' % kind


def _drop_slide(prs, idx):
    """Remove one slide from a python-pptx presentation (also drops its relationship).

    Args:
        prs: pptx.Presentation.
        idx: zero-based slide index.
    Returns:
        None (modifies prs in place).
    """
    lst = prs.slides._sldIdLst
    sld = list(lst)[idx]
    prs.part.drop_rel(sld.rId)
    lst.remove(sld)


def edit_pptx(data: bytes, ext: str, kind: str, rng):
    """Edit a .pptx by adding a text box, adding slides or dropping slides.

    Args:
        data: original file bytes.
        ext: file type without dot, lower case ('pptx').
        kind: one of EDIT_KINDS (small, medium, large, resave).
        rng: random.Random, the only source of randomness.
    Returns:
        (new_bytes, edit_type_label).
    Raises:
        Exception: any parsing/library error; make_normal_edit catches it and retries.
    """
    from pptx import Presentation
    from pptx.util import Inches
    prs = Presentation(io.BytesIO(data))

    def add_slide():
        layout = prs.slide_layouts[min(1, len(prs.slide_layouts) - 1)]
        s = prs.slides.add_slide(layout)
        if s.shapes.title is not None:
            s.shapes.title.text = _fake_line(rng, [])

    if kind == 'small':
        slides = list(prs.slides)
        if slides:
            tb = rng.choice(slides).shapes.add_textbox(
                Inches(1), Inches(1), Inches(4), Inches(1))
            tb.text_frame.text = _fake_line(rng, [])
        else:
            add_slide()
    elif kind == 'medium':
        for _ in range(rng.randint(1, 3)):
            add_slide()
    elif kind == 'large':
        n = len(prs.slides)
        if rng.random() < 0.5 and n > 4:
            for i in sorted(rng.sample(range(n), n // 3), reverse=True):
                _drop_slide(prs, i)
        else:
            for _ in range(rng.randint(5, 10)):
                add_slide()
    out = io.BytesIO()
    prs.save(out)
    return out.getvalue(), 'pptx_%s' % kind


def _pdf_incremental(data: bytes, kind: str, rng):
    """Save a PDF the way Acrobat/Edge/Foxit do after a comment: append, never rewrite.

    Args:
        data: original PDF bytes.
        kind: 'small' (1-2 annotations) or 'medium' (3-20).
        rng: random.Random.
    Returns:
        bytes: the original PDF followed by an incremental update section.
    Raises:
        Exception: pypdf missing/too old or unsupported PDF; edit_pdf then falls back.
    """
    from pypdf import PdfWriter
    from pypdf.annotations import FreeText, Highlight, Text
    from pypdf.generic import ArrayObject, FloatObject
    w = PdfWriter(io.BytesIO(data), incremental=True)
    n = len(w.pages)
    w.add_metadata({'/ModDate': 'D:2026%02d%02d%02d%02d00' % (
        rng.randint(1, 12), rng.randint(1, 28), rng.randint(0, 23), rng.randint(0, 59))})
    k = rng.randint(1, 2) if kind == 'small' else rng.randint(3, 20)
    for _ in range(k):
        i = rng.randrange(n)
        mb = w.pages[i].mediabox
        W, H = float(mb.width), float(mb.height)
        x, y = rng.uniform(0.05, 0.7) * W, rng.uniform(0.1, 0.85) * H
        x2, y2 = min(x + rng.uniform(60, 220), W), min(y + rng.uniform(12, 40), H)
        t = rng.random()
        if t < 0.35:
            a = Text(text=_fake_line(rng, []), rect=(x, y, x + 20, y + 20), open=False)
        elif t < 0.7:
            a = FreeText(text=_fake_line(rng, []), rect=(x, y, x2, y2))
        else:
            a = Highlight(rect=(x, y, x2, y2), quad_points=ArrayObject(
                [FloatObject(v) for v in (x, y2, x2, y2, x, y, x2, y)]))
        w.add_annotation(page_number=i, annotation=a)
    if kind == 'medium' and rng.random() < 0.4:
        w.pages[rng.randrange(n)].rotate(90)
    out = io.BytesIO()
    w.write(out)
    return out.getvalue()


PDF_INCREMENTAL_P = 0.6   # share of small/medium PDF edits saved incrementally


def edit_pdf(data: bytes, ext: str, kind: str, rng):
    """Edit a PDF, preferring an incremental save for small/medium edits.

    Args:
        data: original file bytes.
        ext: file type without dot, lower case ('pdf').
        kind: one of EDIT_KINDS (small, medium, large, resave).
        rng: random.Random, the only source of randomness.
    Returns:
        (new_bytes, edit_type_label).
    Raises:
        Exception: any parsing/library error; make_normal_edit catches it and retries.
    """
    if kind in ('small', 'medium') and rng.random() < PDF_INCREMENTAL_P:
        try:
            import logging
            logging.getLogger('pypdf').setLevel(logging.ERROR)
            new = _pdf_incremental(data, kind, rng)
            if new.startswith(data) and len(new) > len(data):
                return new, 'pdf_%s_incremental' % kind
        except Exception:  # noqa: BLE001  (pypdf missing or file not supported -> full rewrite)
            pass
    import pikepdf
    pdf = pikepdf.open(io.BytesIO(data))
    n = len(pdf.pages)
    if kind == 'small':
        pdf.docinfo['/Title'] = 'Edited %d' % rng.randint(1, 999999)
    elif kind == 'medium':
        pdf.add_blank_page(page_size=(595, 842))
    elif kind == 'large':
        if n > 3:
            for i in sorted(rng.sample(range(n), n // 3), reverse=True):
                del pdf.pages[i]
        else:
            for _ in range(5):
                pdf.pages.append(pdf.pages[0])
    out = io.BytesIO()
    if kind == 'resave':
        pdf.save(out, compress_streams=True, recompress_flate=True,
                 object_stream_mode=pikepdf.ObjectStreamMode.generate)
    else:
        pdf.save(out)
    pdf.close()
    return out.getvalue(), 'pdf_%s' % kind


def edit_image(data: bytes, ext: str, kind: str, rng):
    """Re-encode a jpg/png (different quality or size) as an image editor would.

    Args:
        data: original file bytes.
        ext: file type without dot, lower case ('jpg, jpeg or png').
        kind: one of EDIT_KINDS (small, medium, large, resave).
        rng: random.Random, the only source of randomness.
    Returns:
        (new_bytes, edit_type_label).
    Raises:
        Exception: any parsing/library error; make_normal_edit catches it and retries.
    """
    from PIL import Image
    im = Image.open(io.BytesIO(data))
    im.load()
    if kind == 'large':
        f = rng.uniform(0.5, 0.8)
        im = im.resize((max(1, int(im.width * f)), max(1, int(im.height * f))))
    out = io.BytesIO()
    if ext in ('jpg', 'jpeg'):
        q = {'small': 95, 'medium': rng.randint(75, 88), 'large': 85,
             'resave': 90}[kind]
        im.convert('RGB').save(out, 'JPEG', quality=q)
    else:
        im.save(out, 'PNG', optimize=(kind != 'resave'),
                compress_level=rng.choice([1, 9]))
    return out.getvalue(), '%s_%s' % (ext, kind)


def edit_zip(data: bytes, ext: str, kind: str, rng):
    """Re-pack a zip (new compression level) and optionally add a notes file.

    Args:
        data: original file bytes.
        ext: file type without dot, lower case ('zip').
        kind: one of EDIT_KINDS (small, medium, large, resave).
        rng: random.Random, the only source of randomness.
    Returns:
        (new_bytes, edit_type_label).
    Raises:
        Exception: any parsing/library error; make_normal_edit catches it and retries.
    """
    zin = zipfile.ZipFile(io.BytesIO(data))
    out = io.BytesIO()
    with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED,
                         compresslevel=rng.choice([1, 6, 9])) as zout:
        for item in zin.infolist():
            if not item.is_dir():
                zout.writestr(item.filename, zin.read(item.filename))
        extra = {'small': 1, 'medium': 20, 'large': 200, 'resave': 0}[kind]
        if extra:
            zout.writestr('notes_%d.txt' % rng.randint(1, 999),
                          "\n".join(_fake_line(rng, []) for _ in range(extra)))
    return out.getvalue(), 'zip_%s' % kind


def edit_ole_tail(data: bytes, ext: str, kind: str, rng):
    """Edit a legacy OLE file (doc/xls/ppt) by appending text bytes at the end.

    No light library edits these formats, so this is not a real save; the edit_type label
    ('ole_tail_append_*') says so and the model must not be judged on it as a real edit.

    Args:
        data: original file bytes.
        ext: file type (unused, kept for the common handler signature).
        kind: one of EDIT_KINDS; sets the appended size.
        rng: random.Random.
    Returns:
        (new_bytes, edit_type_label).
    """
    k = {'small': 256, 'medium': 4096, 'large': 65536, 'resave': 512}[kind]
    tail = " ".join(rng.choice(_WORDS) for _ in range(k // 5)).encode()[:k]
    return data + tail, 'ole_tail_append_%s' % kind


_HANDLERS = {
    'txt': edit_text, 'log': edit_text, 'csv': edit_text, 'json': edit_text,
    'xml': edit_text, 'md': edit_text, 'ipynb': edit_text,
    'docx': edit_docx, 'xlsx': edit_xlsx, 'pptx': edit_pptx, 'pdf': edit_pdf,
    'jpg': edit_image, 'jpeg': edit_image, 'png': edit_image, 'zip': edit_zip,
    'doc': edit_ole_tail, 'xls': edit_ole_tail, 'ppt': edit_ole_tail,
}


def _semantic_ok(new: bytes, ext: str) -> bool:
    """Check that a JSON/XML result still parses (other types always pass).

    Args:
        new: edited file bytes.
        ext: file type without dot.
    Returns:
        bool: False if a JSON/XML file no longer parses.
    """
    try:
        if ext in ('json', 'ipynb'):
            json.loads(_decode_text(new)[0].lstrip('﻿'))
        elif ext == 'xml':
            import xml.etree.ElementTree as ET
            ET.fromstring(new)
    except Exception:
        return False
    return True


def make_normal_edit(data: bytes, ext: str, kind: str, rng, max_tries: int = 3):
    """Make a realistic normal edit of the given level.

    A result is accepted only if it changed the bytes, deep_structure is not INVALID, and
    JSON/XML still parses (when the original did); this keeps broken files out of the
    "normal" class.

    Args:
        data: original file bytes.
        ext: file type, with or without dot.
        kind: one of EDIT_KINDS.
        rng: random.Random.
        max_tries: attempts before giving up.
    Returns:
        (new_bytes, edit_type_label), or None if the type is unsupported, data is empty,
        or no valid edit was produced.
    Raises:
        ValueError: kind is not in EDIT_KINDS.
    """
    if kind not in EDIT_KINDS:
        raise ValueError('kind must be one of %s, got %r' % (EDIT_KINDS, kind))
    ext = ext.lower().strip('.')
    handler = _HANDLERS.get(ext)
    if handler is None or not data:
        return None
    orig_ok = _semantic_ok(data, ext)
    for _ in range(max_tries):
        try:
            new, etype = handler(data, ext, kind, rng)
        except Exception:
            continue
        if new == data:
            continue
        if deep_structure(new, ext)[0] == INVALID:
            continue
        if orig_ok and not _semantic_ok(new, ext):
            continue
        return new, etype
    return None


def make_minor_corruption(data: bytes, rng):
    """Damage a few bytes (bit flip, truncated tail or zero run); the sample is labelled normal.

    It is a hard negative: it teaches the model that "file is damaged" alone is not
    ransomware.

    Args:
        data: original file bytes.
        rng: random.Random.
    Returns:
        (new_bytes, 'corruption_<mode>'), or None if the file is under 64 bytes or unchanged.
    """
    n = len(data)
    if n < 64:
        return None
    mode = rng.choice(['bitflip', 'truncate_tail', 'zero_run'])
    buf = bytearray(data)
    if mode == 'bitflip':
        for _ in range(rng.randint(1, 3)):
            buf[rng.randrange(n)] ^= 0xFF
    elif mode == 'truncate_tail':
        buf = buf[:n - max(1, int(n * rng.uniform(0.001, 0.02)))]
    else:
        run = min(n // 2, max(8, int(n * 0.005)))
        s = rng.randrange(0, n - run)
        buf[s:s + run] = bytes(run)
    if bytes(buf) == data:
        return None
    return bytes(buf), 'corruption_' + mode


# =========================================================
# Old functions (compatible with the old code)
# =========================================================

def _write_output(dest_path, data: bytes) -> None:
    """Write bytes to dest_path, creating missing parent folders.

    Args:
        dest_path: output file path.
        data: bytes to write.
    Returns:
        None.
    """
    dest = Path(dest_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(data)


def _read_source(source_path) -> bytes:
    """Read a source file, failing clearly if it is missing.

    Args:
        source_path: input file path.
    Returns:
        file bytes.
    Raises:
        FileNotFoundError: if the file does not exist.
    """
    src = Path(source_path)
    if not src.is_file():
        raise FileNotFoundError('source file not found: %s' % src)
    return src.read_bytes()


def encrypt_file_aes(source_path: str, dest_path: str) -> None:
    """Fully encrypt a file with AES-GCM (unseeded; the key is discarded).

    Args:
        source_path: file to encrypt.
        dest_path: where to write the result.
    Returns:
        None.
    Raises:
        FileNotFoundError: source_path does not exist.
    """
    out, _ = encrypt_full_aead(_read_source(source_path), 'aes', random.Random())
    _write_output(dest_path, out)


def encrypt_file_chacha20(source_path: str, dest_path: str) -> None:
    """Fully encrypt a file with ChaCha20-Poly1305 (unseeded; the key is discarded).

    Args:
        source_path: file to encrypt.
        dest_path: where to write the result.
    Returns:
        None.
    Raises:
        FileNotFoundError: source_path does not exist.
    """
    out, _ = encrypt_full_aead(_read_source(source_path), 'chacha20', random.Random())
    _write_output(dest_path, out)


def encrypt_file(source_path: str, dest_path: str, algorithm: str = 'aes') -> str:
    """Fully encrypt a file with the named algorithm.

    Args:
        source_path: file to encrypt.
        dest_path: where to write the result.
        algorithm: 'aes' (default) or 'chacha20'.
    Returns:
        the algorithm name that was used.
    """
    if algorithm.lower() == 'chacha20':
        encrypt_file_chacha20(source_path, dest_path)
        return 'chacha20'
    encrypt_file_aes(source_path, dest_path)
    return 'aes'


def copy_file_as_normal(source_path: str, dest_path: str) -> None:
    """Copy a file unchanged (a "normal" sample).

    Args:
        source_path: file to copy.
        dest_path: destination path.
    Returns:
        None.
    """
    Path(dest_path).parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source_path, dest_path)


def simulate_minor_edit(source_path: str, dest_path: str, kind: str = 'medium',
                        seed=None) -> None:
    """Write a realistic normal edit of a file; on failure copy it unchanged.

    Args:
        source_path: file to edit.
        dest_path: where to write the result.
        kind: one of EDIT_KINDS.
        seed: seed for random.Random (None = unseeded).
    Returns:
        None.
    """
    rng = random.Random(seed)
    data = _read_source(source_path)
    res = make_normal_edit(data, Path(source_path).suffix, kind, rng)
    if res is None:
        copy_file_as_normal(source_path, dest_path)
    else:
        _write_output(dest_path, res[0])


def encrypt_file_preserve_header(source_path: str, dest_path: str,
                                 header_size: int = 128) -> None:
    """Encrypt everything after the first header_size bytes (AES-GCM style).

    Args:
        source_path: file to encrypt.
        dest_path: where to write the result.
        header_size: bytes to keep readable at the start.
    Returns:
        None.
    """
    out, _ = encrypt_preserve_header_bytes(_read_source(source_path), header_size, 'aes',
                                           'aead', random.Random())
    _write_output(dest_path, out)


def encrypt_file_partial(source_path: str, dest_path: str,
                         percentage: float = 0.25) -> None:
    """(old) Partial encryption by insertion; use encrypt_partial_inplace in new code.

    Args:
        source_path: file to encrypt.
        dest_path: where to write the result.
        percentage: share of the file to encrypt, in (0, 1].
    Returns:
        None.
    """
    out, _ = encrypt_partial_insertion(_read_source(source_path), percentage, random.Random())
    _write_output(dest_path, out)


def main(argv=None) -> None:
    """Command line: encrypt every file of a folder IN PLACE (the key is discarded).

    Destructive on purpose, so the folder is a required argument and the user must type YES.

    Args:
        argv: argument list (default: sys.argv[1:]).
    Returns:
        None.
    Raises:
        SystemExit: if the folder is missing or the user does not confirm.
    """
    import argparse
    ap = argparse.ArgumentParser(
        description='Encrypt all files of a folder in place (test data only).')
    ap.add_argument('folder', help='folder whose files will be encrypted')
    args = ap.parse_args(argv)
    target = Path(args.folder)
    if not target.is_dir():
        raise SystemExit('Not a folder: %s' % target)
    print("This will ENCRYPT IN PLACE (key is discarded) every file in:\n  %s" % target)
    if input("Type YES to continue: ").strip() != "YES":
        raise SystemExit("Aborted.")
    for f in [p for p in target.iterdir() if p.is_file()]:
        encrypt_file(str(f), str(f), algorithm="aes")
        print("  [OK] Encrypted: %s" % f.name)


if __name__ == "__main__":
    main()
