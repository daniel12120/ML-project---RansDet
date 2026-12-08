"""Natural PDF edits, the way PDF applications save them (Acrobat / Edge / Foxit ...).

PDF applications save in one of two ways:
  * incremental save : the original file unchanged + a new section appended (comment, form fill,
                       metadata). This is what usually happens on a normal Save after a comment or
                       signature.
  * full rewrite     : the file is written from scratch (Save As, optimize, delete/add pages).

Levels (kind_mode):
  small_inc    : metadata change + one comment                                   (incremental)
  medium_inc   : 5-15 comments/highlights on different pages + form fill if any + one page
                 rotated (incremental)
  small_full   : same as small, saved with Save As
  medium_full  : same as medium, saved with Save As
  large_full   : delete a third of the pages or add pages (full rewrite)
  resave_full  : open and save with recompression (full rewrite)

No original file is modified. Output: <out>/<kind>/<file name> + <out>/manifest.csv
(same manifest format as lo_edit, so src.ml.real_edits_eval can read it).

Usage (from the project root):
    python -m src.tools.pdf_edit --src <folder> --out external/pdf_edits
    python -m src.tools.pdf_edit --src <folder> --out external/pdf_edits_mupdf --engine pymupdf
Requires: pip install pypdf pikepdf   (and pymupdf for --engine pymupdf)
"""
import argparse
import io
import logging
import random
import shutil
from pathlib import Path

import pikepdf
from pypdf import PdfReader, PdfWriter
from pypdf.annotations import FreeText, Highlight, Text
from pypdf.generic import ArrayObject, FloatObject

from src.config import SEED
from src.tools.common import add_selection_arguments, manifest_row, select_files, write_manifest

KINDS = ('small_inc', 'medium_inc', 'small_full', 'medium_full', 'large_full', 'resave_full')
WORDS = 'check this ok see note fix later important review approved question typo'.split()
PRODUCERS = ['Adobe Acrobat Pro 24.1', 'Microsoft Edge PDF', 'Foxit PDF Editor']
PROGRESS_EVERY = 10


def note_text(rng):
    """Return a short fake comment (2-8 words)."""
    return ' '.join(rng.choice(WORDS) for _ in range(rng.randint(2, 8)))


def random_mod_date(rng):
    """Return a random PDF date string in 2026 (the metadata change of a save)."""
    return 'D:2026%02d%02d%02d%02d00' % (rng.randint(1, 12), rng.randint(1, 28),
                                         rng.randint(0, 23), rng.randint(0, 59))


def random_box(width, height, rng):
    """Pick a random annotation rectangle inside a page.

    Args:
        width, height: page size in points.
        rng: random.Random.
    Returns:
        (x1, y1, x2, y2) with the box clipped to the page.
    """
    x, y = rng.uniform(0.05, 0.7) * width, rng.uniform(0.1, 0.85) * height
    return x, y, min(x + rng.uniform(80, 200), width), min(y + rng.uniform(15, 40), height)


def add_annotation(writer, rng, page_index):
    """Add one random comment, free text or highlight to a page (pypdf engine).

    Args:
        writer: pypdf PdfWriter.
        rng: random.Random.
        page_index: page to annotate.
    """
    page = writer.pages[page_index]
    box = page.mediabox
    x1, y1, x2, y2 = random_box(float(box.width), float(box.height), rng)
    draw = rng.random()
    if draw < 0.4:
        annot = Text(text=note_text(rng), rect=(x1, y1, x1 + 20, y1 + 20), open=False)
    elif draw < 0.7:
        annot = FreeText(text=note_text(rng), rect=(x1, y1, x2, y2))
    else:
        quad = ArrayObject([FloatObject(v) for v in (x1, y2, x2, y2, x1, y1, x2, y1)])
        annot = Highlight(rect=(x1, y1, x2, y2), quad_points=quad)
    writer.add_annotation(page_number=page_index, annotation=annot)


def fill_form(writer, rng):
    """Fill every text field of the form, if the PDF has one (failures are ignored)."""
    try:
        fields = writer.get_fields() if hasattr(writer, 'get_fields') else None
        if fields:
            values = {k: note_text(rng) for k, v in fields.items() if v.get('/FT') == '/Tx'}
            if values:
                for i in range(len(writer.pages)):
                    writer.update_page_form_field_values(writer.pages[i], values,
                                                         auto_regenerate=False)
    except Exception:  # noqa: BLE001 - malformed forms are common; the edit is still valid
        pass


def apply_edits(writer, level, rng):
    """Apply a small or medium edit (metadata, annotations, form, rotation) with pypdf.

    Args:
        writer: pypdf PdfWriter.
        level: "small" or "medium".
        rng: random.Random.
    """
    n_pages = len(writer.pages)
    writer.add_metadata({'/ModDate': random_mod_date(rng), '/Producer': rng.choice(PRODUCERS)})
    if level == 'small':
        add_annotation(writer, rng, rng.randrange(n_pages))
        return
    for _ in range(rng.randint(5, 15)):
        add_annotation(writer, rng, rng.randrange(n_pages))
    fill_form(writer, rng)
    writer.pages[rng.randrange(n_pages)].rotate(90)


def edit_incremental(data, level, rng):
    """Incremental save: original bytes unchanged + appended section.

    Args:
        data: original PDF bytes.
        level: "small" or "medium".
        rng: random.Random.
    Returns:
        new PDF bytes.
    """
    writer = PdfWriter(io.BytesIO(data), incremental=True)   # incremental needs the original
    apply_edits(writer, level, rng)
    out = io.BytesIO()
    writer.write(out)
    return out.getvalue()


def edit_full(data, level, rng):
    """Full rewrite (Save As): annotations, page deletion/duplication or recompression.

    Args:
        data: original PDF bytes.
        level: small, medium, large or resave.
        rng: random.Random.
    Returns:
        new PDF bytes.
    """
    out = io.BytesIO()
    if level in ('small', 'medium'):
        writer = PdfWriter(clone_from=io.BytesIO(data))
        apply_edits(writer, level, rng)
        writer.write(out)
        return out.getvalue()
    pdf = pikepdf.open(io.BytesIO(data))
    n_pages = len(pdf.pages)
    if level == 'large':
        if n_pages > 3 and rng.random() < 0.6:
            for i in sorted(rng.sample(range(n_pages), n_pages // 3), reverse=True):
                del pdf.pages[i]
        else:
            for _ in range(rng.randint(2, 6)):
                pdf.pages.append(pdf.pages[rng.randrange(n_pages)])
    if level == 'resave':
        pdf.save(out, compress_streams=True, recompress_flate=True,
                 object_stream_mode=pikepdf.ObjectStreamMode.generate)
    else:
        pdf.save(out)
    pdf.close()
    return out.getvalue()


def pymupdf_annotate(doc, level, rng):
    """Change metadata, add comments and (medium) rotate a page with PyMuPDF.

    Args:
        doc: open fitz document.
        level: "small" or "medium".
        rng: random.Random.
    """
    import fitz  # pip install pymupdf
    n_pages = doc.page_count
    metadata = dict(doc.metadata or {})
    metadata['modDate'] = random_mod_date(rng)
    doc.set_metadata(metadata)
    for _ in range(1 if level == 'small' else rng.randint(5, 15)):
        page = doc[rng.randrange(n_pages)]
        x1, y1, x2, y2 = random_box(page.rect.width, page.rect.height, rng)
        draw = rng.random()
        if draw < 0.4:
            page.add_text_annot(fitz.Point(x1, y1), note_text(rng))
        elif draw < 0.7:
            page.add_freetext_annot(fitz.Rect(x1, y1, x2, y2), note_text(rng), fontsize=9)
        else:
            page.add_highlight_annot(fitz.Rect(x1, y1, x2, y2))
    if level == 'medium':
        page = doc[rng.randrange(n_pages)]
        page.set_rotation((page.rotation + 90) % 360)


def edit_pymupdf(src, dst, level, mode, rng):
    """Second engine, independent of pypdf (which the simulator uses): PyMuPDF.

    Args:
        src: original file.
        dst: output file (written by PyMuPDF).
        level: small, medium or large.
        mode: "inc" = saveIncr (original + appended section); "full" = garbage-collected,
            compressed full save (= Save As).
        rng: random.Random.
    Returns:
        bytes of the written file.
    """
    import fitz
    dst.parent.mkdir(parents=True, exist_ok=True)
    if mode == 'inc':
        shutil.copy2(src, dst)
        doc = fitz.open(str(dst))
    else:
        doc = fitz.open(str(src))
    try:
        n_pages = doc.page_count
        if level in ('small', 'medium'):
            pymupdf_annotate(doc, level, rng)
        elif level == 'large':
            if n_pages > 3 and rng.random() < 0.6:
                doc.delete_pages(sorted(rng.sample(range(n_pages), n_pages // 3)))
            else:
                for _ in range(rng.randint(2, 6)):
                    doc.fullcopy_page(rng.randrange(n_pages))
        if mode == 'inc':
            doc.saveIncr()
        else:
            doc.save(str(dst), garbage=3, deflate=True)
    finally:
        doc.close()
    return dst.read_bytes()


def make_pypdf(data, kind, rng):
    """Edit PDF bytes with the pypdf/pikepdf engine for a "<level>_<mode>" kind."""
    level, mode = kind.split('_')
    return edit_incremental(data, level, rng) if mode == 'inc' else edit_full(data, level, rng)


def edit_one(source, data, kind, engine, dst, rng):
    """Produce one edited file and classify the result.

    Args:
        source: original path.
        data: original bytes.
        kind: "<level>_<mode>".
        engine: "pypdf" or "pymupdf".
        dst: output path.
        rng: random.Random.
    Returns:
        (status, bytes) where status is "ok", "identical", "not_incremental" or "skip"
        (a combination the pymupdf engine does not produce).
    Raises:
        Exception: any engine error (the caller records it).
    """
    if engine == 'pymupdf':
        level, mode = kind.split('_')
        if mode == 'inc' and level not in ('small', 'medium'):
            return 'skip', b''
        new = edit_pymupdf(source, dst, level, mode, rng)
    else:
        new = make_pypdf(data, kind, rng)
    PdfReader(io.BytesIO(new)).pages[0]          # the result must be readable
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(new)
    if new == data:
        return 'identical', new
    if kind.endswith('_inc') and not new.startswith(data):
        return 'not_incremental', new
    return 'ok', new


def process_file(source, src_root, out, kinds, engine, seed):
    """Make every requested edit of one PDF.

    Args:
        source: original PDF.
        src_root: folder it was found in.
        out: output folder.
        kinds: edit kinds to produce.
        engine: "pypdf" or "pymupdf".
        seed: base seed (per-file/kind RNG keeps results independent of processing order).
    Returns:
        list of manifest rows.
    """
    data = source.read_bytes()
    rel = source.relative_to(src_root)
    try:
        PdfReader(io.BytesIO(data))
    except Exception as exc:  # noqa: BLE001 - damaged PDFs are recorded, not fatal
        rows = []
        for kind in kinds:
            row = manifest_row(source, source, rel, 'pdf', kind, 1, engine, '')
            row['status'], row['error'] = 'error', 'unreadable: %s' % exc
            rows.append(row)
        return rows
    rows = []
    for kind in kinds:
        rng = random.Random('%s|%s|%s' % (seed, rel.as_posix(), kind))
        dst = out / kind / rel
        row = manifest_row(source, source, rel, 'pdf', kind, 1, engine, dst)
        try:
            status, _ = edit_one(source, data, kind, engine, dst, rng)
            if status == 'skip':
                continue
            row['status'] = status
        except Exception as exc:  # noqa: BLE001 - record and continue
            row['status'], row['error'] = 'error', '%s: %s' % (type(exc).__name__, exc)
        rows.append(row)
    return rows


def parse_args():
    """Define and parse the command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    add_selection_arguments(parser)
    parser.add_argument('--kinds', nargs='+', default=list(KINDS))
    parser.add_argument('--seed', type=int, default=SEED)
    parser.add_argument('--engine', choices=['pypdf', 'pymupdf'], default='pypdf',
                        help='pymupdf = engine independent of the simulator (incremental + full)')
    return parser.parse_args()


def main():
    """Edit every selected PDF and write the manifest."""
    logging.getLogger('pypdf').setLevel(logging.ERROR)   # pypdf warns on slightly malformed files
    args = parse_args()
    unknown = set(args.kinds) - set(KINDS)
    if unknown:
        raise ValueError('unknown edit kind(s): %s' % sorted(unknown))
    src, out = Path(args.src), Path(args.out)
    files = select_files(src, {'pdf'}, args.seq_min, args.seq_max, args.max_files)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, source in enumerate(files, 1):
        rows += process_file(source, src, out, args.kinds, args.engine, args.seed)
        if i % PROGRESS_EVERY == 0 or i == len(files):
            print('  %d/%d' % (i, len(files)))
    write_manifest(rows, out)


if __name__ == '__main__':
    main()
