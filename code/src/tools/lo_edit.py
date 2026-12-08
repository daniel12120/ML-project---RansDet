"""Real normal edits with LibreOffice (open -> edit -> save in the same format).

Instead of editing the file with a Python library (python-docx / openpyxl / python-pptx), a real
office application (LibreOffice) opens, edits and saves the file. This is closer to a user's save.

Types: docx, xlsx, pptx  (PDF is not handled here; LibreOffice is not a PDF editor).
Edit levels: small, medium, large, resave (open and save only).

No original file is modified: the original is copied to a temp folder and the result is written
to --out.

Must be run with a Python that has the uno module (LibreOffice's own Python on Windows), from the
project root so that `src` is importable:
  Windows (PowerShell):
      & "$env:LIBREOFFICE_HOME\\program\\python.exe" -m src.tools.lo_edit `
          --src <folder> --out <folder>
  Linux:    python3 -m src.tools.lo_edit --src <folder> --out <folder>

LibreOffice is searched on PATH, in the usual install folders, and in the folder named by the
environment variable RANSDET_SOFFICE (full path of soffice) or LIBREOFFICE_HOME; --soffice
overrides all of them.

Repeated saves (--chain N): save 1 edits the original; save k edits the result of save k-1.
Each manifest row uses the previous save as its baseline, which is what a detector sees
when a user keeps editing the same document in the same application.

Output: <out>/save<k>/<kind>/<file name> + <out>/manifest.csv
        (original = baseline of that step, root, rel, ftype, kind, step, tool, edited, status,
        error).
"""
import argparse
import os
import random
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import uno  # noqa: F401  (must be imported before com.sun.star)
from com.sun.star.awt import Point, Size
from com.sun.star.beans import PropertyValue

from src.config import SEED
from src.tools.common import (
    EDIT_KINDS,
    OFFICE_TYPES,
    add_selection_arguments,
    fake_line,
    manifest_row,
    select_files,
    write_manifest,
)

FILTERS = {'docx': 'MS Word 2007 XML',
           'xlsx': 'Calc MS Excel 2007 XML',
           'pptx': 'Impress MS PowerPoint 2007 XML'}
DEFAULT_PORT = 2002
START_TIMEOUT_S = 60
PARAGRAPH_BREAK = 0     # com.sun.star.text.ControlCharacter.PARAGRAPH_BREAK


def prop(name, value):
    """Build a UNO PropertyValue.

    Args:
        name: property name.
        value: property value.
    Returns:
        PropertyValue instance.
    """
    item = PropertyValue()
    item.Name, item.Value = name, value
    return item


def find_soffice(explicit=None):
    """Locate the LibreOffice executable.

    Search order: the explicit argument, the RANSDET_SOFFICE variable, LIBREOFFICE_HOME, PATH,
    the folder of the running Python (LibreOffice's own Python lives next to soffice), then the
    standard install folders. Several ways exist because LibreOffice installs differ per machine.

    Args:
        explicit: path given with --soffice, or None.
    Returns:
        path string of the executable.
    Raises:
        FileNotFoundError: if no candidate exists.
    """
    home = os.environ.get('LIBREOFFICE_HOME')
    program_files = [os.environ.get(v) for v in ('ProgramFiles', 'ProgramFiles(x86)')]
    candidates = [explicit, os.environ.get('RANSDET_SOFFICE'),
                  str(Path(home) / 'program' / 'soffice.exe') if home else None,
                  shutil.which('soffice'), shutil.which('soffice.exe'),
                  str(Path(sys.executable).with_name('soffice.exe')),
                  str(Path(sys.executable).with_name('soffice'))]
    candidates += [str(Path(pf) / 'LibreOffice' / 'program' / 'soffice.exe')
                   for pf in program_files if pf]
    for candidate in candidates:
        if candidate and Path(candidate).exists():
            return candidate
    raise FileNotFoundError('soffice not found. Install LibreOffice, set RANSDET_SOFFICE / '
                            'LIBREOFFICE_HOME, or pass --soffice.')


def start_office(profile_dir, soffice, port):
    """Start a headless LibreOffice and connect to it over a local socket.

    Args:
        profile_dir: throw-away user profile folder (keeps the user's own settings untouched).
        soffice: executable path.
        port: local TCP port for the UNO bridge.
    Returns:
        (process, desktop) - the Popen object and the UNO Desktop service.
    Raises:
        RuntimeError: if LibreOffice does not answer within START_TIMEOUT_S seconds.
    """
    url = 'uno:socket,host=127.0.0.1,port=%d;urp;StarOffice.ComponentContext' % port
    cmd = [soffice, '--headless', '--invisible', '--nologo', '--norestore',
           '--nodefault', '--nolockcheck',
           '-env:UserInstallation=' + Path(profile_dir).resolve().as_uri(),
           '--accept=socket,host=127.0.0.1,port=%d;urp;StarOffice.ComponentContext' % port]
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    local = uno.getComponentContext()
    resolver = local.ServiceManager.createInstanceWithContext(
        'com.sun.star.bridge.UnoUrlResolver', local)
    for _ in range(START_TIMEOUT_S):
        try:
            ctx = resolver.resolve(url)
            return proc, ctx.ServiceManager.createInstanceWithContext(
                'com.sun.star.frame.Desktop', ctx)
        except Exception:  # noqa: BLE001 - the socket is not open until LibreOffice is up
            time.sleep(1)
    proc.kill()
    raise RuntimeError('LibreOffice did not start (timeout).')


# ---------------- edits ----------------

def edit_writer(doc, kind, rng):
    """Append paragraphs (and for "large" a table) to a Writer document.

    Args:
        doc: UNO text document.
        kind: edit level.
        rng: random.Random.
    """
    text = doc.getText()
    cursor = text.createTextCursor()
    cursor.gotoEnd(False)
    n_paragraphs = {'small': rng.randint(1, 3), 'medium': rng.randint(10, 30),
                    'large': rng.randint(100, 300), 'resave': 0}[kind]
    for _ in range(n_paragraphs):
        text.insertControlCharacter(cursor, PARAGRAPH_BREAK, False)
        text.insertString(cursor, fake_line(rng), False)
    if kind == 'large':                                  # + a small table
        table = doc.createInstance('com.sun.star.text.TextTable')
        table.initialize(rng.randint(5, 15), rng.randint(3, 6))
        text.insertTextContent(cursor, table, False)


def random_block(rng, rows, cols):
    """Return a rows x cols tuple-of-tuples of random floats (UNO wants tuples)."""
    return tuple(tuple(float(rng.randint(0, 99999)) for _ in range(cols)) for _ in range(rows))


def edit_calc(doc, kind, rng):
    """Change cells (small), append rows (medium) or add a sheet (large) in a Calc document.

    Args:
        doc: UNO spreadsheet document.
        kind: edit level.
        rng: random.Random.
    """
    sheets = doc.getSheets()
    sheet = sheets.getByIndex(0)
    cursor = sheet.createCursor()
    cursor.gotoEndOfUsedArea(False)
    address = cursor.getRangeAddress()
    last_row, last_col = max(address.EndRow, 0), max(address.EndColumn, 0)
    if kind == 'small':
        for _ in range(rng.randint(1, 5)):
            sheet.getCellByPosition(rng.randint(0, last_col),
                                    rng.randint(0, last_row + 1)).setValue(rng.randint(0, 99999))
    elif kind == 'medium':
        rows, cols = rng.randint(20, 100), last_col + 1
        block = sheet.getCellRangeByPosition(0, last_row + 1, cols - 1, last_row + rows)
        block.setDataArray(random_block(rng, rows, cols))
    elif kind == 'large':
        name = 'extra_%d' % rng.randint(1, 999)
        sheets.insertNewByName(name, sheets.getCount())
        rows, cols = rng.randint(500, 2000), rng.randint(3, 8)
        sheets.getByName(name).getCellRangeByPosition(0, 0, cols - 1, rows - 1).setDataArray(
            random_block(rng, rows, cols))


def edit_impress(doc, kind, rng):
    """Add a text box (small), add slides (medium) or delete/add many slides (large).

    Args:
        doc: UNO presentation document.
        kind: edit level.
        rng: random.Random.
    """
    pages = doc.getDrawPages()
    n_pages = pages.getCount()
    if kind == 'small':
        add_textbox_to(doc, pages.getByIndex(rng.randint(0, n_pages - 1)), rng)
    elif kind == 'medium':
        for _ in range(rng.randint(1, 3)):
            add_textbox_to(doc, pages.insertNewByIndex(pages.getCount() - 1), rng)
    elif kind == 'large':
        if rng.random() < 0.5 and n_pages > 4:
            for i in sorted(rng.sample(range(n_pages), n_pages // 3), reverse=True):
                pages.remove(pages.getByIndex(i))
        else:
            for _ in range(rng.randint(5, 10)):
                add_textbox_to(doc, pages.insertNewByIndex(pages.getCount() - 1), rng)


def add_textbox_to(doc, page, rng):
    """Create a text shape with a fake sentence on the given slide.

    Args:
        doc: UNO document (creates the shape).
        page: UNO draw page.
        rng: random.Random.
    """
    shape = doc.createInstance('com.sun.star.drawing.TextShape')
    page.add(shape)
    shape.setPosition(Point(2000, 2000))
    shape.setSize(Size(12000, 2000))
    shape.setString(fake_line(rng))


EDITORS = {'docx': edit_writer, 'xlsx': edit_calc, 'pptx': edit_impress}


def process(desktop, src, dst, ext, kind, rng, tmp):
    """Open a copy of src in LibreOffice, edit it and store the result at dst.

    The original is never opened directly: LibreOffice would write lock files next to it and a
    crash could damage it.

    Args:
        desktop: UNO Desktop service.
        src: baseline file.
        dst: output file (parent folders are created).
        ext: file type.
        kind: edit level.
        rng: random.Random for this save.
        tmp: temp folder for the working copy.
    Raises:
        RuntimeError: if LibreOffice cannot load the file.
    """
    work = Path(tmp) / ('in_%d.%s' % (rng.randint(0, 10 ** 9), ext))
    shutil.copy2(src, work)
    doc = desktop.loadComponentFromURL(
        work.resolve().as_uri(), '_blank', 0,
        (prop('Hidden', True), prop('ReadOnly', False), prop('MacroExecutionMode', 0)))
    if doc is None:
        raise RuntimeError('load failed')
    try:
        EDITORS[ext](doc, kind, rng)
        dst.parent.mkdir(parents=True, exist_ok=True)
        doc.storeToURL(dst.resolve().as_uri(),
                       (prop('FilterName', FILTERS[ext]), prop('Overwrite', True)))
    finally:
        try:
            doc.close(True)
        except Exception:  # noqa: BLE001 - fall back to dispose if close is refused
            doc.dispose()
        work.unlink(missing_ok=True)


def run_chain(desktop, source, src_root, out, kind, chain, seed, tmp):
    """Make `chain` consecutive saves of one file at one edit level.

    Args:
        desktop: UNO Desktop service.
        source: original file.
        src_root: folder the original was found in (for the relative path).
        out: output folder.
        kind: edit level.
        chain: number of consecutive saves.
        seed: base seed.
        tmp: temp folder.
    Returns:
        list of manifest rows (stops after the first error: later saves would have no baseline).
    """
    ext = source.suffix.lower().lstrip('.')
    rel = source.relative_to(src_root)
    rows, prev = [], source
    for step in range(1, chain + 1):
        # Step 1 keeps the historical seed string so earlier results stay reproducible.
        key = ('%s|%s|%s|%d' % (seed, rel.as_posix(), kind, step) if step > 1
               else '%s|%s|%s' % (seed, rel.as_posix(), kind))
        dst = out / ('save%d' % step) / kind / rel
        row = manifest_row(prev, source, rel, ext, kind, step, 'libreoffice', dst)
        try:
            process(desktop, prev, dst, ext, kind, random.Random(key), tmp)
            if dst.read_bytes() == Path(prev).read_bytes():
                row['status'] = 'identical'
        except Exception as exc:  # noqa: BLE001 - record and continue with the next file
            row['status'], row['error'] = 'error', '%s: %s' % (type(exc).__name__, exc)
        rows.append(row)
        if row['status'] == 'error':
            break
        prev = dst
    return rows


def parse_args():
    """Define and parse the command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    add_selection_arguments(parser, OFFICE_TYPES)
    parser.add_argument('--kinds', nargs='+', default=list(EDIT_KINDS))
    parser.add_argument('--seed', type=int, default=SEED)
    parser.add_argument('--chain', type=int, default=1,
                        help='number of consecutive saves per file and level (default 1)')
    parser.add_argument('--soffice', default=None, help='path of soffice (default: auto-detect)')
    parser.add_argument('--port', type=int, default=DEFAULT_PORT, help='local UNO port')
    return parser.parse_args()


def main():
    """Edit every selected file with LibreOffice and write the manifest."""
    args = parse_args()
    if args.chain < 1:
        raise ValueError('--chain must be >= 1')
    unknown = set(args.kinds) - set(EDIT_KINDS)
    if unknown:
        raise ValueError('unknown edit level(s): %s' % sorted(unknown))
    src, out = Path(args.src), Path(args.out)
    files = select_files(src, set(args.types), args.seq_min, args.seq_max, args.max_files)
    out.mkdir(parents=True, exist_ok=True)
    print('Files: %d | types: %s | levels: %s | saves per chain: %d'
          % (len(files), args.types, args.kinds, args.chain))

    tmp = tempfile.mkdtemp(prefix='lo_edit_')
    proc, desktop = start_office(Path(tmp) / 'profile', find_soffice(args.soffice), args.port)
    rows, t0 = [], time.time()
    try:
        for i, source in enumerate(files, 1):
            for kind in args.kinds:
                rows += run_chain(desktop, source, src, out, kind, args.chain, args.seed, tmp)
            if i % 10 == 0 or i == len(files):
                print('  %d/%d (%.0fs)' % (i, len(files), time.time() - t0))
    finally:
        try:
            desktop.terminate()
        except Exception:  # noqa: BLE001 - already gone
            pass
        time.sleep(1)
        proc.kill()
        shutil.rmtree(tmp, ignore_errors=True)
    write_manifest(rows, out)


if __name__ == '__main__':
    if os.name != 'nt':                       # headless Linux only
        os.environ.setdefault('SAL_USE_VCLPLUGIN', 'svp')
    main()
