"""Real normal edits with Microsoft Office (Word / Excel / PowerPoint) through COM automation.

Same idea and output format as src/tools/lo_edit.py, but the application is the real Microsoft
Office installed on this Windows machine. Each step opens the file, edits it and uses the
application's own Save (not Save As), which is what a user does when editing a document
repeatedly.

Chain (--chain N): save 1 edits a copy of the original; save k edits a copy of save k-1.
Each manifest row uses the previous save as its baseline.

Requirements: Windows + Microsoft Office + pip install pywin32
Run (from the project root, venv active):
    python -m src.tools.office_edit --src <NapierOne DOCX-tiny folder> \\
        --out external/office_edits/docx --chain 3 --max-files 20

No original file is modified (every step works on a copy).
Output: <out>/save<k>/<kind>/<file name> + <out>/manifest.csv (same columns as lo_edit,
tool = word/excel/powerpoint).
Close all Office windows before running; the script starts its own hidden instances.
"""
import argparse
import random
import shutil
import sys
import time
from pathlib import Path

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

APP_NAME = {'docx': 'word', 'xlsx': 'excel', 'pptx': 'powerpoint'}
WD_COLLAPSE_END = 0
WD_DO_NOT_SAVE_CHANGES = 0
PP_ALERTS_NONE = 1
PP_LAYOUT_BLANK = 12
MSO_ORIENTATION_HORIZONTAL = 1


class Apps:
    """Starts each Office application once (hidden) and reuses it for every file."""

    def __init__(self):
        """Check that pywin32 is installed.

        Raises:
            ImportError: if win32com is missing.
        """
        import win32com.client  # noqa: F401  (pip install pywin32)
        self._apps = {}

    def get(self, ext):
        """Return the running application for a file type, starting it on first use.

        Args:
            ext: "docx", "xlsx" or "pptx".
        Returns:
            COM application object.
        """
        import win32com.client
        if ext not in self._apps:
            if ext == 'docx':
                app = win32com.client.DispatchEx('Word.Application')
                app.Visible = False
                app.DisplayAlerts = 0
            elif ext == 'xlsx':
                app = win32com.client.DispatchEx('Excel.Application')
                app.Visible = False
                app.DisplayAlerts = False
            else:
                app = win32com.client.DispatchEx('PowerPoint.Application')
                app.DisplayAlerts = PP_ALERTS_NONE
            self._apps[ext] = app
        return self._apps[ext]

    def quit(self):
        """Quit every started application, ignoring ones that are already closed."""
        for app in self._apps.values():
            try:
                app.Quit()
            except Exception:  # noqa: BLE001 - the user may have closed it already
                pass


# ---------------- edits (application's own Save) ----------------

def edit_word(app, path, kind, rng):
    """Edit a document with Word and save it in place.

    Args:
        app: Word application.
        path: file to edit (a copy, edited in place).
        kind: edit level.
        rng: random.Random.
    """
    # Open(ConfirmConversions, ReadOnly, AddToRecentFiles)
    doc = app.Documents.Open(str(path), False, False, False)
    try:
        n_paragraphs = {'small': rng.randint(1, 3), 'medium': rng.randint(10, 30),
                        'large': rng.randint(100, 300), 'resave': 0}[kind]
        for _ in range(n_paragraphs):
            doc.Content.InsertParagraphAfter()
            doc.Content.InsertAfter(fake_line(rng))
        if kind == 'large':
            end = doc.Content
            end.Collapse(WD_COLLAPSE_END)
            doc.Tables.Add(end, rng.randint(5, 15), rng.randint(3, 6))
        if kind == 'resave':
            doc.Saved = False          # force a real save with no change
        doc.Save()
    finally:
        doc.Close(WD_DO_NOT_SAVE_CHANGES)    # already saved


def random_block(rng, rows, cols):
    """Return a rows x cols tuple-of-tuples of random floats (COM wants tuples)."""
    return tuple(tuple(float(rng.randint(0, 99999)) for _ in range(cols)) for _ in range(rows))


def edit_excel(app, path, kind, rng):
    """Edit a workbook with Excel and save it in place.

    Args:
        app: Excel application.
        path: file to edit (a copy).
        kind: edit level.
        rng: random.Random.
    """
    workbook = app.Workbooks.Open(str(path), 0, False)       # UpdateLinks=0, ReadOnly=False
    try:
        sheet = workbook.Worksheets(1)
        used = sheet.UsedRange
        last_row = used.Row + used.Rows.Count - 1
        last_col = used.Column + used.Columns.Count - 1
        if kind == 'small':
            for _ in range(rng.randint(1, 5)):
                cell = sheet.Cells(rng.randint(1, last_row + 1), rng.randint(1, max(last_col, 1)))
                cell.Value = rng.randint(0, 99999)
        elif kind == 'medium':
            rows, cols = rng.randint(20, 100), max(last_col, 1)
            sheet.Range(sheet.Cells(last_row + 1, 1),
                        sheet.Cells(last_row + rows, cols)).Value = random_block(rng, rows, cols)
        elif kind == 'large':
            new = workbook.Worksheets.Add(After=workbook.Worksheets(workbook.Worksheets.Count))
            rows, cols = rng.randint(500, 2000), rng.randint(3, 8)
            new.Range(new.Cells(1, 1), new.Cells(rows, cols)).Value = random_block(rng, rows, cols)
        else:
            workbook.Saved = False
        workbook.Save()
    finally:
        workbook.Close(False)


def add_textbox(slide, rng):
    """Add a text box with one fake sentence to a slide."""
    box = slide.Shapes.AddTextbox(MSO_ORIENTATION_HORIZONTAL, 60, 60, 500, 60)
    box.TextFrame.TextRange.Text = fake_line(rng)


def edit_powerpoint(app, path, kind, rng):
    """Edit a presentation with PowerPoint and save it in place.

    Args:
        app: PowerPoint application.
        path: file to edit (a copy).
        kind: edit level.
        rng: random.Random.
    """
    # Open(ReadOnly, Untitled, WithWindow)
    pres = app.Presentations.Open(str(path), False, False, False)
    try:
        n_slides = pres.Slides.Count
        if kind == 'small' and n_slides:
            add_textbox(pres.Slides(rng.randint(1, n_slides)), rng)
        elif kind == 'medium':
            for _ in range(rng.randint(1, 3)):
                add_textbox(pres.Slides.Add(pres.Slides.Count + 1, PP_LAYOUT_BLANK), rng)
        elif kind == 'large':
            if rng.random() < 0.5 and n_slides > 4:
                for i in sorted(rng.sample(range(1, n_slides + 1), n_slides // 3), reverse=True):
                    pres.Slides(i).Delete()
            else:
                for _ in range(rng.randint(5, 10)):
                    add_textbox(pres.Slides.Add(pres.Slides.Count + 1, PP_LAYOUT_BLANK), rng)
        else:
            pres.Saved = False
        pres.Save()
    finally:
        pres.Close()


EDITORS = {'docx': edit_word, 'xlsx': edit_excel, 'pptx': edit_powerpoint}


def run_chain(apps, source, src_root, out, kind, chain, seed):
    """Make `chain` consecutive saves of one file at one edit level.

    Args:
        apps: Apps instance.
        source: original file.
        src_root: folder the original was found in.
        out: output folder.
        kind: edit level.
        chain: number of consecutive saves.
        seed: base seed.
    Returns:
        list of manifest rows (stops after the first error: later saves need that baseline).
    """
    ext = source.suffix.lower().lstrip('.')
    rel = source.relative_to(src_root)
    rows, prev = [], source
    for step in range(1, chain + 1):
        rng = random.Random('%s|%s|%s|%d' % (seed, rel.as_posix(), kind, step))
        dst = (out / ('save%d' % step) / kind / rel).resolve()
        row = manifest_row(prev, source, rel, ext, kind, step, APP_NAME[ext], dst)
        try:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(prev, dst)             # the application saves this copy in place
            EDITORS[ext](apps.get(ext), dst, kind, rng)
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
    parser.add_argument('--chain', type=int, default=3,
                        help='consecutive saves per file and level (default 3)')
    parser.add_argument('--seed', type=int, default=SEED)
    return parser.parse_args()


def main():
    """Edit every selected file with Microsoft Office and write the manifest."""
    if sys.platform != 'win32':
        sys.exit('This tool needs Windows with Microsoft Office.')
    args = parse_args()
    if args.chain < 1:
        raise ValueError('--chain must be >= 1')
    src, out = Path(args.src), Path(args.out)
    files = select_files(src, set(args.types), args.seq_min, args.seq_max, args.max_files)
    out.mkdir(parents=True, exist_ok=True)
    print('Files: %d | types: %s | levels: %s | saves per chain: %d'
          % (len(files), args.types, args.kinds, args.chain))
    try:
        apps = Apps()
    except ImportError:
        sys.exit('pywin32 is missing: pip install pywin32')
    rows, t0 = [], time.time()
    try:
        for i, source in enumerate(files, 1):
            for kind in args.kinds:
                rows += run_chain(apps, source, src, out, kind, args.chain, args.seed)
            if i % 5 == 0 or i == len(files):
                print('  %d/%d (%.0fs)' % (i, len(files), time.time() - t0))
    finally:
        apps.quit()
    write_manifest(rows, out)


if __name__ == '__main__':
    main()
