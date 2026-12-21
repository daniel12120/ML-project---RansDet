"""Writing and printing results: tables, JSON reports and run settings."""

import json
from datetime import datetime
from pathlib import Path

from src.config import MODEL, SEED, SPLIT, THRESHOLD, path

DEFAULT_CSV = path('features_csv')
MODELS_DIR = path('models_dir')
REPORTS_DIR = path('reports_dir')
TABLES_DIR = REPORTS_DIR / 'tables'


def run_settings(args, extra=None):
    """Collect everything needed to repeat a run exactly.

    Args:
        args: argparse namespace (seed, repeats, csv, ... are copied as given).
        extra: optional dict merged into the result (for example the split sizes).
    Returns:
        JSON-serialisable dict.
    """
    settings = dict(timestamp=datetime.now().isoformat(), config_seed=SEED, split=SPLIT,
                    model=MODEL, threshold=THRESHOLD,
                    arguments={k: str(v) if isinstance(v, Path) else v
                               for k, v in vars(args).items()})
    settings.update(extra or {})
    return settings


def write_json(data, out_path):
    """Write ``data`` as indented UTF-8 JSON (unknown types are stringified).

    Args:
        data: JSON-serialisable object.
        out_path: target file; its folder must exist.
    """
    Path(out_path).write_text(json.dumps(data, indent=2, ensure_ascii=False, default=str),
                              encoding='utf-8')


def announce_run(title, settings, out_dir):
    """Print the seed and split settings and save them as run_settings.json.

    Args:
        title: heading printed first.
        settings: dict from ``run_settings``.
        out_dir: report folder (created if missing).
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print("=" * 70 + "\n%s  (%s)\n" % (title, datetime.now().strftime('%Y-%m-%d %H:%M'))
          + "=" * 70)
    print("seed=%s | split=%s" % (settings['arguments'].get('seed'), settings['split']))
    write_json(settings, out_dir / 'run_settings.json')


def save_tables(tables, prefix, tables_dir=TABLES_DIR):
    """Save each DataFrame of ``tables`` as ``<prefix>_<name>.csv``.

    Args:
        tables: dict name -> DataFrame.
        prefix: file name prefix.
        tables_dir: output folder (created if missing).
    """
    tables_dir.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(tables_dir / ("%s_%s.csv" % (prefix, name)))


def show(title, df):
    """Print a titled, indented, rounded table.

    Args:
        title: heading text.
        df: DataFrame to print.
    """
    print("\n  --- %s ---" % title)
    print("  " + df.round(4).to_string().replace("\n", "\n  "))
