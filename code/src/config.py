"""Single place for project settings: paths, random seed, split and model parameters.

All values come from ``config/config.json``. Every other module imports them from here, so
nothing is hard-coded elsewhere and a run can be repeated with the same seed.

Usage:
    from src.config import ROOT, SEED, path
    csv = path("features_csv")
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CONFIG_FILE = ROOT / "config" / "config.json"


def load_config(config_file=CONFIG_FILE):
    """Read the JSON settings file.

    Args:
        config_file: path of the JSON file (default: config/config.json).
    Returns:
        dict with the keys seed, paths, split, model and threshold.
    Raises:
        FileNotFoundError: if the file does not exist.
        KeyError: if a required top-level key is missing.
    """
    with open(config_file, encoding="utf-8") as fh:
        cfg = json.load(fh)
    for key in ("seed", "paths", "split", "model", "threshold"):
        if key not in cfg:
            raise KeyError("config.json is missing the key '%s'" % key)
    return cfg


CONFIG = load_config()
SEED = int(CONFIG["seed"])
SPLIT = CONFIG["split"]
MODEL = CONFIG["model"]
THRESHOLD = CONFIG["threshold"]


def path(name):
    """Return an absolute project path for a name listed under "paths" in config.json.

    Args:
        name: key such as "features_csv" or "models_dir".
    Returns:
        pathlib.Path under the project root (the file or folder may not exist yet).
    """
    return ROOT / CONFIG["paths"][name]
