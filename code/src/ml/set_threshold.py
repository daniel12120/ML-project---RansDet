"""Change the threshold stored in the saved model bundle (with a backup).

Only the threshold changes; no retraining.

    python -m src.tools.set_threshold --thr 0.22 --reason "THRESHOLD_DECISION.md 2026-11-16"
"""
import argparse
import datetime
import shutil
from pathlib import Path

import joblib

from src.config import path


def set_threshold(bundle_path, threshold, reason):
    """Write a new threshold into the model bundle, keeping a backup of the old file.

    Args:
        bundle_path: .joblib bundle written by train_model.
        threshold: new decision threshold, strictly between 0 and 1.
        reason: free text stored with the change (audit trail).
    Returns:
        (old threshold, backup file name).
    Raises:
        ValueError: if the threshold is outside (0, 1).
        FileNotFoundError: if the bundle does not exist.
    """
    if not 0.0 < threshold < 1.0:
        raise ValueError('threshold must be between 0 and 1')
    bundle_path = Path(bundle_path)
    if not bundle_path.is_file():
        raise FileNotFoundError('model bundle not found: %s' % bundle_path)
    bundle = joblib.load(bundle_path)
    old = bundle.get('threshold')
    backup = bundle_path.with_name(bundle_path.stem + '.bak_thr%s.joblib' % old)
    if not backup.exists():       # never overwrite the first backup of this threshold
        shutil.copy2(bundle_path, backup)
    bundle['threshold'] = float(threshold)
    bundle['threshold_note'] = '%s -> %s on %s | %s' % (old, threshold, datetime.date.today(),
                                                        reason)
    joblib.dump(bundle, bundle_path)
    check = joblib.load(bundle_path)
    assert check['threshold'] == float(threshold), 'threshold was not saved correctly'
    return old, backup.name


def main():
    """Parse the arguments and update the bundle."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--thr', type=float, required=True)
    parser.add_argument('--reason', default='')
    parser.add_argument('--bundle', default=str(path('model_file')))
    args = parser.parse_args()
    old, backup = set_threshold(args.bundle, args.thr, args.reason)
    print('threshold: %s -> %s | backup: %s' % (old, args.thr, backup))
    print('The model itself is unchanged; only the threshold was updated.')


if __name__ == '__main__':
    main()
