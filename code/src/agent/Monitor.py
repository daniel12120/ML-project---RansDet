"""RANSDET real-time file monitor + trained ML model (command-line entry point).

Watches a folder (and all its subfolders). When a file changes it:
  1. compares the current file with the last healthy copy of it (baseline snapshot)
  2. extracts features with the same code used in training (predict.classify)
  3. feeds them to the trained model (results/models/ransdet_model.joblib) and prints the result
  4. (optional, --s3-backup) uploads every healthy version to S3.

No hard-coded classification rules: the decision comes from the model (predict_proba >= threshold).
The model file is not stored in git: train it first with  python -m src.ml.train_model

Run:
    python -m src.agent.Monitor "path/to/folder"
    python -m src.agent.Monitor                      # asks for the folder
    python -m src.agent.Monitor FOLDER --brief       # show only the key features
    python -m src.agent.Monitor FOLDER --auto-restore --burst-count 3 --burst-window 10 --contain

  --auto-restore  the encrypted file goes to quarantine and the healthy baseline is put back
  --burst-*       alert when N or more files are predicted SUSPICIOUS within T seconds
  --contain       on a burst alert, find the process holding files in the folder and SUSPEND it
  --s3-backup     upload every healthy version to S3 in the background (src/core/s3_backup.py):
                    NORMAL -> VERIFIED backup, new file with no baseline -> UNVERIFIED backup,
                    SUSPICIOUS -> never uploaded.
                    --s3-user sets the backup owner (default: device ID)
  --s3-bucket / --s3-region  override RANSDET_S3_BUCKET / AWS_REGION (credentials: aws configure)
All logs go to logs/ (see src/core/ransdet_log.py).

Baselines are stored outside the watched folder (monitor_data/<folder-id>/)
so the program never watches its own files.

Modules: engine.py (pipeline), baseline_store.py, s3_service.py, recovery.py, burst.py,
contain.py, handler.py (watchdog events), utils.py.
"""
import argparse
import hashlib
import sys
import threading
import time
from pathlib import Path

from watchdog.observers import Observer

from src.agent.engine import RansdetMonitor
from src.agent.handler import Handler
from src.config import path
from src.core import predict


def build_parser() -> argparse.ArgumentParser:
    """Create the command-line parser (flags are documented in the module docstring)."""
    ap = argparse.ArgumentParser(description="RANSDET real-time monitor (uses the trained model)")
    ap.add_argument('folder', nargs='?', help='folder to monitor (recursive)')
    ap.add_argument('--data-dir',
                    help='where baselines are stored (default: monitor_data/<id> in the project)')
    ap.add_argument('--model', default=str(predict.MODEL_PATH))
    ap.add_argument('--debounce', type=float, default=1.0,
                    help='seconds of quiet before classifying')
    ap.add_argument('--max-size', type=float, default=200, help='skip files larger than N MB')
    ap.add_argument('--brief', action='store_true', help='show only key features')
    ap.add_argument('--auto-restore', action='store_true',
                    help='restore the clean baseline when a file is predicted ENCRYPTED '
                         '(encrypted copy -> quarantine)')
    ap.add_argument('--burst-count', type=int, default=3,
                    help='alert when N+ files are predicted SUSPICIOUS ...')
    ap.add_argument('--burst-window', type=float, default=10.0, help='... within T seconds')
    ap.add_argument('--contain', action='store_true',
                    help='on a burst alert, SUSPEND the process holding watched files')
    ap.add_argument('--s3-backup', action='store_true',
                    help='upload every healthy version to S3 in the background')
    ap.add_argument('--s3-user', default=None,
                    help="owner id stored with the S3 backups (default: this device's ID)")
    ap.add_argument('--s3-bucket', default=None,
                    help='S3 bucket name (overrides RANSDET_S3_BUCKET)')
    ap.add_argument('--s3-region', default=None, help='AWS region (overrides AWS_REGION)')
    return ap


def resolve_folder(arg_folder) -> Path:
    """Return the folder to watch (asks the user if none was given).

    Raises:
        SystemExit: if the folder does not exist.
    """
    folder = arg_folder or input("Folder to monitor: ").strip().strip('"')
    folder = Path(folder).expanduser().resolve()
    if not folder.is_dir():
        sys.exit("Folder not found: %s" % folder)
    return folder


def resolve_data_dir(arg_data_dir, folder: Path) -> Path:
    """Return (and create) the folder that holds this watched folder's baselines.

    The default name has a hash of the full path so two folders called "docs" in different
    places never share baselines.
    """
    if arg_data_dir:
        data_dir = Path(arg_data_dir)
    else:
        folder_id = hashlib.sha1(str(folder).lower().encode()).hexdigest()[:8]
        data_dir = path("monitor_data_dir") / ("%s_%s" % (folder.name, folder_id))
    data_dir.mkdir(parents=True, exist_ok=True)
    return data_dir


def start_s3_or_exit(mon: RansdetMonitor, args):
    """Start S3 backup and print its settings.

    Raises:
        SystemExit: with a clear message if the settings, credentials or bucket are wrong.
    """
    try:
        owner = args.s3_user
        if not owner:
            from src.core import s3_backup
            owner = s3_backup.device_id()
        cfg = mon.start_s3(owner, bucket=args.s3_bucket, region=args.s3_region)
    except Exception as e:
        sys.exit("S3 backup not started: %s" % e)
    print("S3 backup  : ON  bucket=%s  region=%s  lock=%s %d day(s)  user=%s"
          % (cfg['bucket'], cfg['region'], cfg['mode'], cfg['days'], owner))


def print_banner(args, folder: Path, data_dir: Path):
    """Print the start-up summary."""
    print("-" * 72)
    print("RANSDET Ransomware Detection Monitor")
    print("Monitoring : %s  (including subfolders)" % folder)
    print("Data       : %s" % data_dir)
    print("Options    : auto-restore=%s  burst=%d files/%.0fs  contain=%s"
          % (args.auto_restore, args.burst_count, args.burst_window, args.contain))


def run_until_interrupted(mon: RansdetMonitor, folder: Path):
    """Start the worker and the file watcher; block until Ctrl+C, then shut down cleanly."""
    threading.Thread(target=mon.worker, daemon=True).start()
    observer = Observer()
    observer.schedule(Handler(mon), path=str(folder), recursive=True)
    observer.start()
    print("Monitor is running... Press Ctrl + C to stop.\n")
    try:
        while observer.is_alive():
            time.sleep(1)
    except KeyboardInterrupt:
        print("\nStopping monitor...")
    observer.stop()
    observer.join()
    with mon.cv:
        mon.stop_flag = True
        mon.cv.notify()
    if mon.s3.pending():
        print("Note: %d S3 upload(s) were still waiting and were not sent." % mon.s3.pending())
    print("Monitor stopped.")


def main(argv=None):
    """Command-line entry point.

    Args:
        argv: argument list (default: sys.argv[1:]); run.py passes its own list.
    Raises:
        SystemExit: with a clear message if the model, the folder or S3 are not usable.
    """
    args = build_parser().parse_args(argv)
    folder = resolve_folder(args.folder)
    data_dir = resolve_data_dir(args.data_dir, folder)
    try:
        bundle = predict.load_bundle(args.model)
    except (predict.ModelNotFoundError, ValueError) as e:
        sys.exit("[ERROR] %s" % e)
    mon = RansdetMonitor(folder, data_dir, bundle, args.debounce, args.max_size, args.brief,
                         args.auto_restore, args.burst_count, args.burst_window, args.contain)
    print_banner(args, folder, data_dir)
    if args.s3_backup:
        start_s3_or_exit(mon, args)
    print("-" * 72)
    mon.initial_scan()
    run_until_interrupted(mon, folder)


if __name__ == "__main__":
    main()
