"""A SAFE, controlled ransomware drill for RANSDET (no real malware).

What it does
  1. Creates its OWN sandbox folder (drill_sandbox/<time>/) and fills it with copies of sample
     files.
  2. Starts src.agent.Monitor on that sandbox only (auto-restore ON, S3 OFF, containment OFF).
  3. Plays an "attacker" that encrypts ONLY the files of that sandbox, at a speed you choose.
     It never takes a folder argument and refuses to touch anything without the sandbox marker
     file.
  4. Measures: time to the first alert, how many files were already encrypted by then,
     how many files were restored, and whether every file ended up byte-identical to the original.

Examples (from the project root, venv active):
    python -m src.tools.safe_drill                       # 40 files, full encryption, 0.3 s apart
    python -m src.tools.safe_drill --files 100 --delay 0.05 --style rename
    python -m src.tools.safe_drill --style partial --fraction 0.25
    python -m src.tools.safe_drill --workers 4
    python -m src.tools.safe_drill --style replay --family LOCKBIT --files 60

--style replay copies original NapierOne files into the sandbox, then swaps each one for the
encrypted file that a real ransomware family produced from it (as stored in NapierOne, e.g.
0101-docx.docx.<hash>) and deletes the original. Only bytes are copied; no ransomware code exists
or runs. Needs the NapierOne Small downloads.

Output: drill_sandbox/<time>/drill_report.txt  (+ the monitor log next to it)
The attacker uses src/features/encryption_simulator.py (AES/ChaCha20 on bytes) - the same code
that built the training data.
"""
import argparse
import csv
import random
import re
import shutil
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

from src.config import ROOT, SEED, path
from src.features import encryption_simulator as sim
from src.tools.common import sha256_file

MARKER = '.ransdet_drill_sandbox'
TYPES = ('.docx', '.xlsx', '.pptx', '.pdf')
MAX_SAMPLE_BYTES = 20 * 2**20
REPLAY_MIN_SEQ = 101       # Small originals only: Tiny ones were used for development
MONITOR_START_TIMEOUT_S = 180
QUIET_SECONDS = 10         # no new restore for this long = the monitor is done
ENCRYPT_RNG_SEED = 1       # fixed so the "attacker" bytes are reproducible
SAMPLE_SHUFFLE_SEED = SEED


def pick_samples(n, src_dirs):
    """Choose n sample documents (repeating if fewer exist).

    Args:
        n: number of files wanted.
        src_dirs: folders searched recursively.
    Returns:
        list of n Paths.
    Raises:
        SystemExit: if no suitable file exists.
    """
    files = []
    for folder in src_dirs:
        folder = Path(folder)
        if folder.is_dir():
            files += [p for p in sorted(folder.rglob('*')) if p.is_file()
                      and p.suffix.lower() in TYPES and p.stat().st_size < MAX_SAMPLE_BYTES]
    if not files:
        sys.exit('No sample docx/xlsx/pptx/pdf files found in: %s' % ', '.join(map(str, src_dirs)))
    random.Random(SAMPLE_SHUFFLE_SEED).shuffle(files)
    return [files[i % len(files)] for i in range(n)]


def replay_pairs(napier, family, n):
    """Find (original, real encrypted) pairs from NapierOne Small, sequence >= 101.

    Args:
        napier: extracted NapierOne folder.
        family: ransomware family name.
        n: maximum number of pairs.
    Returns:
        list of (original Path, encrypted Path).
    Raises:
        SystemExit: if the family folder or all pairs are missing.
    """
    napier = Path(napier)
    folder = napier / ('NapierOne__Data__EXTRA__%s-small' % family.upper())
    if not folder.is_dir():
        sys.exit('Family folder not found: %s (download it with src.tools.napierone_fetch)'
                 % folder)
    encrypted = {}
    for item in folder.iterdir():
        match = re.match(r'^(\d{4}-(?:docx|xlsx|pptx|pdf)\.(?:docx|xlsx|pptx|pdf))\.', item.name,
                         re.I)
        if match and int(match.group(1)[:4]) >= REPLAY_MIN_SEQ:
            encrypted[match.group(1).lower()] = item
    pairs = []
    for ftype in ('DOCX', 'XLSX', 'PPTX', 'PDF'):
        originals = napier / ('NapierOne__Data__%s__%s-small' % (ftype, ftype))
        if originals.is_dir():
            pairs += [(o, encrypted[o.name.lower()]) for o in sorted(originals.iterdir())
                      if o.name.lower() in encrypted]
    if not pairs:
        sys.exit('No original/encrypted pairs found for %s' % family)
    random.Random(SAMPLE_SHUFFLE_SEED).shuffle(pairs)
    return pairs[:n]


def encrypt_bytes(data, style, fraction, rng):
    """Encrypt bytes with the training-data simulator.

    Args:
        data: file bytes.
        style: "partial" for intermittent partial encryption, anything else = full.
        fraction: share of bytes for the partial style.
        rng: random.Random.
    Returns:
        encrypted bytes.
    """
    if style == 'partial':
        return sim.encrypt_partial_inplace(data, fraction=fraction, mode='intermittent',
                                           algo='aes', rng=rng)[0]
    return sim.encrypt_full_aead(data, 'aes', rng)[0]


def attack(sandbox, files, style, fraction, delay, log, replay=None):
    """Encrypt the sandbox files one by one.

    Only paths inside the sandbox, and only while the marker file is present: this is the safety
    guard that keeps the drill from ever touching real documents.

    Args:
        sandbox: sandbox folder.
        files: files inside the sandbox.
        style: full, partial, rename or replay.
        fraction: share encrypted for the partial style.
        delay: seconds between two files.
        log: list that receives (timestamp, file name) per attacked file.
        replay: dict file name -> real encrypted Path (replay style).
    Raises:
        AssertionError: if the sandbox marker is missing or a file lies outside the sandbox.
    """
    assert (sandbox / MARKER).is_file(), 'refusing to run: not a drill sandbox'
    rng = random.Random(ENCRYPT_RNG_SEED)
    for target in files:
        assert sandbox.resolve() in target.resolve().parents, 'file outside the sandbox'
        if style == 'replay':      # real ransomware output: encrypted file appears, original goes
            source = replay[target.name]
            target.with_name(source.name).write_bytes(source.read_bytes())
            target.unlink()
        else:
            out = encrypt_bytes(target.read_bytes(), 'partial' if style == 'partial' else 'full',
                                fraction, rng)
            if style == 'rename':  # write name.ext.locked, then delete the original
                target.with_name(target.name + '.locked').write_bytes(out)
                target.unlink()
            else:                  # overwrite in place
                target.write_bytes(out)
        log.append((time.time(), target.name))
        time.sleep(delay)


def read_csv_rows(csv_path):
    """Read a CSV into dicts; a missing file counts as empty (the monitor may not have written)."""
    try:
        with open(csv_path, newline='', encoding='utf-8') as handle:
            return list(csv.DictReader(handle))
    except OSError:
        return []


def to_epoch(text):
    """Convert an ISO timestamp string to epoch seconds."""
    return datetime.fromisoformat(text).timestamp()


def build_sandbox(args, sandbox):
    """Copy the sample files into the sandbox.

    Args:
        args: parsed arguments.
        sandbox: sandbox folder (created, marker written).
    Returns:
        (dict file name -> sha256 of the original copy, dict file name -> real encrypted path).
    """
    sandbox.mkdir(parents=True)
    (sandbox / MARKER).write_text('RANSDET safe drill sandbox - created by src.tools.safe_drill\n')
    originals, replay = {}, {}
    if args.style == 'replay':
        for original, encrypted in replay_pairs(args.napier, args.family, args.files):
            dst = sandbox / original.name
            shutil.copy2(original, dst)
            originals[dst.name] = sha256_file(dst)
            replay[dst.name] = encrypted
    else:
        for i, source in enumerate(pick_samples(args.files, args.samples)):
            dst = sandbox / ('doc%03d_%s' % (i, source.name))
            shutil.copy2(source, dst)
            originals[dst.name] = sha256_file(dst)
    assert originals, 'sandbox is empty'
    return originals, replay


def start_monitor(args, sandbox, monitor_data, base):
    """Start the monitor on the sandbox and wait until it reports that it is running.

    Args:
        args: parsed arguments.
        sandbox: folder to watch.
        monitor_data: data folder of this run.
        base: run folder (receives monitor_output.txt).
    Returns:
        (process, open log file).
    Raises:
        SystemExit: if the monitor does not start in time.
    """
    cmd = [sys.executable, '-u', '-m', 'src.agent.Monitor', str(sandbox),
           '--data-dir', str(monitor_data), '--brief', '--workers', str(args.workers)]
    if not args.no_restore:
        cmd.append('--auto-restore')
    log_file = open(base / 'monitor_output.txt', 'w', encoding='utf-8')
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                            encoding='utf-8', errors='replace', cwd=str(ROOT))
    ready = threading.Event()

    def pump():
        """Copy the monitor output to the log and flag when it is running."""
        for line in proc.stdout:
            log_file.write(line)
            log_file.flush()
            if 'Monitor is running' in line:
                ready.set()
    threading.Thread(target=pump, daemon=True).start()
    if not ready.wait(MONITOR_START_TIMEOUT_S):
        proc.kill()
        sys.exit('Monitor did not start within %d s - see %s'
                 % (MONITOR_START_TIMEOUT_S, base / 'monitor_output.txt'))
    return proc, log_file


def wait_for_restores(monitor_data, t_end, settle, no_restore):
    """Wait until restores stop arriving (or the settle time ends).

    Args:
        monitor_data: monitor data folder with actions.csv.
        t_end: time the attack finished.
        settle: maximum wait in seconds.
        no_restore: detect-only run (wait only briefly).
    """
    deadline = time.time() + settle
    last, stable_since = -1, time.time()
    while time.time() < deadline:
        done = sum(1 for r in read_csv_rows(monitor_data / 'actions.csv')
                   if r['action'] == 'RESTORE' and r['result'] == 'OK')
        if done != last:
            last, stable_since = done, time.time()
        if no_restore and time.time() - t_end > QUIET_SECONDS:
            break
        if time.time() - stable_since > QUIET_SECONDS and time.time() - t_end > QUIET_SECONDS:
            break
        time.sleep(1)


def final_state(sandbox, originals):
    """Count the files that are byte-identical to their original after the drill.

    Args:
        sandbox: sandbox folder.
        originals: dict file name -> original sha256.
    Returns:
        (identical count, not identical count).
    """
    present = {p.name: p for p in sandbox.iterdir() if p.is_file() and p.name != MARKER}
    ok = sum(1 for name, digest in originals.items()
             if name in present and sha256_file(present[name]) == digest)
    return ok, len(originals) - ok


def write_report(args, stamp, base, originals, sandbox, monitor_data, log, t0, t_end):
    """Compute the drill metrics, write drill_report.txt and print it."""
    preds = read_csv_rows(monitor_data / 'predictions.csv')
    acts = read_csv_rows(monitor_data / 'actions.csv')
    suspicious = [to_epoch(r['timestamp']) for r in preds if r['state'] == 'SUSPICIOUS']
    activity = [to_epoch(r['timestamp']) for r in acts if r['action'] == 'ACTIVITY_ALERT']
    burst = [to_epoch(r['timestamp']) for r in acts if r['action'] == 'BURST_ALERT']
    restores = [r for r in acts if r['action'] == 'RESTORE' and r['result'] == 'OK']
    failed = [r for r in acts if r['action'] == 'RESTORE' and r['result'] != 'OK']
    first_alert = min(suspicious + activity) if (suspicious or activity) else None
    encrypted_before = sum(1 for t, _ in log if first_alert is None or t <= first_alert)
    ok, bad = final_state(sandbox, originals)

    def at(values):
        """Seconds after the attack start of the earliest value, or "never"."""
        return 'never' if not values else '+%.1f s' % (min(values) - t0)
    lines = [
        'RANSDET safe drill report  (%s)' % stamp,
        'Style: %s | files: %d | delay: %.2f s | monitor workers: %d | auto-restore: %s'
        % (args.style, len(originals), args.delay, args.workers, not args.no_restore),
        'Attack: first file at +0.0 s, last file at +%.1f s' % (t_end - t0),
        '',
        'First model verdict SUSPICIOUS : %s' % at(suspicious),
        'First ACTIVITY alert (rate)    : %s' % at(activity),
        'First BURST alert (3 verdicts) : %s' % at(burst),
        'SUSPICIOUS verdicts            : %d of %d files' % (len(suspicious), len(originals)),
        'Files already encrypted at the first alert : %s'
        % ('n/a (no alert)' if first_alert is None else '%d' % encrypted_before),
        'Restored by the monitor        : %d (failed: %d)' % (len(restores), len(failed)),
        'Final state                    : %d files identical to the original, %d NOT' % (ok, bad),
        '',
        'Monitor log: %s' % (base / 'monitor_output.txt'),
    ]
    (base / 'drill_report.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('\n' + '\n'.join(lines))


def parse_args():
    """Define and parse the command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--files', type=int, default=40, help='files in the sandbox (default 40)')
    parser.add_argument('--delay', type=float, default=0.3,
                        help='seconds between two encrypted files (default 0.3)')
    parser.add_argument('--style', choices=['full', 'partial', 'rename', 'replay'], default='full',
                        help='full = overwrite in place; partial = intermittent, same size; '
                             'rename = write .locked + delete original')
    parser.add_argument('--family', default='LOCKBIT',
                        help='replay style: ransomware family from NapierOne Small')
    parser.add_argument('--napier', default=str(path('external_dir') / 'napierone' / 'extracted'))
    parser.add_argument('--fraction', type=float, default=0.25,
                        help='partial style: share of bytes encrypted')
    parser.add_argument('--samples', nargs='+', default=[str(path('original_files_dir'))],
                        help='folders with sample documents (copied, never modified)')
    parser.add_argument('--sandbox-root', default=str(ROOT / 'drill_sandbox'),
                        help='folder that receives one sandbox per run')
    parser.add_argument('--workers', type=int, default=2, help='monitor classification workers')
    parser.add_argument('--settle', type=float, default=40.0,
                        help='seconds to wait after the attack for restores')
    parser.add_argument('--no-restore', action='store_true',
                        help='detect only (monitor without --auto-restore)')
    return parser.parse_args()


def main():
    """Run the drill: sandbox, monitor, attack, wait, report."""
    args = parse_args()
    if args.files < 1:
        raise ValueError('--files must be >= 1')
    stamp = datetime.now().strftime('%Y%m%d-%H%M%S')
    base = Path(args.sandbox_root) / stamp
    sandbox, monitor_data = base / 'sandbox', base / 'monitor_data'
    originals, replay = build_sandbox(args, sandbox)
    print('Sandbox: %s (%d files)' % (sandbox, len(originals)))

    proc, log_file = start_monitor(args, sandbox, monitor_data, base)
    time.sleep(2)     # let the watcher register the folder before the first change
    files = sorted(p for p in sandbox.iterdir() if p.is_file() and p.name != MARKER)
    log, t0 = [], time.time()
    print('Attack started: %d files, %s, %.2f s between files ...'
          % (len(files), args.style, args.delay))
    attack(sandbox, files, args.style, args.fraction, args.delay, log, replay)
    t_end = time.time()
    print('Attack finished in %.1f s. Waiting up to %.0f s for the monitor ...'
          % (t_end - t0, args.settle))
    wait_for_restores(monitor_data, t_end, args.settle, args.no_restore)
    proc.terminate()
    try:
        proc.wait(10)
    except subprocess.TimeoutExpired:
        proc.kill()
    log_file.close()
    write_report(args, stamp, base, originals, sandbox, monitor_data, log, t0, t_end)


if __name__ == '__main__':
    main()
