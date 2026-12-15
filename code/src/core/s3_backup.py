"""RANSDET backup and restore on Amazon S3 (no database).

What it does:
  1. backup_file(): the file must pass the predict.py health check first (NORMAL), then it is
     uploaded to S3 with Object Lock, and we verify the retention was applied to that VersionId.
  2. restore_backup(): downloads the exact recorded VersionId, verifies its SHA-256,
     and puts the file in the recovery folder without overwriting any existing file.

Important: Object Lock protects a stored version from being deleted or changed, but it does
not say whether the content is clean. The predict.py health check decides that.

Settings: bucket name, region and lock period have defaults below (DEFAULT_*).
To change them without editing the code, use environment variables:
  RANSDET_S3_BUCKET          default ransdet-backup-firsttry   (Monitor: --s3-bucket)
  AWS_REGION                 default eu-north-1 (Stockholm)    (Monitor: --s3-region)
  RANSDET_RETENTION_DAYS     default 1
  RANSDET_LOCK_MODE          GOVERNANCE (default) or COMPLIANCE
  RANSDET_RECOVERY_DIR       default: recovery_dir from config/config.json
AWS credentials come from the AWS profile (aws configure) or an IAM role, never from the code.
Logs: uploads -> logs/s3_backup.log, restores -> logs/restore.log (see ransdet_log.py).

Examples:
  python -m src.core.s3_backup backup --user u1 --file "report.pdf" \
      --baseline "version_store/original_versions/report.pdf"
  python -m src.core.s3_backup restore \
      --key "backups/u1/2026-12-20_14-30-05/docs/report.pdf" --version "xyz123"

S3 layout: backups/<owner>/<backup date_time>/<subfolders>/<real file name>  (no hashes)
"""
import argparse
import base64
import hashlib
import json
import os
import platform
import re
import secrets
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import quote

import boto3
from botocore.exceptions import BotoCoreError, ClientError, NoCredentialsError

from src.config import path
from src.core import ransdet_log

MAX_FILE_SIZE = 500 * 1024 * 1024      # 500 MB limit (a single put_object call)
STABLE_WAIT_SEC = 2                     # the file must stay unchanged this long before it is read
LOCK_MODES = ("GOVERNANCE", "COMPLIANCE")
MAX_RETENTION_DAYS = 3650

# Default bucket settings (override with the environment variables listed above)
DEFAULT_BUCKET = "ransdet-backup-firsttry"     # bucket name
DEFAULT_REGION = "eu-north-1"                  # Europe (Stockholm)
DEFAULT_RETENTION_DAYS = 1                     # lock period in days (1 while testing)

NO_CREDENTIALS_HELP = (
    "AWS credentials not found. Run 'aws configure' (or set AWS_PROFILE / use an IAM role). "
    "Keys are never stored in the project.")


class BackupError(Exception):
    """Any expected failure of a backup, restore or S3 settings check (message is user-ready)."""


# =========================================================
# Settings
# =========================================================

def _read_retention_days() -> int:
    """Read RANSDET_RETENTION_DAYS and validate it.

    Returns:
        Number of days, between 1 and MAX_RETENTION_DAYS.
    Raises:
        BackupError: if the value is not a number or out of range.
    """
    raw = os.environ.get("RANSDET_RETENTION_DAYS", DEFAULT_RETENTION_DAYS)
    try:
        days = int(raw)
    except ValueError:
        raise BackupError("RANSDET_RETENTION_DAYS must be a number")
    if not 1 <= days <= MAX_RETENTION_DAYS:
        raise BackupError("RANSDET_RETENTION_DAYS must be between 1 and %d" % MAX_RETENTION_DAYS)
    return days


def load_config(bucket=None, region=None) -> dict:
    """Build the S3 settings from arguments, environment variables and defaults.

    Args:
        bucket: bucket name; wins over RANSDET_S3_BUCKET (the Monitor passes --s3-bucket).
        region: AWS region; wins over AWS_REGION (the Monitor passes --s3-region).
    Returns:
        dict with bucket, region, mode, days, recovery_dir. It never contains credentials.
    Raises:
        BackupError: on an empty bucket, a bad lock mode or bad retention days.
    """
    bucket = (bucket or os.environ.get("RANSDET_S3_BUCKET", DEFAULT_BUCKET)).strip()
    if not bucket:
        raise BackupError("RANSDET_S3_BUCKET is not set")
    mode = os.environ.get("RANSDET_LOCK_MODE", "GOVERNANCE").upper()
    if mode not in LOCK_MODES:
        raise BackupError("RANSDET_LOCK_MODE must be GOVERNANCE or COMPLIANCE")
    return {
        "bucket": bucket,
        "region": region or os.environ.get("AWS_REGION") or DEFAULT_REGION,
        "mode": mode,
        "days": _read_retention_days(),
        "recovery_dir": Path(os.environ.get("RANSDET_RECOVERY_DIR") or path("recovery_dir")),
    }


def s3_client(cfg):
    """Create the boto3 S3 client for cfg['region'] (credentials come from the AWS profile/role).

    Args:
        cfg: dict from load_config().
    Returns:
        boto3 S3 client. No network call is made yet, so a missing credential shows up later,
        in check_bucket().
    """
    return boto3.client("s3", region_name=cfg["region"])


def check_bucket(s3, cfg):
    """Make sure the bucket has Versioning and Object Lock before any upload.

    Args:
        s3: boto3 S3 client.
        cfg: dict from load_config().
    Raises:
        BackupError: for missing credentials, an unreadable bucket, or a bucket without
            Versioning / Object Lock. Failing here, at start-up, is better than discovering
            during an attack that no backup was ever possible.
    """
    try:
        ver = s3.get_bucket_versioning(Bucket=cfg["bucket"])
        lock = s3.get_object_lock_configuration(Bucket=cfg["bucket"])
    except NoCredentialsError:
        raise BackupError(NO_CREDENTIALS_HELP)
    except ClientError as e:
        raise BackupError("Cannot read bucket settings for '%s': %s (check the bucket name and "
                          "the AWS permissions)" % (cfg["bucket"], e.response["Error"]["Code"]))
    except BotoCoreError as e:
        raise BackupError("Cannot reach S3: %s" % e)
    if ver.get("Status") != "Enabled":
        raise BackupError("Versioning is not enabled on the bucket")
    if lock.get("ObjectLockConfiguration", {}).get("ObjectLockEnabled") != "Enabled":
        raise BackupError("Object Lock is not enabled on the bucket")


def audit_log(owner_id, action, outcome, detail="", file=""):
    """Write one audit line: backups go to logs/s3_backup.log, restores to logs/restore.log.

    Args:
        owner_id: owner of the backup.
        action: 'backup' or 'restore'.
        outcome: success / failed / skipped.
        detail: extra text, cut to 500 characters.
        file: file name.
    """
    kind = "restore" if action == "restore" else "s3_backup"
    ransdet_log.write(kind, "s3_backup.py owner=%s" % owner_id, "S3_" + action.upper(),
                      outcome.upper(), file, str(detail)[:500])


# =========================================================
# Helpers
# =========================================================

def error_text(e) -> str:
    """Return the short AWS error code when there is one, otherwise the message."""
    return e.response["Error"]["Code"] if isinstance(e, ClientError) else str(e)


def wait_until_stable(file_path: Path, wait=STABLE_WAIT_SEC, tries=5):
    """Wait until size and modification time stop changing.

    Args:
        file_path: the file to watch.
        wait: seconds between the two looks.
        tries: how many times to look before giving up.
    Returns:
        The final os.stat_result.
    Raises:
        BackupError: if the file keeps changing. We never read a file mid-write, because the
            backup would be a torn copy that fails its checksum later.
    """
    for _ in range(tries):
        before = file_path.stat()
        time.sleep(wait)
        after = file_path.stat()
        if (before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns):
            return after
    raise BackupError("File is still changing, skipping upload for now")


def safe_part(part: str) -> str:
    """Make one clean piece of an S3 key: letters (Arabic too), digits, space . ( ) - _ ."""
    part = re.sub(r"[^\w .()-]", "_", part).strip(" .")[-100:]
    return part or "file"       # never '' / '.' / '..': they would change the key's folder


def safe_parts(rel_path) -> list:
    """Return the clean pieces of a relative path (the last 10 at most)."""
    return [safe_part(p) for p in Path(rel_path).parts if p not in ("", ".", "..", "/", "\\")][-10:]


def make_key(owner_id: str, rel_path) -> str:
    """Build backups/<owner>/<YYYY-MM-DD_HH-MM-SS>/<subfolders>/<file name>.

    Args:
        owner_id: validated owner id.
        rel_path: path inside the monitored folder; subfolders are kept so two files with the
            same name in different folders do not clash.
    Returns:
        The S3 key. The folder is the backup's local date and time; the file keeps its real name.
    """
    when = datetime.now()
    parts = safe_parts(rel_path) or ["file"]
    return "backups/%s/%s/%s" % (owner_id, when.strftime("%Y-%m-%d_%H-%M-%S"), "/".join(parts))


def key_exists(s3, cfg, key) -> bool:
    """Return True if the key exists in the bucket (404 means no; other errors are raised)."""
    try:
        s3.head_object(Bucket=cfg["bucket"], Key=key)
        return True
    except ClientError as e:
        if e.response["Error"]["Code"] in ("404", "NoSuchKey", "NotFound"):
            return False
        raise


def free_key(s3, cfg, key) -> str:
    """Return a key that is not used yet, adding -2, -3 ... to the name if needed.

    A reused key would hide the older backup as an old version, which makes it hard to find.
    """
    base_key, number = key, 2
    while key_exists(s3, cfg, key):
        stem, dot, ext = base_key.rpartition(".")
        if dot and "/" not in ext:
            key = "%s-%d.%s" % (stem, number, ext)
        else:
            key = "%s-%d" % (base_key, number)
        number += 1
    return key


def _machine_guid() -> str:
    """Return the Windows MachineGuid, or the MAC address number on other systems."""
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\Microsoft\Cryptography",
                            0, winreg.KEY_READ | winreg.KEY_WOW64_64KEY) as key:
            return winreg.QueryValueEx(key, "MachineGuid")[0]
    except (ImportError, OSError):
        import uuid
        return str(uuid.getnode())


def device_id() -> str:
    """Return a fixed ID for this device, used as the owner of its backups.

    Format: computer name + a short hash of the machine GUID, e.g. DESKTOP-AB12_3f9c1e2a7b4d.
    The same device always gets the same ID; copying the project to another device gives a
    different one. Can be overridden with the RANSDET_DEVICE_ID environment variable.
    """
    forced = os.environ.get("RANSDET_DEVICE_ID", "").strip()
    if forced:
        return safe_owner(forced)
    host = re.sub(r"[^A-Za-z0-9-]", "", os.environ.get("COMPUTERNAME") or platform.node())[:30]
    guid_hash = hashlib.sha256(_machine_guid().encode()).hexdigest()[:12]
    return safe_owner("%s_%s" % (host or "device", guid_hash))


def safe_owner(owner_id: str) -> str:
    """Validate an owner id.

    Args:
        owner_id: text that becomes part of the S3 key.
    Returns:
        The same text.
    Raises:
        BackupError: if it is empty, longer than 64, or has characters other than
            letters, digits, - and _ (so it cannot add '/' or '..' to the key).
    """
    if not owner_id or not all(c.isalnum() or c in "-_" for c in owner_id) or len(owner_id) > 64:
        raise BackupError("owner_id may only contain letters, digits, - and _")
    return owner_id


# =========================================================
# 1. Backup
# =========================================================

def upload(s3, cfg, key, data, digest, state, verified, file_name, retain_until) -> str:
    """Upload bytes with Object Lock.

    Args:
        s3, cfg: client and settings.
        key: S3 key. data: the file bytes. digest: their SHA-256 (hex).
        state: health state stored as metadata. verified: 1 or 0.
        file_name: real name for the download header. retain_until: lock end (UTC datetime).
    Returns:
        The VersionId of the new object.
    Raises:
        BackupError: if S3 returned no VersionId (Versioning is off).
    """
    resp = s3.put_object(
        Bucket=cfg["bucket"], Key=key, Body=data,
        ChecksumAlgorithm="SHA256",   # required with Object Lock
        # S3 rejects the upload if the bytes it received do not match this checksum
        ChecksumSHA256=base64.b64encode(bytes.fromhex(digest)).decode(),
        ObjectLockMode=cfg["mode"],
        ObjectLockRetainUntilDate=retain_until,
        Metadata={"sha256": digest, "health": state, "verified": str(verified)},
        # Tells the browser the real file name (works with Arabic names too)
        ContentDisposition="attachment; filename*=UTF-8''%s" % quote(file_name, safe=""),
    )
    if not resp.get("VersionId"):
        raise BackupError("S3 returned no VersionId, check that Versioning is enabled")
    return resp["VersionId"]


def check_upload(s3, cfg, key, version_id, size, digest, retain_until):
    """Make sure this exact version is on S3, complete and locked.

    Raises:
        BackupError: if size, checksum metadata, lock mode or retention date is wrong.
            The lock is checked on the VersionId because Object Lock applies per version.
    """
    head = s3.head_object(Bucket=cfg["bucket"], Key=key, VersionId=version_id)
    if head.get("ContentLength") != size:
        raise BackupError("Size on S3 does not match")
    if head.get("Metadata", {}).get("sha256") != digest:
        raise BackupError("Checksum on S3 does not match")
    if head.get("ObjectLockMode") != cfg["mode"]:
        raise BackupError("Object Lock mode was not applied to the version")
    got_until = head.get("ObjectLockRetainUntilDate")
    if not got_until or got_until < retain_until - timedelta(seconds=5):
        raise BackupError("Retention was not applied correctly to the version")


def _health_state(file_path, baseline, state):
    """Return the given health state, or classify the file with the model when none is given."""
    if state is not None:
        return state
    from src.core import predict  # lazy: loading numpy and the model is slow
    return predict.classify(file_path, baseline, predict.load_bundle())["state"]


def _verified_flag(state, allow_unverified):
    """Map a health state to the verified flag (1 or 0), or None when it must not be uploaded."""
    if state == "NORMAL":
        return 1
    if state == "BASELINE_MISSING" and allow_unverified:
        return 0
    return None


def backup_file(owner_id, file_path, baseline=None, state=None,
                allow_unverified=True, cfg=None, s3=None,
                expected_sha256=None, stable_wait=STABLE_WAIT_SEC,
                rel_path=None, audit=True):
    """Upload a file to S3 with metadata and Object Lock.

    Args:
        owner_id: owner of the backup (validated by safe_owner).
        file_path: the file to upload.
        baseline: trusted copy used for the health check when state is not given.
        state: the verdict the caller already has (otherwise predict.py checks the file here).
            NORMAL -> uploaded verified; BASELINE_MISSING -> unverified if allow_unverified;
            SUSPICIOUS or anything else -> not uploaded.
        allow_unverified: allow files without a baseline.
        cfg, s3: settings and client (created when None).
        expected_sha256: if the content does not match (the copy changed after the check),
            nothing is uploaded.
        stable_wait: seconds to wait for a stable file; 0 when the file is a stable copy.
        rel_path: real path inside the monitored folder (file_path may be a stored copy
            with another name).
        audit: False when the caller writes its own log line (the Monitor does).
    Returns:
        dict with s3_key, version_id, verified.
    Raises:
        BackupError: if anything fails; the message says why.
    """
    owner_id = safe_owner(owner_id)
    cfg = cfg or load_config()
    s3 = s3 or s3_client(cfg)
    source = Path(file_path)
    name = Path(rel_path or source).name

    if not source.is_file():
        raise BackupError("File not found")
    stat = wait_until_stable(source, wait=stable_wait)
    if stat.st_size > MAX_FILE_SIZE:
        raise BackupError("File exceeds the maximum allowed size")

    # Health check: the project's own model decides whether this version is worth keeping.
    state = _health_state(source, baseline, state)
    verified = _verified_flag(state, allow_unverified)
    if verified is None:
        if audit:
            audit_log(owner_id, "backup", "skipped", "health=%s" % state, name)
        raise BackupError("File not backed up: health check state is %s" % state)

    data = source.read_bytes()
    if len(data) != stat.st_size:
        raise BackupError("File changed while being read")
    digest = hashlib.sha256(data).hexdigest()
    if expected_sha256 and digest != expected_sha256:
        raise BackupError("File content changed after the health check, skipping")
    key = free_key(s3, cfg, make_key(owner_id, rel_path or name))
    retain_until = datetime.now(timezone.utc) + timedelta(days=cfg["days"])

    try:
        version_id = upload(s3, cfg, key, data, digest, state, verified, name, retain_until)
        check_upload(s3, cfg, key, version_id, len(data), digest, retain_until)
    except NoCredentialsError:
        raise BackupError(NO_CREDENTIALS_HELP)
    except (ClientError, BotoCoreError, BackupError) as e:
        if audit:
            audit_log(owner_id, "backup", "failed", error_text(e), name)
        raise BackupError("Upload failed: %s" % error_text(e))

    if audit:
        audit_log(owner_id, "backup", "success",
                  "key=%s version=%s verified=%s" % (key, version_id, verified), name)
    return {"s3_key": key, "version_id": version_id, "verified": bool(verified)}


# =========================================================
# 2. Restore
# =========================================================

_OLD_NAME = re.compile(r"^\d{8}T\d{6}\d*Z-[0-9a-f]{16}-(.+)$")


def original_name_from_key(s3_key: str) -> str:
    """Return the real file name from a key.

    New keys end with the name itself; old keys
    (backups/<owner>/<hash>/<timestamp>-<random>-<name>) have a prefix that is removed.
    """
    name = s3_key.rsplit("/", 1)[-1]
    match = _OLD_NAME.match(name)
    return (match.group(1) if match else name) or "restored"


def download_version(s3, cfg, s3_key, version_id, dest) -> str:
    """Download one exact version to dest.

    Args:
        s3, cfg: client and settings.
        s3_key, version_id: the object to read.
        dest: file to write.
    Returns:
        The SHA-256 (hex) of what was written, computed while streaming.
    Raises:
        BackupError: if S3 answers with a different version than requested.
    """
    obj = s3.get_object(Bucket=cfg["bucket"], Key=s3_key, VersionId=version_id)
    if obj.get("VersionId") != version_id:
        raise BackupError("S3 returned a different version than requested")
    digest = hashlib.sha256()
    with open(dest, "wb") as handle:
        for chunk in obj["Body"].iter_chunks(1 << 20):
            handle.write(chunk)
            digest.update(chunk)
    return digest.hexdigest()


def _unused_name(recovery: Path, name: str) -> Path:
    """Return recovery/name, or recovery/<stem>.restored-N<ext> if that already exists."""
    dest = recovery / name
    number = 1
    while dest.exists():
        dest = recovery / ("%s.restored-%d%s" % (Path(name).stem, number, Path(name).suffix))
        number += 1
    return dest


def restore_backup(s3_key, version_id, expected_sha256, cfg=None, s3=None):
    """Download a file from S3 by key and version_id into the recovery folder.

    Args:
        s3_key, version_id: the exact version to restore (never "the latest").
        expected_sha256: checksum stored with the backup; a mismatch aborts the restore.
        cfg, s3: settings and client (created when None).
    Returns:
        Path of the restored file inside the recovery folder. An existing file is never
        overwritten: a suffix is added to the new name.
    Raises:
        BackupError: on a download error or checksum mismatch.
    """
    cfg = cfg or load_config()
    s3 = s3 or s3_client(cfg)
    parts = s3_key.split("/")
    owner = parts[1] if len(parts) > 2 else "-"

    recovery = cfg["recovery_dir"]
    quarantine = recovery / ".quarantine"
    quarantine.mkdir(parents=True, exist_ok=True)
    # Download to a hidden temp file first: a failed or corrupt download must never appear
    # in the recovery folder looking like a good file.
    tmp = quarantine / ("%s.part" % secrets.token_hex(4))
    name = Path(original_name_from_key(s3_key)).name or "restored"

    try:
        digest = download_version(s3, cfg, s3_key, version_id, tmp)
        if expected_sha256 and digest != expected_sha256:
            raise BackupError("Checksum mismatch, restore aborted")
        dest = _unused_name(recovery, name)
        os.replace(tmp, dest)        # atomic on the same drive
        audit_log(owner, "restore", "success",
                  "key=%s version=%s to=%s" % (s3_key, version_id, dest), name)
        return dest
    except NoCredentialsError:
        raise BackupError(NO_CREDENTIALS_HELP)
    except (ClientError, BotoCoreError, BackupError, OSError) as e:
        audit_log(owner, "restore", "failed", error_text(e), name)
        raise BackupError("Restore failed: %s" % error_text(e))
    finally:
        if tmp.exists():
            tmp.unlink()


# =========================================================
# 3. Repairing a local baseline (used by the Monitor)
# =========================================================

def find_latest_backup(s3, cfg, owner_id, rel_path, wanted_sha256=None, max_heads=20):
    """Find the latest backup of one file in this owner's folder on S3.

    Args:
        s3, cfg: client and settings.
        owner_id: owner whose backups are searched.
        rel_path: the same path given to backup_file (e.g. "Part1/report.docx").
        wanted_sha256: if a backup has exactly this content it is preferred (= the same copy
            the local baseline had); otherwise the newest backup is used.
        max_heads: how many of the newest keys are inspected (each costs one request).
    Returns:
        dict with key, version_id, sha256, or None if this file has no backup.
    """
    owner_id = safe_owner(owner_id)
    tail = "/".join(safe_parts(rel_path))
    prefix = "backups/%s/" % owner_id
    found = []
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=cfg["bucket"], Prefix=prefix):
        for obj in page.get("Contents", []):
            # key = backups/<owner>/<date_time>/<subfolders>/<name>: drop the date_time part
            if obj["Key"][len(prefix):].partition("/")[2] == tail:
                found.append(obj)
    found.sort(key=lambda o: o["LastModified"], reverse=True)
    newest = None
    for obj in found[:max_heads]:
        head = s3.head_object(Bucket=cfg["bucket"], Key=obj["Key"])
        sha = head.get("Metadata", {}).get("sha256")
        if not sha or not head.get("VersionId"):
            continue
        item = {"key": obj["Key"], "version_id": head["VersionId"], "sha256": sha}
        if not wanted_sha256 or sha == wanted_sha256:
            return item
        newest = newest or item
    return newest


def fetch_backup(s3, cfg, s3_key, version_id, expected_sha256, dest):
    """Download one exact version to dest (replacing it) after checking its SHA-256.

    Args:
        s3, cfg: client and settings.
        s3_key, version_id: the object to read.
        expected_sha256: checksum the download must have.
        dest: file to replace. It is changed only if the whole download is correct,
            because a half-written baseline would make every later comparison wrong.
    Raises:
        BackupError: on a checksum mismatch or download error.
    """
    dest = Path(dest)
    tmp = dest.with_name(dest.name + ".s3.part")
    try:
        if download_version(s3, cfg, s3_key, version_id, tmp) != expected_sha256:
            raise BackupError("Checksum mismatch on the downloaded copy")
        os.replace(tmp, dest)
    except NoCredentialsError:
        raise BackupError(NO_CREDENTIALS_HELP)
    except (ClientError, BotoCoreError, OSError) as e:
        raise BackupError("Download failed: %s" % error_text(e))
    finally:
        if tmp.exists():
            tmp.unlink()


# =========================================================
# CLI
# =========================================================

def build_parser() -> argparse.ArgumentParser:
    """Create the command-line parser with the backup and restore sub-commands."""
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    backup = sub.add_parser("backup")
    backup.add_argument("--user", required=True)
    backup.add_argument("--file", required=True)
    backup.add_argument("--baseline")
    backup.add_argument("--no-unverified", action="store_true")
    restore = sub.add_parser("restore")
    restore.add_argument("--key", required=True)
    restore.add_argument("--version", required=True)
    restore.add_argument("--sha256")
    return ap


def main(argv=None):
    """Command-line entry point.

    Args:
        argv: argument list (default: sys.argv[1:]).
    Raises:
        SystemExit: with code 1 on a BackupError (message printed).
    """
    args = build_parser().parse_args(argv)
    try:
        cfg = load_config()
        if args.cmd == "backup":
            s3 = s3_client(cfg)
            check_bucket(s3, cfg)
            res = backup_file(args.user, args.file, args.baseline,
                              allow_unverified=not args.no_unverified, cfg=cfg, s3=s3)
            print(json.dumps(res, indent=2, ensure_ascii=False))
        else:
            print("Restored to:", restore_backup(args.key, args.version, args.sha256, cfg=cfg))
    except BackupError as e:
        print("[ERROR]", e)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
