"""The easy way to get a file back from S3.

Run:  python -m src.core.restore   (or option 2 of  python run.py)
It shows all your backups, you type a number, and the file is downloaded
(with its real name) into the recovery folder.
"""
import os
import re
import sys

from botocore.exceptions import BotoCoreError, ClientError

from src.core import ransdet_log, s3_backup

# One successful upload in logs/s3_backup.log (written by the Monitor or by s3_backup.py)
_DETAILS = re.compile(r"^key=(.+) version=(\S+) verified=(\w+)$")
_LOG_COLUMNS = 6                        # see ransdet_log.format_line
_OK_RESULTS = ("OK", "SUCCESS")


def list_backups():
    """List all successful uploads recorded on this PC, oldest first.

    Returns:
        list of dicts with id, date, key, version_id, verified, name; empty if no log exists.
    Note:
        Read from the local log because the AWS user is not allowed to list versions on S3
        (least privilege: a stolen key cannot enumerate the backups either).
    """
    log = ransdet_log.LOG_DIR / "s3_backup.log"
    if not log.is_file():
        return []
    rows = []
    for line in log.read_text(encoding="utf-8", errors="replace").splitlines():
        parts = line.split(" | ", _LOG_COLUMNS - 1)
        if len(parts) != _LOG_COLUMNS or parts[2] != "S3_BACKUP" or parts[3] not in _OK_RESULTS:
            continue
        match = _DETAILS.match(parts[5].strip())
        if match:
            rows.append({"id": len(rows) + 1, "date": parts[0], "key": match.group(1),
                         "version_id": match.group(2),
                         "verified": match.group(3) in ("VERIFIED", "1"),
                         "name": "%s: %s" % (parts[1], parts[4])})
    return rows


def show_backups():
    """Print the numbered list of backups.

    Returns:
        The rows from list_backups() (empty list when there is nothing to show).
    """
    rows = list_backups()
    if not rows:
        print("No backups yet. Run 'python run.py' and edit a file first.")
        return []
    print("\n  #    Date                 Health       Folder: file")
    print("  " + "-" * 60)
    for row in rows:
        health = "VERIFIED" if row["verified"] else "UNVERIFIED"
        print("  %-4d %-20s %-12s %s" % (row["id"], row["date"], health, row["name"]))
    return rows


def download(row):
    """Download one backup into the recovery folder, checked against its stored SHA-256.

    Args:
        row: one dict from list_backups().
    Returns:
        Path of the restored file.
    Raises:
        BackupError: if S3 cannot be read, credentials are missing, the backup has no
            stored checksum (it could not be verified), or the checksum does not match.
    """
    cfg = s3_backup.load_config()
    s3 = s3_backup.s3_client(cfg)
    try:
        head = s3.head_object(Bucket=cfg["bucket"], Key=row["key"], VersionId=row["version_id"])
    except s3_backup.NoCredentialsError:
        raise s3_backup.BackupError(s3_backup.NO_CREDENTIALS_HELP)
    except (ClientError, BotoCoreError) as e:
        raise s3_backup.BackupError("Cannot read this backup from S3: %s" % e)
    sha = head.get("Metadata", {}).get("sha256")
    if not sha:
        raise s3_backup.BackupError("This backup has no stored checksum, so it cannot be verified")
    return s3_backup.restore_backup(row["key"], row["version_id"], sha, cfg=cfg, s3=s3)


def _open_folder(folder):
    """Open a folder in Windows Explorer (no-op on other systems, where startfile is missing)."""
    if hasattr(os, "startfile"):
        os.startfile(folder)


def main():
    """Interactive loop: list the backups, ask for a number, download it."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")   # so Arabic names print fine
    rows = show_backups()
    if not rows:
        return
    by_id = {r["id"]: r for r in rows}
    while True:
        answer = input("\nType a backup number to download (or press Enter to quit): ").strip()
        if not answer:
            break
        if not answer.isdigit() or int(answer) not in by_id:
            print("Not a valid number, pick one from the list.")
            continue
        try:
            dest = download(by_id[int(answer)])
        except s3_backup.BackupError as e:
            print("Error:", e)
            continue
        print("Done. Saved to:", dest)
        _open_folder(dest.parent)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
