"""A small tool (no external libraries) to list and download selected parts of NapierOne.

Important:
  * The bucket is public (anonymous): s3://napierone.com in region eu-north-1.
  * We use a path-style URL because the bucket name has dots (virtual-host style fails the TLS
    certificate).
  * Downloads go to an isolated folder inside the project (external/napierone/).
  * No file is ever executed or opened. Extraction is protected against zip-slip.
  * The tool downloads only what you ask for, and shows sizes first (list) before any get.
  * License: Edinburgh Napier University License - attribution required (BibTeX in the dataset
    README).

Usage (from the project root):
    python -m src.tools.napierone_fetch list                  # saves the full list as CSV
    python -m src.tools.napierone_fetch list --match tiny
    python -m src.tools.napierone_fetch get  --match "tiny.*(docx|ransom)" --max-mb 500
    python -m src.tools.napierone_fetch extract               # extracts every downloaded zip
    python -m src.tools.napierone_fetch extract --match "-small\\.zip$"
"""
import argparse
import csv
import re
import sys
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

from src.config import path

BUCKET = 'napierone.com'
REGION = 'eu-north-1'
BASE = 'https://s3.%s.amazonaws.com/%s' % (REGION, BUCKET)
NS = {'s3': 'http://s3.amazonaws.com/doc/2006-03-01/'}
CHUNK = 1 << 20
LIST_PAGE_SIZE = '1000'
LIST_TIMEOUT_S = 60
DOWNLOAD_TIMEOUT_S = 120
MB = 1024 * 1024


def napierone_dirs():
    """Return the (base, raw zip folder, extracted folder, listing CSV) paths from the config."""
    base = path('external_dir') / 'napierone'
    return base, base / 'raw', base / 'extracted', base / 'listing.csv'


def http_get(url, timeout=LIST_TIMEOUT_S):
    """Open a URL with a polite User-Agent.

    Args:
        url: address to fetch.
        timeout: seconds before giving up.
    Returns:
        the open response (use as a context manager).
    """
    request = urllib.request.Request(url, headers={'User-Agent': 'ransdet-napierone-fetch/1.0'})
    return urllib.request.urlopen(request, timeout=timeout)


def parse_listing(xml_bytes):
    """Parse one page of the S3 ListObjectsV2 answer.

    Args:
        xml_bytes: raw XML.
    Returns:
        ([(key, size)], next continuation token or None).
    """
    root = ET.fromstring(xml_bytes)
    rows = [(c.findtext('s3:Key', namespaces=NS), int(c.findtext('s3:Size', namespaces=NS)))
            for c in root.findall('s3:Contents', NS)]
    truncated = (root.findtext('s3:IsTruncated', namespaces=NS) or '').lower() == 'true'
    token = root.findtext('s3:NextContinuationToken', namespaces=NS) if truncated else None
    return rows, token


def list_all(prefix=''):
    """List every key under a prefix, following the continuation tokens.

    Args:
        prefix: key prefix ('' = whole bucket).
    Returns:
        list of (key, size in bytes).
    """
    rows, token = [], None
    while True:
        query = {'list-type': '2', 'max-keys': LIST_PAGE_SIZE}
        if prefix:
            query['prefix'] = prefix
        if token:
            query['continuation-token'] = token
        with http_get(BASE + '/?' + urllib.parse.urlencode(query)) as response:
            page, token = parse_listing(response.read())
        rows += page
        print('  ... %d keys' % len(rows), file=sys.stderr)
        if not token:
            return rows


def human(n):
    """Format a byte count with a unit (KB, MB ...)."""
    for unit in ('B', 'KB', 'MB', 'GB', 'TB'):
        if n < 1024 or unit == 'TB':
            return '%.1f %s' % (n, unit)
        n /= 1024.0


def cmd_list(args):
    """`list`: save the key listing as CSV and print the keys matching --match."""
    base, _raw, _out, listing = napierone_dirs()
    base.mkdir(parents=True, exist_ok=True)
    rows = list_all(args.prefix)
    with open(listing, 'w', newline='', encoding='utf-8') as handle:
        writer = csv.writer(handle)
        writer.writerow(['key', 'size_bytes'])
        writer.writerows(rows)
    print('Saved %d keys -> %s' % (len(rows), listing))
    pattern = re.compile(args.match or r'tiny', re.I)
    shown = [(k, s) for k, s in rows if pattern.search(k)]
    print('\nMatching /%s/ : %d file(s)' % (pattern.pattern, len(shown)))
    for key, size in shown:
        print('  %10s  %s' % (human(size), key))
    print('\nTotal shown: %s' % human(sum(s for _, s in shown)))


def download(key, size, dest):
    """Download one key to `dest` through a .part file.

    Args:
        key: S3 key.
        size: expected size in bytes.
        dest: final path.
    Raises:
        SystemExit: if the downloaded size differs from the listing.
    """
    part = dest.with_suffix(dest.suffix + '.part')    # a crash never leaves a half file as final
    with http_get(BASE + '/' + urllib.parse.quote(key), DOWNLOAD_TIMEOUT_S) as response, \
            open(part, 'wb') as handle:
        while True:
            chunk = response.read(CHUNK)
            if not chunk:
                break
            handle.write(chunk)
    if part.stat().st_size != size:
        raise SystemExit('Wrong size after download: %s' % key)
    part.replace(dest)


def cmd_get(args):
    """`get`: download every listed key matching --match (guarded by --max-mb)."""
    _base, raw, _out, listing = napierone_dirs()
    if not listing.exists():
        raise SystemExit('Run list first.')
    pattern = re.compile(args.match, re.I)
    with open(listing, encoding='utf-8') as handle:
        rows = [(r['key'], int(r['size_bytes'])) for r in csv.DictReader(handle)]
    todo = [(k, s) for k, s in rows if pattern.search(k) and not k.endswith('/')]
    total = sum(s for _, s in todo)
    print('Downloading %d file(s), total %s' % (len(todo), human(total)))
    if total > args.max_mb * MB:
        raise SystemExit('Size is larger than --max-mb %d. Narrow --match or raise the limit on '
                         'purpose.' % args.max_mb)
    raw.mkdir(parents=True, exist_ok=True)
    for key, size in todo:
        dest = raw / key.replace('/', '__')
        if dest.exists() and dest.stat().st_size == size:
            print('  skip (exists): %s' % key)
            continue
        print('  get %-10s %s' % (human(size), key))
        download(key, size, dest)
    print('Done. Files are in %s' % raw)


def safe_extract(zip_path: Path, dest: Path):
    """Extract a zip without ever writing outside `dest` (zip-slip protection).

    Args:
        zip_path: archive.
        dest: target folder (created).
    Returns:
        number of files written.
    Raises:
        zipfile.BadZipFile: if the archive is damaged.
    """
    dest.mkdir(parents=True, exist_ok=True)
    base = dest.resolve()
    count = 0
    with zipfile.ZipFile(zip_path) as archive:
        for info in archive.infolist():
            target = (dest / info.filename).resolve()
            if base not in target.parents and target != base:
                print('  [WARN] skipped a dangerous path (zip-slip): %s' % info.filename)
                continue
            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(info) as source, open(target, 'wb') as handle:
                handle.write(source.read())
            count += 1
    return count


def cmd_extract(args):
    """`extract`: extract the downloaded zips (optionally only those matching --match)."""
    _base, raw, out, _listing = napierone_dirs()
    pattern = re.compile(args.match, re.I) if args.match else None
    zips = [z for z in sorted(raw.glob('*.zip')) if not pattern or pattern.search(z.name)]
    if not zips:
        raise SystemExit('No matching zip in %s' % raw)
    for zip_path in zips:
        folder = out / zip_path.stem
        print('  extract %s -> %s' % (zip_path.name, folder))
        try:
            print('    %d file(s)' % safe_extract(zip_path, folder))
        except zipfile.BadZipFile:
            print('    [FAILED] damaged zip or not a zip')


def main():
    """Parse the sub-command and run it."""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='cmd', required=True)
    p_list = sub.add_parser('list')
    p_list.add_argument('--prefix', default='')
    p_list.add_argument('--match', default=None, help='regex for display only (default: tiny)')
    p_list.set_defaults(fn=cmd_list)
    p_get = sub.add_parser('get')
    p_get.add_argument('--match', required=True, help='regex on the key name')
    p_get.add_argument('--max-mb', type=int, default=500)
    p_get.set_defaults(fn=cmd_get)
    p_extract = sub.add_parser('extract')
    p_extract.add_argument('--match', default=None, help='regex on the zip file name')
    p_extract.set_defaults(fn=cmd_extract)
    args = parser.parse_args()
    args.fn(args)


if __name__ == '__main__':
    main()
