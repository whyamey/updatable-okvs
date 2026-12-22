"""Build a complete chronological article trace from a Wikimedia v2 history export.

Pass OUT.tsv and either --date YYYY-MM-01 for the official enwiki history
or --directory DIR for its bzip2 directory, including SHA256SUMS.
Keep completed page ranges in OUT.tsv.parts until the external sort succeeds.
"""
import argparse
import bz2
from collections import defaultdict
from contextlib import nullcontext
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import hashlib
from http.client import HTTPException
import math
import multiprocessing
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from xml.etree import ElementTree as ET

BASE = "https://dumps.wikimedia.org/other/mediawiki_content_history/enwiki"
NAME = re.compile(r"enwiki-(\d{4}-\d\d-01)-p(\d+)(?:p(\d+)|r(\d+)r(\d+))\.xml\.bz2")

# Pool workers share a single transfer slot, including time spent in
# backoff. Parsing, tokenization and local files never hold the slot.
_transfer = nullcontext()


def _init_worker(transfer):
    global _transfer
    _transfer = transfer


def retry_after(value):
    """Retry-After can be a delay in seconds or an absolute HTTP date."""
    value = value.strip()
    if value.isdigit():
        return int(value)
    try:
        stamp = parsedate_to_datetime(value)
        if stamp.tzinfo is None:
            stamp = stamp.replace(tzinfo=timezone.utc)
        return max(0, math.ceil(stamp.timestamp() - time.time()))
    except (ValueError, TypeError, OverflowError):
        return 0


def groups(manifest):
    """Keep all revision shards for an oversized page in one worker."""
    parts = defaultdict(list)
    dates = set()
    for line in manifest.splitlines():
        if not line.strip():
            continue
        digest, name = line.split()
        name = name.removeprefix("*").removeprefix("./")
        match = NAME.fullmatch(name)
        if not match or not re.fullmatch("[a-f0-9]{64}", digest):
            raise ValueError(f"expected an enwiki bzip2 history manifest, got {name}")
        date, start, end, first, last = match.groups()
        dates.add(date)
        parts[int(start), int(end or start)].append((int(first or 0), int(last or 0), name, digest))
    if len(dates) != 1:
        raise ValueError("need exactly one English Wikipedia snapshot")
    jobs = []
    # Large pages are carved out of ranges, so the filename ranges can
    # overlap. Imported revisions can even have decreasing revision IDs.
    # Use the actual timestamps and IDs in the XML for ordering.
    for _, files in sorted(parts.items()):
        files.sort()
        if len({f[2] for f in files}) != len(files):
            raise ValueError("duplicate shard in manifest")
        jobs.append([(name, digest) for _, _, name, digest in files])
    return dates.pop(), jobs


def fetch(url):
    agent = os.environ.get("ENWIKI_USER_AGENT", "UOKVS-Research/1.0 (English Wikipedia history replay)")
    req = urllib.request.Request(url, headers={"User-Agent": agent})
    return urllib.request.urlopen(req, timeout=180)


class ChecksumError(ValueError):
    pass


def download(url, path=None, expected=None):
    """Read the manifest or stream one verified shard. Retry only failed files."""
    transient = throttled = 0
    while True:
        try:
            with fetch(url) as response:
                if path is None:
                    return response.read().decode("utf8")
                digest = hashlib.sha256()
                with path.open("wb") as output:
                    for block in iter(lambda: response.read(1024 * 1024), b""):
                        digest.update(block)
                        output.write(block)
                if digest.hexdigest() != expected:
                    raise ChecksumError(f"SHA256 mismatch for {path.name}")
                return
        except (urllib.error.URLError, HTTPException, ConnectionError, TimeoutError, ChecksumError) as error:
            retry = 0
            if isinstance(error, urllib.error.HTTPError):
                error.close()
                if error.code not in (408, 429) and error.code < 500:
                    raise
                retry = retry_after((error.headers or {}).get("Retry-After", ""))
            if isinstance(error, urllib.error.HTTPError) and error.code == 429:
                if throttled >= 10:
                    raise
                delay = max(retry, min(900, 60 * 2**throttled))
                throttled += 1
            else:
                if transient >= 4:
                    raise
                delay = max(retry, 5 * 2**transient)
                transient += 1
            print(f"{url}: {error}. Retrying in {delay}s", file=sys.stderr, flush=True)
            time.sleep(delay)


def articles(paths, scratch):
    """Stream revisions, joining split pages. Spill text of the current
    page to disk so sorting imported or out-of-order revisions stays cheap."""
    page_id = None
    index = []
    with tempfile.TemporaryFile(dir=scratch) as spool:
        def revisions():
            for ts, _, offset, length, owner in sorted(index):
                spool.seek(offset)
                yield ts, owner, spool.read(length).decode("utf8")

        for path in paths:
            with bz2.open(path, "rb") as data:
                stack = []
                for event, el in ET.iterparse(data, events=("start", "end")):
                    if event == "start":
                        el.tag = el.tag.rsplit("}", 1)[-1]
                        stack.append(el)
                        continue
                    stack.pop()
                    if el.tag == "dbname" and el.text != "enwiki":
                        raise ValueError(f"wrong wiki {el.text} in {path}")
                    if el.tag == "revision":
                        page = stack[-1]
                        if page.findtext("ns") == "0":
                            doc = int(page.findtext("id"))
                            if doc != page_id:
                                if index:
                                    yield page_id, revisions()
                                index.clear()
                                spool.seek(0)
                                spool.truncate()
                                page_id = doc
                            text = el.find("text")
                            if text is not None and text.get("deleted") is None:
                                body = (text.text or "").encode("utf8")
                                ts = int(datetime.fromisoformat(el.findtext("timestamp").replace("Z", "+00:00")).timestamp())
                                owner = int(el.findtext("contributor/id") or 0)
                                index.append((ts, int(el.findtext("id")), spool.tell(), len(body), owner))
                                spool.write(body)
                        page.remove(el)
                    elif el.tag == "page":
                        stack[-1].remove(el)
        if index:
            yield page_id, revisions()


def convert(job):
    source, files, target = job
    if target.exists():
        return
    import wiki_trace
    with tempfile.TemporaryDirectory(dir=target.parent) as work:
        def paths():
            for name, expected in files:
                if isinstance(source, Path):
                    path = source / name
                    digest = hashlib.sha256()
                    with path.open("rb") as f:
                        for block in iter(lambda: f.read(1024 * 1024), b""):
                            digest.update(block)
                    if digest.hexdigest() != expected:
                        raise ChecksumError(f"SHA256 mismatch for {name}")
                else:
                    path = Path(work) / name
                    with _transfer:
                        download(source + name, path, expected)
                yield path
                if not isinstance(source, Path):
                    path.unlink()

        raw = Path(work) / "events"
        with raw.open("w", encoding="utf8") as output:
            for doc, revisions in articles(paths(), work):
                for t, _, op, d, owner, size, add, rem in wiki_trace.page_events((doc, revisions, False)):
                    output.write(f"{t}\t{op}\t{d}\t{owner}\t{size}\t{add}\t{rem}\n")
        raw.replace(target)


def build(out, source, manifest, jobs, keep=False):
    date, parts = groups(manifest)
    if isinstance(source, str) and not source.endswith(f"/{date}/xml/bzip2/"):
        raise ValueError("date and manifest disagree")
    if out.exists():
        raise FileExistsError(out)
    scratch = out.parent / (out.name + ".parts")
    scratch.mkdir(parents=True, exist_ok=True)
    # The hash pins the exact ordered shard set even after a dump is reissued.
    tasks = [(source, files, scratch / (hashlib.sha256(repr(files).encode()).hexdigest() + ".tsv"))
             for files in parts]
    # Initialize the tokenizer once before forking or spawning workers.
    import wiki_trace  # noqa: F401
    if isinstance(source, str):
        print(f"enwiki {date} one download at a time, {jobs} conversion workers",
              file=sys.stderr, flush=True)
    with multiprocessing.Pool(jobs, initializer=_init_worker,
                              initargs=(multiprocessing.Lock(),)) as pool:
        for i, _ in enumerate(pool.imap_unordered(convert, tasks), 1):
            print(f"enwiki {date} {i}/{len(tasks)} ranges", file=sys.stderr, flush=True)

    # Stable order preserves revision order for equal timestamps within a
    # page. Pipe the inputs to avoid command line and open-file limits.
    dest = scratch / "merged"
    with dest.open("wb") as output:
        sha = hashlib.sha256(manifest.encode()).hexdigest()
        output.write(f"# enwiki {date} mediawiki_content_history SHA256SUMS={sha}\n".encode())
        output.write(b"# t\top\tdoc\towner\tlen\tadded\tremoved\n")
        output.flush()
        with subprocess.Popen(["sort", "-s", "-t", "\t", "-k1,1n", "-k3,3n", "-T", str(scratch)],
                              stdin=subprocess.PIPE, stdout=output, env=dict(os.environ, LC_ALL="C")) as proc:
            for _, _, raw in tasks:
                with raw.open("rb") as f:
                    shutil.copyfileobj(f, proc.stdin, 1024 * 1024)
            proc.stdin.close()
            if proc.wait():
                raise RuntimeError("external sort failed")
    dest.replace(out)
    if not keep:
        for _, _, raw in tasks:
            raw.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--directory", type=Path)
    source.add_argument("--date")
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--keep-parts", action="store_true")
    args = parser.parse_args()
    if args.directory:
        src = args.directory
        manifest = (src / "SHA256SUMS").read_text()
    else:
        if not re.fullmatch(r"\d{4}-\d\d-01", args.date):
            parser.error("expected YYYY-MM-01")
        src = f"{BASE}/{args.date}/xml/bzip2/"
        manifest = download(src + "SHA256SUMS")
    build(args.out, src, manifest, args.jobs, args.keep_parts)


if __name__ == "__main__":
    main()
