"""Build a timestamped event trace from a Wikipedia revision-history dump.

Input: one or more revision-history XML dump files (.xml, .xml.bz2 or
.xml.gz), e.g. all parts of Simple English Wikipedia's from
dumps.wikimedia.org (one process parses each part; the events are merged and
sorted by time). Only articles (namespace 0) are
used. A page's first revision is an insert of its keywords; every later
revision is an edit carrying the keywords it added and removed (a new version
of the document, even when its keywords did not change, unless
--changes-only). A revision that turns the page into a redirect, or blanks
it, deletes the document; a later normal revision inserts it again. Deleted
pages are not in public dumps, so those are the only deletions. Keywords use
parse_enron's rules (keywords_of_text, without the email header filter) on
the text with wiki markup stripped. Revisions whose text was hidden by
revision deletion are skipped. Owners are contributor ids (0 for anonymous
edits).

Output (tab-separated, sorted by time; the format of `--trace` in
mkse::workload):
    t  op  doc  owner  len  added  removed

    python3 wiki_trace.py OUT.tsv DUMP [DUMP ...] [--sample 0.1] [--max-pages N]
                          [--until 2010-01-01] [--changes-only] [--jobs N]
"""

import argparse
import bz2
import gzip
import hashlib
import multiprocessing
import os
import re
import subprocess
import sys
from datetime import datetime, timezone
from xml.etree.ElementTree import iterparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import parse_enron  # noqa: E402  (keywords_of_text; loads the NLTK word lists)

_LINK = re.compile(r"\[\[(?:[^\[\]|]*\|)?([^\[\]]*)\]\]")
_FILE = re.compile(r"\[\[(?:file|image|category|media):[^\[\]]*\]\]", re.I)
_EXT = re.compile(r"\[(?:https?|ftp)://\S+\s*([^\]]*)\]")
_TEMPLATE = re.compile(r"\{\{[^{}]*\}\}")
_TABLE = re.compile(r"\{\|.*?\|\}", re.S)
_REF = re.compile(r"<ref[^>/]*?/>|<ref[^>]*>.*?</ref>", re.S | re.I)
_COMMENT = re.compile(r"<!--.*?-->", re.S)
_TAG = re.compile(r"<[^>]+>")


def strip_markup(text):
    """Plain text of a wiki page (approximate: templates, tables, references,
    file links and tags removed; links replaced by their label)."""
    text = _COMMENT.sub(" ", text)
    text = _REF.sub(" ", text)
    for _ in range(8):  # nested templates, innermost first
        t2 = _TEMPLATE.sub(" ", text)
        if t2 == text:
            break
        text = t2
    text = _TABLE.sub(" ", text)
    text = _FILE.sub(" ", text)
    text = _LINK.sub(r"\1", text)
    text = _EXT.sub(r"\1", text)
    text = _TAG.sub(" ", text)
    return text.replace("'''", " ").replace("''", " ").replace("==", " ")


def is_removed(text):
    t = text.lstrip().lower()
    return t == "" or t.startswith("#redirect")


def page_events(job):
    """Events of one page: (t, seq, op, doc, owner, len, added, removed)."""
    doc, revs, changes_only = job
    out = []
    prev = None
    for seq, (t, owner, text) in enumerate(revs):
        size = len(text.encode("utf-8", "ignore"))
        if is_removed(text):
            if prev is not None:
                out.append((t, seq, "del", doc, owner, size, "", ""))
                prev = None
            continue
        kws = parse_enron.keywords_of_text(strip_markup(text), email=False)
        if prev is None:
            if kws:
                out.append((t, seq, "ins", doc, owner, size, ",".join(sorted(kws)), ""))
                prev = kws
            continue
        add, rem = kws - prev, prev - kws
        if add or rem or not changes_only:
            out.append((t, seq, "edit", doc, owner, size, ",".join(sorted(add)), ",".join(sorted(rem))))
        prev = kws
    return out


def local(tag):
    return tag.rsplit("}", 1)[-1]


def open_dump(path):
    if path.endswith(".bz2"):
        return bz2.open(path, "rb")
    if path.endswith(".gz"):
        return gzip.open(path, "rb")
    return open(path, "rb")


def pages(path, sample, max_pages, until, changes_only):
    """(doc, [(t, owner, text)], changes_only) for the sampled articles."""
    n = 0
    revs, ns, pid = [], None, None
    rev = {}
    in_contrib = False
    with open_dump(path) as f:
        for event, el in iterparse(f, events=("start", "end")):
            tag = local(el.tag)
            if event == "start":
                if tag == "contributor":
                    in_contrib = True
                continue
            if tag == "ns":
                ns = el.text
            elif tag == "id" and pid is None and not rev and not in_contrib:
                pid = int(el.text)
            elif tag == "timestamp":
                rev["t"] = int(datetime.strptime(el.text, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc).timestamp())
            elif tag == "id" and in_contrib:
                rev["owner"] = int(el.text)
            elif tag == "contributor":
                in_contrib = False
            elif tag == "text":
                # text hidden by revision deletion: not a blanking, skip the revision
                if el.get("deleted") is not None:
                    rev["hidden"] = True
                rev["text"] = el.text or ""
            elif tag == "revision":
                if "t" in rev and not rev.get("hidden") and (until is None or rev["t"] < until):
                    revs.append((rev["t"], rev.get("owner", 0), rev.get("text", "")))
                rev = {}
                el.clear()
            elif tag == "page":
                keep = ns == "0" and pid is not None and revs
                if keep and sample < 1.0:
                    h = int.from_bytes(hashlib.sha256(str(pid).encode()).digest()[:8], "big")
                    keep = h < sample * 2**64
                if keep:
                    revs.sort(key=lambda r: r[0])
                    yield (pid, revs, changes_only)
                    n += 1
                    if max_pages and n >= max_pages:
                        return
                revs, ns, pid, rev = [], None, None, {}
                el.clear()


def parse_part(dump, raw_out, a, until, jobs):
    """Parse one dump file; write its events, unsorted, as
    t, doc, seq, op, owner, len, added, removed. Returns (pages, counts)."""
    counts = {"ins": 0, "edit": 0, "del": 0}
    npages = 0
    with open(raw_out, "w") as tmp, multiprocessing.Pool(jobs) as pool:
        for evs in pool.imap(page_events, pages(dump, a.sample, a.max_pages, until, a.changes_only), chunksize=16):
            npages += 1
            for t, seq, op, doc, owner, size, add, rem in evs:
                counts[op] += 1
                tmp.write(f"{t}\t{doc}\t{seq}\t{op}\t{owner}\t{size}\t{add}\t{rem}\n")
    return npages, counts


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    ap.add_argument("dumps", nargs="+")
    ap.add_argument("--sample", type=float, default=1.0, help="fraction of articles (by a hash of the page id)")
    ap.add_argument("--max-pages", type=int, default=0, help="per dump file")
    ap.add_argument("--until", default=None, help="drop revisions at or after this date (YYYY-MM-DD)")
    ap.add_argument("--changes-only", action="store_true", help="skip revisions that change no keyword")
    ap.add_argument("--jobs", type=int, default=multiprocessing.cpu_count(), help="processes in all")
    ap.add_argument("--part", help=argparse.SUPPRESS)  # internal: parse one dump into this raw file
    a = ap.parse_args()
    until = None
    if a.until:
        until = int(datetime.strptime(a.until, "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp())

    if a.part:
        n, c = parse_part(a.dumps[0], a.part, a, until, max(1, a.jobs))
        print(f"{a.dumps[0]}: {n} pages, {c['ins']} inserts, {c['edit']} edits, {c['del']} deletes", file=sys.stderr)
        return

    # the output comes first (OUT.tsv DUMP ...): refuse what looks like a swap
    if a.out.endswith((".xml", ".bz2", ".gz")):
        sys.exit(f"the first argument is the output trace, got a dump name: {a.out} (usage: wiki_trace.py OUT.tsv DUMP [DUMP ...])")
    missing = [d for d in a.dumps if not os.path.isfile(d)]
    if missing:
        sys.exit(f"dump files not found: {missing} (usage: wiki_trace.py OUT.tsv DUMP [DUMP ...])")
    outdir = os.path.dirname(os.path.abspath(a.out))
    os.makedirs(outdir, exist_ok=True)
    raws = []
    procs = []
    per = max(1, a.jobs // len(a.dumps))
    for i, d in enumerate(a.dumps):
        raw = os.path.join(outdir, f".{os.path.basename(a.out)}.part{i}")
        raws.append(raw)
        cmd = [sys.executable, os.path.abspath(__file__), a.out, d, "--part", raw, "--jobs", str(per), "--sample", str(a.sample),
               "--max-pages", str(a.max_pages)]
        if a.until:
            cmd += ["--until", a.until]
        if a.changes_only:
            cmd.append("--changes-only")
        procs.append(subprocess.Popen(cmd))
    # wait for all parts; if one fails, stop the others
    failed = []
    pending = list(zip(a.dumps, procs))
    while pending:
        for d, p in list(pending):
            rc = p.poll()
            if rc is not None:
                pending.remove((d, p))
                if rc != 0:
                    failed.append(d)
        if failed:
            for _, p in pending:
                p.terminate()
            for _, p in pending:
                p.wait()
            for r in raws:
                if os.path.exists(r):
                    os.unlink(r)
            sys.exit(f"parsing failed for {failed}; stopped the other parts")
        if pending:
            import time
            time.sleep(1)
    # sort by time, then page, then revision order (GNU sort spills to disk)
    sorted_path = os.path.join(outdir, f".{os.path.basename(a.out)}.sorted")
    env = dict(os.environ, LC_ALL="C")
    subprocess.run(["sort", "-t", "\t", "-k1,1n", "-k2,2n", "-k3,3n", "-T", outdir, "-o", sorted_path] + raws, check=True, env=env)
    for r in raws:
        os.unlink(r)
    counts = {"ins": 0, "edit": 0, "del": 0}
    docs = set()
    with open(sorted_path) as fin, open(a.out, "w") as fout:
        fout.write(f"# wikipedia trace from {' '.join(os.path.basename(d) for d in a.dumps)}; sample {a.sample}; until {a.until}; changes-only {a.changes_only}\n")
        fout.write("# t\top\tdoc\towner\tlen\tadded\tremoved\n")
        for line in fin:
            t, doc, _seq, op, owner, size, add, rem = line.rstrip("\n").split("\t")
            counts[op] += 1
            docs.add(doc)
            fout.write(f"{t}\t{op}\t{doc}\t{owner}\t{size}\t{add}\t{rem}\n")
    os.unlink(sorted_path)
    print(f"{a.out}: {len(docs)} pages, {counts['ins']} inserts, {counts['edit']} edits, {counts['del']} deletes", file=sys.stderr)


if __name__ == "__main__":
    main()
