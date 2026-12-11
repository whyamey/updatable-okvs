"""Build a timestamped event trace from the flattened Enron data set.

Input: the directory written by parse_enron.py (files 1..N, each one email,
and keyword_file_map.json). Each email becomes an insert at its Date header,
owned by its mailbox (X-Origin). Emails in a deleted-items folder (X-Folder)
are also deleted later: Enron records no deletion times, so the delay is a
model (--delete-delay).

Output (tab-separated, sorted by time; the format of `--trace` in
mkse::workload):
    t  op  doc  owner  len  added  removed
with t in Unix seconds, op ins or del, `added` the comma-separated keywords of
an insert.

    python3 enron_trace.py DATA_DIR OUT.tsv [--delete-delay exp:7d|fixed:30d|none] [--seed 1]
"""

import argparse
import email.utils
import json
import os
import random
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone

# Enron mail is dated 1998-2002; a few messages carry impossible dates
T_MIN = datetime(1998, 1, 1, tzinfo=timezone.utc).timestamp()
T_MAX = datetime(2003, 1, 1, tzinfo=timezone.utc).timestamp()


def headers(path, limit=16384):
    """The header fields of an email (until the first blank line)."""
    h = {}
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        text = f.read(limit)
    last = None
    for line in text.split("\n"):
        if line.strip() == "":
            break
        if line[:1] in (" ", "\t") and last:
            h[last] += " " + line.strip()
            continue
        k, sep, v = line.partition(":")
        if sep:
            last = k.strip().lower()
            h.setdefault(last, v.strip())
    return h


def parse_delay(spec):
    """'exp:7d' (exponential, mean 7 days), 'fixed:30d', or 'none'."""
    if spec == "none":
        return None
    kind, _, amount = spec.partition(":")
    unit = {"s": 1, "m": 60, "h": 3600, "d": 86400}[amount[-1]]
    secs = float(amount[:-1]) * unit
    if kind == "exp":
        return lambda rng: rng.expovariate(1.0 / secs)
    if kind == "fixed":
        return lambda rng: secs
    raise ValueError(f"--delete-delay {spec}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data_dir")
    ap.add_argument("out")
    ap.add_argument("--delete-delay", default="exp:7d")
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    rng = random.Random(a.seed)
    delay = parse_delay(a.delete_delay)

    with open(os.path.join(a.data_dir, "keyword_file_map.json")) as f:
        kmap = json.load(f)
    doc_kw = defaultdict(list)
    for w, ids in kmap.items():
        for i in ids:
            doc_kw[int(i)].append(w)
    del kmap

    owners = {}
    events = []
    skipped = Counter()
    deleted = 0
    for doc in sorted(doc_kw):
        path = os.path.join(a.data_dir, str(doc))
        try:
            h = headers(path)
            size = os.path.getsize(path)
        except OSError:
            skipped["missing file"] += 1
            continue
        try:
            t = email.utils.parsedate_to_datetime(h["date"]).timestamp()
        except (KeyError, TypeError, ValueError):
            skipped["no date"] += 1
            continue
        if not (T_MIN <= t < T_MAX):
            skipped["date outside 1998-2002"] += 1
            continue
        origin = h.get("x-origin", "").strip().lower() or "unknown"
        owner = owners.setdefault(origin, len(owners))
        kws = sorted(doc_kw[doc])
        events.append((int(t), 0, doc, owner, size, ",".join(kws)))
        folder = h.get("x-folder", "").lower().replace("_", " ")
        if delay is not None and "deleted items" in folder:
            events.append((int(t + delay(rng)), 1, doc, owner, size, ""))
            deleted += 1

    events.sort(key=lambda e: (e[0], e[1], e[2]))
    with open(a.out, "w") as f:
        f.write(f"# enron trace from {a.data_dir}; delete delay {a.delete_delay}; seed {a.seed}\n")
        f.write("# t\top\tdoc\towner\tlen\tadded\tremoved\n")
        for t, op, doc, owner, size, kws in events:
            f.write(f"{t}\t{'ins' if op == 0 else 'del'}\t{doc}\t{owner}\t{size}\t{kws}\t\n")
    ins = sum(1 for e in events if e[1] == 0)
    print(f"{a.out}: {ins} inserts, {deleted} deletes, {len(owners)} owners; skipped {dict(skipped)}", file=sys.stderr)


if __name__ == "__main__":
    main()
