import bz2
import hashlib
from io import BytesIO
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from urllib.error import HTTPError, URLError

import enwiki_trace as trace


def rev(rid, day, text):
    return (f"<revision><id>{rid}</id><timestamp>2020-01-{day:02}T00:00:00Z</timestamp>"
            f"<contributor><id>42</id></contributor>{text}</revision>")


def shard(root, range_id, page, revisions, ns=0):
    name = f"enwiki-2026-12-01-p{range_id}.xml.bz2"
    xml = (f'<mediawiki xmlns="urn:mediawiki"><siteinfo><dbname>enwiki</dbname></siteinfo>'
           f"<page><ns>{ns}</ns><id>{page}</id>{revisions}</page></mediawiki>")
    data = bz2.compress(xml.encode())
    (root / name).write_bytes(data)
    return f"{hashlib.sha256(data).hexdigest()}  {name}\n"


class HistoryTest(unittest.TestCase):
    def test_download_retries_and_reuses_verified_range(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            manifest = shard(root, "1p2", 1, rev(1, 1, "<text>apple</text>"))
            files = trace.groups(manifest)[1][0]
            data = (root / files[0][0]).read_bytes()
            source = trace.BASE + "/2026-12-01/xml/bzip2/"
            job = (source, files, root / "events.tsv")
            replies = [URLError("timeout"), BytesIO(manifest.encode()),
                       BytesIO(b"truncated"), BytesIO(data)]
            with patch.object(trace, "fetch", side_effect=replies) as fetch, patch.object(trace.time, "sleep"):
                self.assertEqual(trace.download(source + "SHA256SUMS"), manifest)
                trace.convert(job)
                trace.convert(job)
                self.assertEqual(fetch.call_count, 4)
                self.assertIn("apple", job[2].read_text())

    def test_missing_snapshot_is_not_retried(self):
        error = HTTPError("url", 404, "not found", {}, None)
        with patch.object(trace, "fetch", side_effect=error) as fetch:
            with self.assertRaises(HTTPError):
                trace.download("url")
            fetch.assert_called_once()

    def test_split_page_and_global_order(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            out = root / "events.tsv"
            # Out-of-order, split, tied, hidden and unchanged revisions.
            manifest = shard(root, "10r30r60", 10,
                             rev(30, 3, "<text>apple orange</text>") +
                             rev(40, 4, '<text deleted="deleted"/>') +
                             rev(50, 5, "<text>#REDIRECT [[Pear]]</text>") +
                             rev(60, 6, "<text>apple</text>"))
            manifest += shard(root, "10r10r20", 10,
                              rev(20, 3, "<text>apple orange</text>") +
                              rev(10, 1, "<text>apple</text>"))
            manifest += shard(root, "8p9", 9, rev(12, 2, "<text>banana</text>"))
            manifest += shard(root, "11p12", 11, rev(11, 2, "<text>talk</text>"), ns=1)
            trace.build(out, root, manifest, jobs=2)
            lines = out.read_text().splitlines()
            self.assertTrue(lines[0].startswith("# enwiki 2026-12-01"))
            events = [line.split("\t") for line in lines[2:]]
            self.assertEqual([(e[1], e[2], e[5]) for e in events], [
                ("ins", "10", "apple"), ("ins", "9", "banana"),
                ("edit", "10", "orange"), ("edit", "10", ""),
                ("del", "10", ""), ("ins", "10", "apple")])
            self.assertTrue(all(e[3] == "42" and len(e) == 7 for e in events))

    def test_reject_wrong_wiki_and_corrupt_parts(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            manifest = shard(root, "1p2", 1, rev(1, 1, "<text>apple</text>"))
            with self.assertRaises(ValueError):
                trace.groups(manifest.replace("enwiki", "simplewiki"))
            with self.assertRaises(ValueError):
                trace.groups(manifest * 2)
            next(root.glob("*.bz2")).write_bytes(b"truncated")
            out = root / "events.tsv"
            with self.assertRaisesRegex(ValueError, "SHA256"):
                trace.build(out, root, manifest, jobs=1)
            self.assertFalse(out.exists())


if __name__ == "__main__":
    unittest.main()
