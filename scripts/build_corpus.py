#!/usr/bin/env python3
"""
build_corpus.py — CSE407 Dark Data Lab

Build the authentic White / Grey / Dark corpus from the source archives
staged by fetch_datasets.py.

How the tiers are assigned
--------------------------
Labels come from **archival liveness**, not from age bands and not from the
source dataset. For every host in the corpus we ask the Common Crawl CDX
index whether that host was captured in the newest crawl vintage, and we
combine that with the corpus vintages the host itself appears in:

  White  live today          captured in the newest crawl vintage
  Grey   dormant, not gone   not live today, but captured in a recent vintage
  Dark   abandoned           not live today, last captured in an old vintage

Only the newest vintage is probed, so the liveness probe costs one index
request per host. The grey/dark split uses the corpus vintages, which are
known locally and cost nothing.

The label is therefore *not* a function of file age: a live site contributes
captures from every vintage it appeared in, so old captures sit in the White
tier and recent captures sit in the Dark tier. That matters for two reasons:

  * the classifier cannot shortcut the task by reading the file timestamp,
  * a naive age-threshold policy is wrong in both directions - it deletes
    old captures of live sites and keeps recent captures of abandoned ones.

The naive-ceiling pre-check in results/corpus_actual.json quantifies the
second point before RQ3 runs: it reports how much of the Dark tier a perfect
age-only policy would remove. If that number is near 100%, the time-based
baseline is already optimal and the experiment would be uninformative.

Run on: CT201  |  Reads: /mnt/datastore/real-datasets/, config/corpus_manifest.json
        Writes: /mnt/datastore/{white,grey,dark}/, results/corpus_actual.json
"""
import os
import re
import sys
import gzip
import json
import time
import random
import shutil
import hashlib
import zipfile
import tarfile
import argparse
import datetime
import subprocess
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from lab_config import (
    BASE, WHITE, GREY, DARK, RESULTS, RAW,
    CLASSES, TARGET_CORPUS_GB, CUTOFF_YEARS_A,
)
from crawl_index import LivenessProber, surt_host, host_of

CHUNK = 1 << 20
LOGHUB_TARGET_GB = 2.0
LOG_CHUNK_BYTES = 4 * 1024 * 1024

# Tier byte mix for the Common Crawl portion of the corpus.
TIER_MIX = {"white": 0.25, "grey": 0.30, "dark": 0.35}


# ---------------------------------------------------------------------------
# WARC reading
# ---------------------------------------------------------------------------
WARC_TYPE = re.compile(rb"^WARC-Type:\s*(\S+)", re.M)
WARC_DATE = re.compile(rb"^WARC-Date:\s*(\S+)", re.M)
WARC_URI = re.compile(rb"^WARC-Target-URI:\s*(.+?)\s*$", re.M)
CONTENT_LENGTH = re.compile(rb"^Content-Length:\s*(\d+)", re.M)
HTTP_CT = re.compile(rb"^Content-Type:\s*(.+?)\s*$", re.M | re.I)


def warc_records(path):
    """Yield (ordinal, headers, payload_bytes) for each WARC record.

    `payload_bytes` is the raw record payload; for response records that is
    the HTTP response (headers then body).
    """
    with gzip.open(path, "rb") as f:
        ordinal = 0
        while True:
            line = f.readline()
            if not line:
                break
            if not line.startswith(b"WARC/"):
                continue
            hdr = b""
            while True:
                l = f.readline()
                if not l or l in (b"\r\n", b"\n"):
                    break
                hdr += l
            m = CONTENT_LENGTH.search(hdr)
            clen = int(m.group(1)) if m else 0
            payload = f.read(clen)
            yield ordinal, hdr, payload
            ordinal += 1


def http_body(payload):
    """Split an HTTP response payload into (content_type, body)."""
    sep = payload.find(b"\r\n\r\n")
    if sep < 0:
        sep = payload.find(b"\n\n")
        head, body = (payload[:sep], payload[sep + 2:]) if sep >= 0 else (payload, b"")
    else:
        head, body = payload[:sep], payload[sep + 4:]
    m = HTTP_CT.search(head)
    ct = m.group(1).decode("utf-8", "replace").lower() if m else ""
    return ct, body


def parse_warc_date(raw):
    """'20131204131715' or '2013-12-04T13:17:15Z' -> epoch seconds."""
    raw = raw.strip()
    for fmt in ("%Y%m%d%H%M%S", "%Y-%m-%dT%H:%M:%SZ", "%Y-%m-%dT%H:%M:%S",
                "%Y-%m-%d %H:%M:%S"):
        try:
            return datetime.datetime.strptime(raw, fmt).replace(
                tzinfo=datetime.timezone.utc).timestamp()
        except ValueError:
            continue
    try:
        return datetime.datetime.fromisoformat(raw.replace("Z", "+00:00")).timestamp()
    except Exception:
        return None


def safe_name(url, host):
    """A filesystem-safe, collision-free name for a captured page."""
    h = re.sub(r"[^a-zA-Z0-9._-]", "_", host)[:60]
    digest = hashlib.sha1(url.encode("utf-8", "replace")).hexdigest()[:12]
    return f"{h}_{digest}.html"


# ---------------------------------------------------------------------------
# Pass 1 — index the staged Common Crawl segments
# ---------------------------------------------------------------------------
def scan_segments(segments, work_dir, verbose=True):
    """Index every response record. Returns per-host aggregates."""
    host_pages = defaultdict(int)
    host_bytes = defaultdict(int)
    host_years = defaultdict(set)
    host_vintages = defaultdict(set)
    index_files = {}
    total = 0

    for seg in segments:
        path = seg["path"]
        idx_path = os.path.join(work_dir, seg["id"] + ".idx.jsonl")
        index_files[seg["id"]] = idx_path
        n = 0
        with open(idx_path, "w") as idxf:
            for ordinal, hdr, payload in warc_records(path):
                if b"WARC-Type: response" not in hdr:
                    continue
                uri = WARC_URI.search(hdr)
                if not uri:
                    continue
                url = uri.group(1).decode("utf-8", "replace")
                host = host_of(url)
                if not host:
                    continue
                ct, body = http_body(payload)
                if "html" not in ct:
                    continue
                dt = WARC_DATE.search(hdr)
                ts = parse_warc_date(dt.group(1).decode()) if dt else None
                if ts is None:
                    continue
                idxf.write(json.dumps({
                    "o": ordinal, "u": url, "h": host, "t": ts, "b": len(body),
                }) + "\n")
                host_pages[host] += 1
                host_bytes[host] += len(body)
                host_years[host].add(int(datetime.datetime.fromtimestamp(ts, datetime.timezone.utc).year))
                host_vintages[host].add(seg["collection"])
                n += 1
                total += 1
        if verbose:
            print(f"      indexed {seg['id']}: {n:,} html records", flush=True)

    return host_pages, host_bytes, host_years, host_vintages, index_files


# ---------------------------------------------------------------------------
# Pass 2 — write the selected pages
# ---------------------------------------------------------------------------
def write_pages(segments, index_files, selection, out_dir, verbose=True):
    """Copy the selected pages out of the staged WARC segments."""
    written = 0
    bytes_written = 0
    os.makedirs(out_dir, exist_ok=True)
    manifest_rows = []
    for seg in segments:
        wanted = selection.get(seg["id"])
        if not wanted:
            continue
        by_ordinal = {}
        with open(index_files[seg["id"]]) as f:
            for line in f:
                rec = json.loads(line)
                if rec["o"] in wanted:
                    by_ordinal[rec["o"]] = rec
        if not by_ordinal:
            continue
        for ordinal, hdr, payload in warc_records(seg["path"]):
            rec = by_ordinal.get(ordinal)
            if rec is None:
                continue
            _, body = http_body(payload)
            name = safe_name(rec["u"], rec["h"])
            dest = os.path.join(out_dir, name)
            with open(dest, "wb") as out:
                out.write(body)
            os.utime(dest, (rec["t"], rec["t"]))
            manifest_rows.append((name, rec["u"], rec["h"], rec["t"], len(body)))
            written += 1
            bytes_written += len(body)
        if verbose:
            print(f"      wrote {len(by_ordinal):,} pages from {seg['id']}",
                  flush=True)
    return written, bytes_written, manifest_rows


# ---------------------------------------------------------------------------
# LogHub tier
# ---------------------------------------------------------------------------
LOG_TS_PATTERNS = [
    # HDFS / Hadoop style: 081109 203518
    (re.compile(r"\b(\d{2})(\d{2})(\d{2}) (\d{2})(\d{2})(\d{2})\b"), "ymd"),
    # BGL / HDFS with colons: 081109 20:35:18
    (re.compile(r"\b(\d{2})(\d{2})(\d{2}) (\d{2}):(\d{2}):(\d{2})\b"), "ymd"),
    # BGL date-only: 2005.06.03
    (re.compile(r"\b(\d{4})\.(\d{2})\.(\d{2})\b"), "dateonly"),
    # Apache style: 10/Oct/2000:13:55:36
    (re.compile(r"\b(\d{2})/([A-Za-z]{3})/(\d{4}):(\d{2}):(\d{2}):(\d{2})\b"), "dmy"),
    # syslog style: Thu Jun 09 06:07:04 2005
    (re.compile(r"\b(\d{2}) ([A-Za-z]{3}) (\d{2}):(\d{2}):(\d{2}) (\d{4})\b"), "dmy2"),
    # ISO 8601, with or without fractional seconds
    (re.compile(r"\b(\d{4})-(\d{2})-(\d{2})[T ](\d{2}):(\d{2}):(\d{2})"), "ymd"),
    # US style: 10/12/2000 13:55:36
    (re.compile(r"\b(\d{2})/(\d{2})/(\d{4}) (\d{2}):(\d{2}):(\d{2})\b"), "mdy"),
]

_MONTHS = {m: i + 1 for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun",
     "jul", "aug", "sep", "oct", "nov", "dec"])}


def _ts(y, mo, d, h=0, mi=0, s=0):
    return datetime.datetime(y, mo, d, h, mi, s,
                             tzinfo=datetime.timezone.utc).timestamp()


def log_timestamp(line):
    """Best-effort real timestamp from a log line.

    Returns None when no known format matches, in which case the caller
    falls back to the archive member's mtime (the LogHub publication date).
    """
    for pat, kind in LOG_TS_PATTERNS:
        m = pat.search(line)
        if not m:
            continue
        g = m.groups()
        try:
            if kind == "ymd":
                if len(g[0]) == 2:
                    # Two-digit year: LogHub collections are all 20xx.
                    return _ts(2000 + int(g[0]), int(g[1]), int(g[2]),
                               int(g[3]), int(g[4]), int(g[5]))
                return _ts(int(g[0]), int(g[1]), int(g[2]),
                           int(g[3]), int(g[4]), int(g[5]))
            if kind == "dateonly":
                return _ts(int(g[0]), int(g[1]), int(g[2]))
            if kind == "dmy":
                return _ts(int(g[2]), _MONTHS[g[1].lower()], int(g[0]),
                           int(g[3]), int(g[4]), int(g[5]))
            if kind == "dmy2":
                return _ts(int(g[5]), _MONTHS[g[1].lower()], int(g[0]),
                           int(g[2]), int(g[3]), int(g[4]))
            if kind == "mdy":
                return _ts(int(g[2]), int(g[0]), int(g[1]),
                           int(g[3]), int(g[4]), int(g[5]))
        except (ValueError, KeyError):
            continue
    return None


def extract_loghub(archives, out_dir, target_bytes, verbose=True):
    """Expand LogHub archives into corpus files with real timestamps.

    Stops once `target_bytes` have been written so the tier does not
    overrun the budget it was given.
    """
    """Expand LogHub archives into corpus files with real timestamps."""
    os.makedirs(out_dir, exist_ok=True)
    tmp = out_dir + ".tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp, exist_ok=True)

    rows = []
    written = 0
    total_bytes = 0
    fallback = 0

    for arc in archives:
        if total_bytes >= target_bytes:
            break
        path = arc["path"]
        work = os.path.join(tmp, arc["id"])
        os.makedirs(work, exist_ok=True)
        try:
            if path.endswith(".zip"):
                with zipfile.ZipFile(path) as z:
                    z.extractall(work)
            else:
                with tarfile.open(path, "r:*") as t:
                    try:
                        t.extractall(work, filter="data")
                    except TypeError:
                        t.extractall(work)
        except Exception as e:
            print(f"      WARNING: could not extract {arc['id']}: {e}", flush=True)
            continue

        for root, _dirs, files in os.walk(work):
            for fname in sorted(files):
                src = os.path.join(root, fname)
                try:
                    size = os.path.getsize(src)
                except OSError:
                    continue
                if size == 0:
                    continue
                mtime = os.path.getmtime(src)
                idx = 0
                if total_bytes >= target_bytes:
                    continue
                with open(src, "r", errors="ignore") as f:
                    buf = []
                    buf_bytes = 0
                    chunk_first_ts = None
                    scanned = 0
                    for line in f:
                        if chunk_first_ts is None and scanned < 50:
                            # Some log files begin with a preamble; look at
                            # the first 50 lines for a usable timestamp.
                            chunk_first_ts = log_timestamp(line)
                            scanned += 1
                        buf.append(line)
                        buf_bytes += len(line)
                        if buf_bytes >= LOG_CHUNK_BYTES:
                            ts = (chunk_first_ts if chunk_first_ts is not None
                                  else mtime)
                            if chunk_first_ts is None:
                                fallback += 1
                            name = f"{arc['id']}_{idx:05d}.log"
                            dest = os.path.join(out_dir, name)
                            with open(dest, "w") as out:
                                out.writelines(buf)
                            os.utime(dest, (ts, ts))
                            rows.append((name, "", arc["log_dataset"],
                                         ts, buf_bytes))
                            written += 1
                            total_bytes += buf_bytes
                            idx += 1
                            buf, buf_bytes, chunk_first_ts = [], 0, None
                            if total_bytes >= target_bytes:
                                # Stop cleanly at the tier budget. Checking
                                # this inside the per-line branch would emit
                                # one file per line once the budget is hit.
                                break
                    if buf and total_bytes < target_bytes:
                        ts = (chunk_first_ts if chunk_first_ts is not None
                              else mtime)
                        if chunk_first_ts is None:
                            fallback += 1
                        name = f"{arc['id']}_{idx:05d}.log"
                        dest = os.path.join(out_dir, name)
                        with open(dest, "w") as out:
                            out.writelines(buf)
                        os.utime(dest, (ts, ts))
                        rows.append((name, "", arc["log_dataset"],
                                     ts, buf_bytes))
                        written += 1
                        total_bytes += buf_bytes
        shutil.rmtree(work, ignore_errors=True)
        if verbose:
            print(f"      {arc['id']}: {written:,} files so far, "
                  f"{total_bytes / 1e9:.2f} GB", flush=True)

    shutil.rmtree(tmp, ignore_errors=True)
    return rows, written, total_bytes, fallback


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------
def age_histogram(timestamps):
    hist = defaultdict(int)
    for ts in timestamps:
        hist[datetime.datetime.fromtimestamp(ts, datetime.timezone.utc).year] += 1
    return dict(sorted(hist.items()))


def naive_ceiling(dark_bytes_by_age):
    """Fraction of the dark tier a perfect age-only policy would remove."""
    cutoff = time.time() - 365 * CUTOFF_YEARS_A * 86400
    old = sum(b for ts, b in dark_bytes_by_age.items() if ts < cutoff)
    total = sum(dark_bytes_by_age.values())
    return (old / total if total else 0.0), cutoff


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("target_gb", nargs="?", type=float, default=TARGET_CORPUS_GB)
    ap.add_argument("--manifest",
                    default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                         "..", "config", "corpus_manifest.json"))
    ap.add_argument("--staging-dir", default=None)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--max-probe-hosts", type=int, default=120000,
                    help="upper bound on hosts probed (bounds the build time)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--work-dir", default=None)
    ap.add_argument("--keep-work", action="store_true")
    args = ap.parse_args()

    manifest_path = os.path.abspath(args.manifest)
    staging = args.staging_dir or RAW
    work_dir = args.work_dir or os.path.join(staging, ".build")
    os.makedirs(work_dir, exist_ok=True)
    os.makedirs(RESULTS, exist_ok=True)

    with open(manifest_path) as f:
        manifest = json.load(f)

    liveness_cfg = manifest.get("liveness", {})
    probe_collections = liveness_cfg.get("probe_collections", [])
    newest = liveness_cfg.get("newest_collection")
    recent_collections = set(liveness_cfg.get("recent_collections", []))

    print("=" * 68)
    print("  Building the authentic corpus")
    print("=" * 68)
    print(f"  manifest  : {manifest_path}")
    print(f"  staging   : {staging}")
    print(f"  target    : {args.target_gb} GB")

    # ---- locate the staged archives -------------------------------------
    # The WARC filenames carry the crawl's own timestamps (CC-MAIN-20131204...)
    # rather than the collection id (CC-MAIN-2013-48), so the exact mapping
    # comes from the staged warc.paths.txt written by fetch_datasets.py.
    segments, log_archives = [], []
    for source in manifest["sources"]:
        if source["kind"] == "commoncrawl":
            collection = source["collection"]
            paths_file = os.path.join(staging, f"{collection}.warc.paths.txt")
            staged = {}
            if os.path.exists(paths_file):
                with open(paths_file) as f:
                    for line in f:
                        line = line.strip()
                        if line:
                            staged[os.path.basename(line)] = line
            else:
                print(f"      WARNING: {paths_file} missing — cannot map "
                      f"{collection} to its segments", flush=True)
            found = []
            for fname in sorted(os.listdir(staging)):
                if not fname.endswith(".warc.gz"):
                    continue
                if fname in staged:
                    found.append(fname)
                elif collection.replace("CC-MAIN-", "") in fname:
                    found.append(fname)
            for i, fname in enumerate(found):
                segments.append({
                    "id": f"{source['id']}-{i:02d}",
                    "collection": collection,
                    "path": os.path.join(staging, fname),
                    "source_id": source["id"],
                })
        elif source["kind"] == "zenodo":
            path = os.path.join(staging, source["file"])
            if os.path.exists(path):
                log_archives.append({
                    "id": source["id"],
                    "path": path,
                    "log_dataset": source.get("log_dataset", source["id"]),
                })

    if not segments:
        raise SystemExit(f"No Common Crawl segments staged in {staging}. "
                         f"Run fetch_datasets.py first.")
    print(f"  segments  : {len(segments)} Common Crawl WARC segments")
    print(f"  loghub    : {len(log_archives)} archives")
    print(f"  probing   : {', '.join(probe_collections)}")
    print()

    for d in (WHITE, GREY, DARK):
        # Renaming the old directory is O(1); deleting millions of files in
        # the foreground can take longer than the rest of the build. The
        # stale directory is removed by a detached process.
        if os.path.isdir(d):
            stale = f"{d}.old.{os.getpid()}"
            shutil.rmtree(stale, ignore_errors=True)
            os.rename(d, stale)
            subprocess.Popen(["rm", "-rf", stale],
                             stdout=subprocess.DEVNULL,
                             stderr=subprocess.DEVNULL)
        os.makedirs(d, exist_ok=True)

    # ---- pass 1 ----------------------------------------------------------
    print("[1/5] Indexing staged segments...")
    host_pages, host_bytes, host_years, host_vintages, index_files = \
        scan_segments(segments, work_dir)
    total_pages = sum(host_pages.values())
    total_bytes = sum(host_bytes.values())
    print(f"      {total_pages:,} html pages across {len(host_pages):,} hosts "
          f"({total_bytes / 1e9:.2f} GB uncompressed)")
    print()

    # ---- probe ------------------------------------------------------------
    print("[2/5] Probing archival liveness...")
    cc_budget_gb = max(0.0, args.target_gb - LOGHUB_TARGET_GB)
    # Byte budgets: every accumulator below counts bytes.
    tier_budget = {t: cc_budget_gb * mix * (1 << 30)
                   for t, mix in TIER_MIX.items()}
    print(f"      tier budgets: " +
          ", ".join(f"{t} {v / (1 << 30):.1f} GB"
                    for t, v in tier_budget.items()))

    # Probe the highest-yield hosts first: they contribute the most corpus
    # bytes per probe, which bounds the total number of probes needed. The
    # probe runs in batches so it can stop as soon as every tier budget is
    # met instead of always exhausting the host budget.
    ranked = sorted(host_pages, key=lambda h: (-host_bytes[h], h))
    ranked = ranked[:args.max_probe_hosts]
    host_keys = {h: surt_host(h) for h in ranked}
    print(f"      candidate hosts: {len(ranked):,} "
          f"(probe budget {args.max_probe_hosts:,})")

    cache_path = os.path.join(RESULTS, "liveness_cache.json")
    prober = LivenessProber(probe_collections, cache_path,
                            workers=args.workers, index_dir=staging)

    liveness = {}
    host_tier = {}
    probed = 0
    BATCH = 2000
    for start in range(0, len(ranked), BATCH):
        batch = ranked[start:start + BATCH]
        keys = [host_keys[h] for h in batch if host_keys[h]]
        batch_liveness = prober.probe(keys)
        liveness.update(batch_liveness)
        for h in batch:
            key = host_keys[h]
            if not key or key in prober.failed:
                # Liveness unknown (index block unreadable): the host is
                # excluded from the corpus rather than assumed dark.
                continue
            p = batch_liveness.get(key, {})
            if p.get(newest):
                # Still live today: the site is being crawled now.
                host_tier[h] = "white"
            elif host_vintages[h] & recent_collections:
                # Not live now, but captured recently: dormant, not abandoned.
                host_tier[h] = "grey"
            else:
                # Not live now and last seen long ago: abandoned.
                host_tier[h] = "dark"
        probed += len(batch)
        got = defaultdict(int)
        for h, t in host_tier.items():
            got[t] += host_bytes[h]
        print(f"      probed {probed:,}/{len(ranked):,} hosts | "
              f"white {got['white'] / 1e9:.2f} GB, grey {got['grey'] / 1e9:.2f} GB, "
              f"dark {got['dark'] / 1e9:.2f} GB", flush=True)
        if all(got[t] >= tier_budget[t] for t in CLASSES):
            print("      all tier budgets met — stopping the probe", flush=True)
            break
    prober.close()
    print()

    # ---- assign tiers ------------------------------------------------------
    print("[3/5] Assigning tiers by archival liveness...")
    dist = defaultdict(int)
    for t in host_tier.values():
        dist[t] += 1
    print(f"      white {dist['white']:,} | grey {dist['grey']:,} | "
          f"dark {dist['dark']:,}")
    print()

    # ---- select -----------------------------------------------------------
    print("[4/5] Selecting pages to hit the tier budgets...")
    selection = {t: set() for t in CLASSES}
    for tier in CLASSES:
        members = [h for h in ranked if host_tier.get(h) == tier]
        members.sort(key=lambda h: (-host_bytes[h], h))
        acc = 0
        for h in members:
            selection[tier].add(h)
            acc += host_bytes[h]
            if acc >= tier_budget[tier]:
                break
        print(f"      {tier:<6}: {len(selection[tier]):>7,} hosts  "
              f"{acc / 1e9:6.2f} GB  "
              f"(budget {tier_budget[tier] / (1 << 30):.1f} GB)")

    # One pass over the index files to learn which page ordinals belong to a
    # selected host in each tier.
    host_to_tier = {h: t for t in CLASSES for h in selection[t]}
    want_by_tier_seg = {t: defaultdict(set) for t in CLASSES}
    for seg in segments:
        with open(index_files[seg["id"]]) as f:
            for line in f:
                rec = json.loads(line)
                tier = host_to_tier.get(rec["h"])
                if tier:
                    want_by_tier_seg[tier][seg["id"]].add(rec["o"])

    manifest_rows = []
    tier_stats = {}
    for tier in CLASSES:
        out_dir = {"white": WHITE, "grey": GREY, "dark": DARK}[tier]
        if not selection[tier]:
            tier_stats[tier] = {"files": 0, "bytes": 0}
            continue
        seg_sel = {sid: o for sid, o in want_by_tier_seg[tier].items() if o}
        written, bytes_written, rows = write_pages(
            segments, index_files, seg_sel, out_dir)
        manifest_rows.extend(rows)
        tier_stats[tier] = {"files": written, "bytes": bytes_written}
        print(f"      wrote {tier:<6}: {written:>7,} files  "
              f"{bytes_written / 1e9:6.2f} GB")
    print()

    # ---- LogHub tier ------------------------------------------------------
    print("[5/5] Expanding LogHub archives into the dark tier...")
    rows, n_files, n_bytes, fallback = extract_loghub(
        log_archives, DARK, LOGHUB_TARGET_GB * (1 << 30))
    manifest_rows.extend(rows)
    tier_stats["dark"]["files"] += n_files
    tier_stats["dark"]["bytes"] += n_bytes
    print(f"      loghub: {n_files:,} files  {n_bytes / 1e9:.2f} GB "
          f"({fallback:,} chunks without an embedded timestamp)")
    print()

    # ---- report -----------------------------------------------------------
    cutoff = time.time() - 365 * CUTOFF_YEARS_A * 86400
    tier_ages = {}
    rows_by_tier = {"white": [], "grey": [], "dark": []}
    for name, url, host, ts, size in manifest_rows:
        if name.endswith(".log"):
            rows_by_tier["dark"].append((ts, size))
        else:
            t = host_to_tier.get(host)
            if t:
                rows_by_tier[t].append((ts, size))
    for tier in CLASSES:
        rs = rows_by_tier[tier]
        hist = defaultdict(int)
        old_bytes = 0
        total = 0
        for ts, size in rs:
            yr = datetime.datetime.fromtimestamp(ts, datetime.timezone.utc).year
            hist[yr] += 1
            total += size
            if ts < cutoff:
                old_bytes += size
        tier_ages[tier] = {
            "files": len(rs),
            "bytes": total,
            "year_histogram": dict(sorted(hist.items())),
            "oldest_year": min(hist) if hist else None,
            "newest_year": max(hist) if hist else None,
        }
        tier_ages[tier]["age_only_policy_removes_pct"] = (
            round(100 * old_bytes / total, 2) if total else None)

    dark_ceiling = tier_ages["dark"]["age_only_policy_removes_pct"]

    actual = {
        "built_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "manifest": manifest_path,
        "manifest_sha256": hashlib.sha256(
            open(manifest_path, "rb").read()).hexdigest(),
        "target_gb": args.target_gb,
        "achieved_gb": round(
            sum(tier_stats[t]["bytes"] for t in CLASSES) / (1 << 30), 3),
        "segments_used": len(segments),
        "loghub_archives": len(log_archives),
        "hosts": {
            "indexed": len(host_pages),
            "probed": len(ranked),
            "tier_counts": dict(dist),
        },
        "liveness": {
            "probe_collections": probe_collections,
            "newest_collection": newest,
            "recent_collections": sorted(recent_collections),
            "rule": liveness_cfg.get("rule"),
            "probe_failures": len(prober.failed),
        },
        "tiers": tier_stats,
        "tier_detail": tier_ages,
        "naive_ceiling": {
            "cutoff_years": CUTOFF_YEARS_A,
            "dark_age_only_policy_removes_pct": dark_ceiling,
            "note": ("Fraction of the dark tier that a perfect age-only "
                     "policy would remove. Near 100% means the time-based "
                     "baseline is already optimal and RQ3 is uninformative."),
        },
        "loghub_chunks_without_timestamp": fallback,
    }
    with open(os.path.join(RESULTS, "corpus_actual.json"), "w") as f:
        json.dump(actual, f, indent=2)

    with open(os.path.join(RESULTS, "corpus_files.csv"), "w") as f:
        f.write("filename,url,host,timestamp_epoch,bytes\n")
        for name, url, host, ts, size in manifest_rows:
            f.write(f"{name},{url},{host},{ts},{size}\n")

    if not args.keep_work:
        shutil.rmtree(work_dir, ignore_errors=True)

    print("=" * 68)
    print(f"  achieved : {actual['achieved_gb']} GB of {args.target_gb} GB target")
    for tier in CLASSES:
        d = tier_ages[tier]
        print(f"  {tier:<7}: {d['files']:>8,} files  {d['bytes'] / 1e9:6.2f} GB  "
              f"years {d['oldest_year']}..{d['newest_year']}  "
              f"age-policy removes {d['age_only_policy_removes_pct']}%")
    print(f"  naive ceiling (dark): {dark_ceiling}% removable by an age-only policy")
    print(f"  report  : {RESULTS}/corpus_actual.json")
    print("=" * 68)


if __name__ == "__main__":
    main()
