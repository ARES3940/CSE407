#!/usr/bin/env python3
"""
fetch_datasets.py — CSE407 Dark Data Lab

Download and verify the authentic source archives named in
config/corpus_manifest.json into the staging directory, from which
build_corpus.py assembles the White / Grey / Dark tiers.

Properties
  resumable   — a partial download continues with an HTTP Range request
  idempotent  — an archive already present with a matching digest is skipped
  verified    — publisher digests are checked where they exist; Common Crawl
                publishes no per-archive digest, so those archives are
                pinned on first fetch (trust-on-first-use) and re-checked on
                every later run
  observable  — progress per file, and a machine-readable
                results/fetch_manifest.json recording every digest

Run on: CT201  |  Reads: config/corpus_manifest.json
        Writes: /mnt/datastore/real-datasets/, results/fetch_manifest.json
"""
import os
import sys
import gzip
import json
import time
import shutil
import hashlib
import argparse
import urllib.error
import urllib.request
import http.client
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from lab_config import RESULTS, RAW

USER_AGENT = "CSE407-dark-data-lab/1.0 (research corpus fetcher)"
CHUNK = 1 << 20
RETRIES = 4
BACKOFF = 5.0


# ---------------------------------------------------------------------------
# Manifest
# ---------------------------------------------------------------------------
def load_manifest(path):
    with open(path) as f:
        m = json.load(f)
    if m.get("manifest_version") != 1:
        raise SystemExit(f"Unsupported manifest_version: {m.get('manifest_version')}")
    return m


def manifest_digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(CHUNK), b""):
            h.update(block)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Download targets
# ---------------------------------------------------------------------------
def http_get(url, headers=None, timeout=60):
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT,
                                               **(headers or {})})
    return urllib.request.urlopen(req, timeout=timeout)


def http_get_retry(url, headers=None, timeout=60):
    """GET with backoff. S3 throttles bursts with 503, which is transient."""
    last = None
    for attempt in range(1, RETRIES + 1):
        try:
            return http_get(url, headers=headers, timeout=timeout)
        except (urllib.error.URLError, urllib.error.HTTPError, OSError,
                http.client.HTTPException, EOFError) as e:
            last = e
            if attempt < RETRIES:
                wait = BACKOFF * (2 ** (attempt - 1))
                print(f"      retry {attempt}/{RETRIES} in {wait:.0f}s "
                      f"({e})", flush=True)
                time.sleep(wait)
    raise last


def fetch_paths_index(source, cache_dir):
    """Download (once) and read the WARC path list for a Common Crawl crawl."""
    collection = source["collection"]
    url = source["paths_index"].format(collection=collection)
    gz_cache = os.path.join(cache_dir, f"{collection}.warc.paths.gz")
    txt_cache = os.path.join(cache_dir, f"{collection}.warc.paths.txt")
    if os.path.exists(txt_cache):
        with open(txt_cache) as f:
            return [l.strip() for l in f if l.strip()]
    with http_get_retry(url, timeout=120) as r:
        raw = r.read()
    paths = [l.strip() for l in
             gzip.decompress(raw).decode("utf-8").splitlines() if l.strip()]
    with open(gz_cache, "wb") as f:
        f.write(raw)
    with open(txt_cache, "w") as f:
        f.write("\n".join(paths))
    return paths


def select_segments(paths, count, mode="spread"):
    """Pick `count` segment paths deterministically from the full list."""
    if not paths:
        return []
    count = min(count, len(paths))
    if mode == "first" or count == 1:
        return paths[:count]
    if count == len(paths):
        return list(paths)
    step = (len(paths) - 1) / (count - 1)
    return [paths[round(i * step)] for i in range(count)]


def resolve_targets(manifest, staging_dir, only=None):
    """Expand the manifest into a flat list of concrete download targets."""
    targets = []
    for source in manifest["sources"]:
        if only and source["id"] not in only:
            continue
        if source["kind"] == "commoncrawl":
            paths = fetch_paths_index(source, staging_dir)
            segments = select_segments(paths,
                                       source.get("segment_count", 1),
                                       source.get("segment_selection", "spread"))
            for seg in segments:
                targets.append({
                    "source_id": source["id"],
                    "kind": source["kind"],
                    "url": source["base_url"].rstrip("/") + "/" + seg.lstrip("/"),
                    "filename": os.path.basename(seg),
                    "bytes": None,
                    "checksum": None,
                    "checksum_kind": source.get("integrity", "pinned-sha256"),
                    "license": source.get("license"),
                    "license_url": source.get("license_url"),
                    "citation": source.get("citation"),
                })
        elif source["kind"] == "zenodo":
            targets.append({
                "source_id": source["id"],
                "kind": source["kind"],
                "url": source["url"],
                "filename": source["file"],
                "bytes": source.get("bytes"),
                "checksum": source.get("checksum"),
                "checksum_kind": source.get("checksum_kind", "md5"),
                "license": source.get("license"),
                "license_url": source.get("license_url"),
                "citation": source.get("citation"),
            })
        else:
            raise SystemExit(f"Unknown source kind: {source['kind']}")
    return targets


# ---------------------------------------------------------------------------
# Integrity
# ---------------------------------------------------------------------------
def digest_file(path, algorithm):
    h = hashlib.new(algorithm)
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def pin_path(path):
    return path + ".sha256"


def verify(target, path):
    """Return (ok, method, expected, actual) for a staged file."""
    kind = target["checksum_kind"]
    if kind in ("md5", "sha256") and target.get("checksum"):
        actual = digest_file(path, kind)
        ok = actual.lower() == target["checksum"].lower()
        return ok, f"publisher-{kind}", target["checksum"], actual

    # No publisher digest: trust-on-first-use pin.
    if kind == "pinned-sha256":
        actual = digest_file(path, "sha256")
        pin = pin_path(path)
        if os.path.exists(pin):
            with open(pin) as f:
                expected = f.read().strip()
            return actual == expected, "pinned-sha256", expected, actual
        with open(pin, "w") as f:
            f.write(actual + "\n")
        return True, "pinned-sha256-new", actual, actual

    return True, "unverified", None, None


# ---------------------------------------------------------------------------
# Download
# ---------------------------------------------------------------------------
def human(n):
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.1f} {unit}"
        n /= 1024


def download(target, staging_dir, force=False, dry_run=False):
    final = os.path.join(staging_dir, target["filename"])
    part = final + ".part"
    result = {
        "source_id": target["source_id"],
        "kind": target["kind"],
        "url": target["url"],
        "filename": target["filename"],
        "bytes": None,
        "verification": None,
        "expected": None,
        "actual": None,
        "status": "pending",
        "error": None,
    }

    if not force and os.path.exists(final):
        ok, method, expected, actual = verify(target, final)
        result.update(bytes=os.path.getsize(final), verification=method,
                      expected=expected, actual=actual)
        if ok:
            result["status"] = "cached"
            return result
        result["status"] = "digest-mismatch"
        result["error"] = "staged copy failed verification; re-downloading"
        os.remove(final)

    if dry_run:
        result["status"] = "would-download"
        return result

    last_error = None
    for attempt in range(1, RETRIES + 1):
        try:
            have = os.path.getsize(part) if os.path.exists(part) else 0
            headers = {"Range": f"bytes={have}-"} if have else {}
            with http_get(target["url"], headers=headers, timeout=120) as r:
                status = r.status
                # Only append when the server honoured the Range request.
                # Anything else means the body starts at byte 0.
                appending = bool(have) and status == 206
                if have and not appending:
                    print(f"      server ignored Range (status {status}) — "
                          f"restarting {target['filename']} from byte 0",
                          flush=True)
                    have = 0
                with open(part, "ab" if appending else "wb") as f:
                    if appending:
                        f.seek(0, os.SEEK_END)
                    written = 0
                    while True:
                        block = r.read(CHUNK)
                        if not block:
                            break
                        f.write(block)
                        written += len(block)
                    f.flush()
                    os.fsync(f.fileno())
            if not os.path.exists(part):
                raise OSError(f"staging file vanished: {part}")
            os.replace(part, final)
            print(f"      {target['filename']}: status {status}, "
                  f"resumed at {have}, wrote {written} bytes", flush=True)
            break
        except (urllib.error.URLError, urllib.error.HTTPError, OSError,
                http.client.HTTPException, EOFError) as e:
            last_error = e
            if attempt < RETRIES:
                wait = BACKOFF * (2 ** (attempt - 1))
                print(f"      retry {attempt}/{RETRIES} in {wait:.0f}s "
                      f"({e})", flush=True)
                time.sleep(wait)
    else:
        result["status"] = "failed"
        result["error"] = str(last_error)
        return result

    ok, method, expected, actual = verify(target, final)
    result.update(bytes=os.path.getsize(final), verification=method,
                  expected=expected, actual=actual)
    result["status"] = "downloaded" if ok else "digest-mismatch"
    if not ok:
        result["error"] = "digest mismatch after download"
    return result


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--manifest",
                    default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                         "..", "config", "corpus_manifest.json"))
    ap.add_argument("--staging-dir", default=None)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--only", nargs="*", default=None,
                    help="fetch only these source ids")
    ap.add_argument("--force", action="store_true",
                    help="re-download even if a verified copy is staged")
    ap.add_argument("--verify-only", action="store_true",
                    help="verify staged archives without downloading")
    ap.add_argument("--dry-run", action="store_true",
                    help="show what would be downloaded and exit")
    ap.add_argument("--list", action="store_true",
                    help="list the sources in the manifest and exit")
    args = ap.parse_args()

    manifest_path = os.path.abspath(args.manifest)
    if not os.path.exists(manifest_path):
        raise SystemExit(f"Manifest not found: {manifest_path}")

    if args.list:
        m = load_manifest(manifest_path)
        print(f"manifest_version {m['manifest_version']}  "
              f"target {m['corpus_target_gb']} GB")
        for s in m["sources"]:
            detail = (s.get("collection") or s.get("file"))
            print(f"  {s['id']:<22} {s['kind']:<12} {detail}")
        return

    staging_dir = args.staging_dir or RAW
    os.makedirs(staging_dir, exist_ok=True)
    os.makedirs(RESULTS, exist_ok=True)

    m = load_manifest(manifest_path)
    print("=" * 68)
    print("  Fetching authentic source datasets")
    print("=" * 68)
    print(f"  manifest : {manifest_path}")
    print(f"  sha256   : {manifest_digest(manifest_path)}")
    print(f"  staging  : {staging_dir}")
    print(f"  target   : {m['corpus_target_gb']} GB")
    print()

    targets = resolve_targets(m, staging_dir, only=args.only)
    if not targets:
        raise SystemExit("No sources selected")

    total_expected = sum(t["bytes"] or 0 for t in targets)
    print(f"  {len(targets)} archives to fetch")
    if total_expected:
        print(f"  known payload: {human(total_expected)}")
    print()

    results = []
    if args.verify_only:
        for t in targets:
            final = os.path.join(staging_dir, t["filename"])
            if not os.path.exists(final):
                results.append({"source_id": t["source_id"],
                                "filename": t["filename"],
                                "status": "missing", "bytes": None,
                                "verification": None, "expected": None,
                                "actual": None, "error": "not staged",
                                "url": t["url"], "kind": t["kind"]})
                print(f"  MISSING  {t['filename']}")
                continue
            ok, method, expected, actual = verify(t, final)
            results.append({"source_id": t["source_id"],
                            "filename": t["filename"],
                            "status": "verified" if ok else "digest-mismatch",
                            "bytes": os.path.getsize(final),
                            "verification": method, "expected": expected,
                            "actual": actual, "error": None,
                            "url": t["url"], "kind": t["kind"]})
            print(f"  {'OK      ' if ok else 'MISMATCH'} {t['filename']}")
    elif args.dry_run:
        for t in targets:
            final = os.path.join(staging_dir, t["filename"])
            state = "staged" if os.path.exists(final) else "missing"
            print(f"  {state:<8} {t['filename']}")
            results.append({"source_id": t["source_id"],
                            "filename": t["filename"], "status": state,
                            "bytes": os.path.getsize(final) if state == "staged" else None,
                            "verification": None, "expected": None,
                            "actual": None, "error": None,
                            "url": t["url"], "kind": t["kind"]})
    else:
        done = {"n": 0}
        with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
            futures = [pool.submit(download, t, staging_dir, args.force, False)
                       for t in targets]
            for fut in futures:
                r = fut.result()
                results.append(r)
                done["n"] += 1
                size = human(r["bytes"]) if r.get("bytes") else "-"
                print(f"  [{done['n']}/{len(targets)}] {r['status']:<18} "
                      f"{r['filename']:<52} {size:>10}  {r['verification']}",
                      flush=True)

    failed = [r for r in results if r["status"] in ("failed", "digest-mismatch")]
    fetched = [r for r in results if r.get("bytes")]
    total_bytes = sum(r["bytes"] for r in fetched if r["bytes"])

    summary = {
        "manifest": manifest_path,
        "manifest_sha256": manifest_digest(manifest_path),
        "staging_dir": staging_dir,
        "corpus_target_gb": m["corpus_target_gb"],
        "fetched_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "archives": len(results),
        "total_bytes": total_bytes,
        "total_gb": round(total_bytes / (1024 ** 3), 3),
        "failures": len(failed),
        "files": results,
    }
    out = os.path.join(RESULTS, "fetch_manifest.json")
    with open(out, "w") as f:
        json.dump(summary, f, indent=2)

    print()
    print("=" * 68)
    print(f"  archives : {len(results)}")
    print(f"  staged   : {human(total_bytes)}")
    print(f"  failures : {len(failed)}")
    print(f"  manifest : {out}")
    print("=" * 68)
    if failed:
        for r in failed:
            print(f"  FAILED {r['filename']}: {r['error']}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
