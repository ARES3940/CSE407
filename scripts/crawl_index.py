#!/usr/bin/env python3
"""
crawl_index.py — CSE407 Dark Data Lab

Client for the Common Crawl CDX index, used to determine whether a host was
captured in a given crawl vintage.

Why not the index API
---------------------
The hosted index API (index.commoncrawl.org) answers a query by scanning the
whole crawl index server-side. Measured on this project it returned 504s for
80% of requests with a median latency of ~8s, which makes a bulk
host-presence lookup impossible.

Why the cluster index instead
-----------------------------
Every crawl ships a `cluster.idx` (about 100 MB) that maps each SURT prefix
range to a byte range inside one of the ~890 gzip members of the crawl's CDX
files. Looking a host up therefore costs one HTTP range request of ~280 KB
rather than a full index scan. Measured throughput: ~14 requests/s at 32
workers, no retries.

SURT keys
---------
Common Crawl sorts URLs by SURT (Reversed Domain Name), so `www.example.com`
becomes `com,example,www)/`. A host lookup therefore searches for the prefix
`com,example,www)/`.

Run on: CT201 (or CT203).  Requires network access to data.commoncrawl.org.
"""
import os
import gzip
import time
import json
import bisect
import http.client
import ssl
import threading
import urllib.request
import urllib.error
from concurrent.futures import ThreadPoolExecutor

USER_AGENT = "CSE407-dark-data-lab/1.0 (corpus liveness probe)"
BASE = "https://data.commoncrawl.org"
COLLECTIONS_PATH = f"{BASE}/cc-index/collections"

RETRIES = 8
BACKOFF = 1.0
MAX_BACKOFF = 8.0
TIMEOUT = 120
REQUESTS_PER_SECOND = 12.0

_local = threading.local()

# The index bucket rate-limits with S3 "SlowDown" (503). The response is
# sporadic, so one refused request must not stall the whole pool: the shared
# pause is short and only engages once the pool is genuinely being throttled.
_throttle_lock = threading.Lock()
_throttle_until = 0.0
_consecutive_503 = 0


class RateLimiter:
    """Smooth token bucket: caps the request rate across all workers."""

    def __init__(self, rate):
        self.rate = float(rate)
        self.lock = threading.Lock()
        self.next_time = 0.0

    def acquire(self):
        with self.lock:
            now = time.time()
            if self.next_time <= now:
                self.next_time = now + 1.0 / self.rate
                wait = 0.0
            else:
                self.next_time += 1.0 / self.rate
                wait = self.next_time - now
        if wait > 0:
            time.sleep(wait)


_limiters = {}
_limiters_lock = threading.Lock()


def _limiter_for(rate):
    with _limiters_lock:
        lim = _limiters.get(rate)
        if lim is None:
            lim = RateLimiter(rate)
            _limiters[rate] = lim
        return lim


# S3 rate-limits concurrent range requests per object, not just per client.
# Several index blocks can live in the same cdx file, so the pool must cap
# how many requests are in flight against any one object at a time.
_file_sems = {}
_file_sems_lock = threading.Lock()
PER_FILE_CONCURRENCY = 2


def _sem_for(fname):
    with _file_sems_lock:
        sem = _file_sems.get(fname)
        if sem is None:
            sem = threading.Semaphore(PER_FILE_CONCURRENCY)
            _file_sems[fname] = sem
        return sem


def _note_throttle():
    """Record a SlowDown. Only sustained throttling pauses the pool."""
    global _throttle_until, _consecutive_503
    with _throttle_lock:
        _consecutive_503 += 1
        if _consecutive_503 >= 4:
            delay = min(5.0, 0.5 * _consecutive_503)
            _throttle_until = max(_throttle_until, time.time() + delay)


def _clear_throttle():
    global _consecutive_503
    with _throttle_lock:
        _consecutive_503 = 0


def _wait_for_throttle():
    with _throttle_lock:
        until = _throttle_until
    now = time.time()
    if until > now:
        time.sleep(until - now)


def _connection(host="data.commoncrawl.org"):
    """One keep-alive HTTPS connection per thread.

    Reusing connections cuts both the TLS handshake cost and the number of
    concurrent sockets the index server sees, which is what triggers its
    503 throttling.
    """
    conn = getattr(_local, "conn", None)
    if conn is None:
        ctx = ssl.create_default_context()
        conn = http.client.HTTPSConnection(host, timeout=TIMEOUT,
                                           context=ctx)
        _local.conn = conn
    return conn


def _reset_connection():
    conn = getattr(_local, "conn", None)
    if conn is not None:
        try:
            conn.close()
        except Exception:
            pass
    _local.conn = None


def surt_host(host):
    """Return the SURT prefix key for a hostname.

    `www.example.com` -> `com,example,www)/`
    `100.22.165.0`    -> `0,165,22,100)/`
    """
    host = host.strip().lower()
    if host.startswith("[") and "]" in host:          # IPv6 literal
        host = host[1:host.index("]")]
    elif host.count(":") == 1:                        # host:port
        host = host.split(":")[0]
    host = host.rstrip(".")
    if not host:
        return None
    parts = host.split(".")
    if all(p.isdigit() for p in parts) and len(parts) == 4:
        return ",".join(reversed(parts)) + ")/"
    if ":" in host:                                   # bare IPv6
        return host.replace(":", ",") + ")/"
    return ",".join(reversed(parts)) + ")/"


def host_of(url):
    """Extract the hostname from a URL."""
    try:
        rest = url.split("//", 1)[1] if "//" in url else url
        return rest.split("/", 1)[0].split("?", 1)[0].lower()
    except Exception:
        return ""


class CrawlIndex:
    """Host-presence lookups against one Common Crawl vintage."""

    def __init__(self, collection, cache_dir, workers=24, verbose=True,
                 rate=REQUESTS_PER_SECOND):
        self.collection = collection
        self.cache_dir = cache_dir
        self.workers = workers
        self.verbose = verbose
        self.rate = rate
        self.blocks = []          # list of (key, cdx_file, offset, length)
        self.keys = []            # sorted block boundary keys
        self._loaded = False

    # -- cluster.idx ------------------------------------------------------
    def _cluster_path(self):
        return os.path.join(self.cache_dir, f"{self.collection}.cluster.idx")

    def _load(self):
        if self._loaded:
            return
        path = self._cluster_path()
        if not os.path.exists(path):
            url = f"{COLLECTIONS_PATH}/{self.collection}/indexes/cluster.idx"
            if self.verbose:
                print(f"      downloading cluster.idx for {self.collection} "
                      f"({self.collection})", flush=True)
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            tmp = path + ".part"
            with urllib.request.urlopen(req, timeout=300) as r, open(tmp, "wb") as f:
                while True:
                    chunk = r.read(1 << 20)
                    if not chunk:
                        break
                    f.write(chunk)
            os.replace(tmp, path)

        keys, files, offs, lens = [], [], [], []
        with open(path, "rb") as f:
            for line in f:
                parts = line.rstrip(b"\n").split(b"\t")
                if len(parts) < 4:
                    continue
                keys.append(parts[0].decode("utf-8", "replace"))
                files.append(parts[1].decode("utf-8", "replace"))
                offs.append(int(parts[2]))
                lens.append(int(parts[3]))
        self.keys = keys
        self.blocks = list(zip(keys, files, offs, lens))
        self._loaded = True
        if self.verbose:
            print(f"      {self.collection}: {len(self.blocks):,} index blocks",
                  flush=True)

    # -- block fetch -------------------------------------------------------
    def _fetch_block(self, idx):
        """Fetch one index block. Returns None if it could not be read."""
        _, cdx_file, offset, length = self.blocks[idx]
        path = f"/cc-index/collections/{self.collection}/indexes/{cdx_file}"
        headers = {"User-Agent": USER_AGENT,
                   "Range": f"bytes={offset}-{offset + length - 1}"}
        last = None
        sem = _sem_for(cdx_file)
        for attempt in range(RETRIES):
            _wait_for_throttle()
            try:
                _limiter_for(self.rate).acquire()
                with sem:
                    conn = _connection()
                    conn.request("GET", path, headers=headers)
                    resp = conn.getresponse()
                    if resp.status != 206:
                        body = resp.read()
                        if resp.status == 503:
                            _note_throttle()
                        raise http.client.HTTPException(
                            f"status {resp.status} for {path}")
                    raw = resp.read()
                _clear_throttle()
                # A truncated range response raises IncompleteRead; treat any
                # short read as a failed attempt and retry the whole block.
                return gzip.decompress(raw).decode("utf-8", "replace")
            except (urllib.error.URLError, urllib.error.HTTPError, OSError,
                    http.client.HTTPException, gzip.BadGzipFile,
                    EOFError) as e:
                last = e
                _reset_connection()
                time.sleep(min(MAX_BACKOFF, BACKOFF * (2 ** attempt)))
        if self.verbose:
            print(f"        WARN block {cdx_file}@{offset} unreadable after "
                  f"{RETRIES} attempts: {last}", flush=True)
        return None

    # -- public API --------------------------------------------------------
    def hosts_present(self, host_keys):
        """Return (present, failed) for `host_keys` (SURT prefixes).

        `present` is the set of keys found in this crawl. `failed` is the set
        of keys whose index block could not be read; their liveness is
        unknown, so callers must exclude them rather than assume absence.
        """
        self._load()
        wanted = sorted({k for k in host_keys if k})
        present = set()
        failed = set()
        if not wanted:
            return present, failed

        # Map each wanted key to the index block whose key range contains it.
        assign = {}
        for k in wanted:
            i = bisect.bisect_right(self.keys, k) - 1
            if i < 0:
                i = 0
            assign.setdefault(i, []).append(k)

        done = [0]

        def work(item):
            idx, keys = item
            text = self._fetch_block(idx)
            if text is None:
                failed.update(keys)
            else:
                for k in keys:
                    if k in text:
                        present.add(k)
            done[0] += 1
            if self.verbose and done[0] % 200 == 0:
                print(f"        probed {done[0]}/{len(assign)} blocks "
                      f"({self.collection})", flush=True)

        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            list(pool.map(work, assign.items()))
        return present, failed

    def close(self):
        self.blocks = []
        self.keys = []
        self._loaded = False


class LivenessProber:
    """Probes host liveness across a set of Common Crawl vintages, with caching.

    The cache is a JSON file mapping host key -> {collection: bool}. It makes a
    re-run of the corpus build free, and lets the build be interrupted and
    resumed without repeating probes.
    """

    def __init__(self, collections, cache_path, workers=24, verbose=True,
                 rate=REQUESTS_PER_SECOND, index_dir=None):
        self.collections = collections
        self.cache_path = cache_path
        self.workers = workers
        self.verbose = verbose
        self.rate = rate
        self.index_dir = index_dir or (os.path.dirname(self.cache_path) or ".")
        self.cache = {}
        self.failed = set()
        self._indexes = {}
        if os.path.exists(cache_path):
            with open(cache_path) as f:
                self.cache = json.load(f)
            if verbose:
                print(f"      liveness cache: {len(self.cache):,} hosts "
                      f"loaded from {cache_path}", flush=True)

    def _index(self, collection):
        if collection not in self._indexes:
            self._indexes[collection] = CrawlIndex(
                collection, self.index_dir,
                workers=self.workers, verbose=self.verbose, rate=self.rate)
        return self._indexes[collection]

    def probe(self, host_keys):
        """Return {host_key: {collection: bool}} for the given SURT keys.

        Keys whose index block could not be read are reported in `self.failed`
        and are absent from the result: their liveness is unknown.
        """
        wanted = sorted({k for k in host_keys if k})
        results = {k: {} for k in wanted}
        pending = []
        for k in wanted:
            entry = self.cache.get(k)
            if entry and all(c in entry for c in self.collections):
                results[k] = {c: bool(entry[c]) for c in self.collections}
            else:
                pending.append(k)

        if pending:
            if self.verbose:
                print(f"      probing {len(pending):,} hosts across "
                      f"{len(self.collections)} vintage(s): "
                      f"{', '.join(self.collections)}", flush=True)
            for collection in self.collections:
                idx = self._index(collection)
                # Probe in chunks and flush the cache after each one, so a
                # throttled or interrupted run keeps everything it learned.
                CHUNK = 500
                for i in range(0, len(pending), CHUNK):
                    part = pending[i:i + CHUNK]
                    present, failed = idx.hosts_present(part)
                    self.failed.update(failed)
                    for k in part:
                        if k in failed:
                            continue
                        results[k][collection] = k in present
                        self.cache.setdefault(k, {})[collection] = k in present
                    self._flush()
                if self.verbose:
                    n = sum(1 for k in pending if results[k].get(collection))
                    print(f"        {collection}: {n:,}/{len(pending):,} hosts "
                          f"present ({100 * n / max(1, len(pending)):.1f}%)",
                          flush=True)
        return results

    def close(self):
        for idx in self._indexes.values():
            idx.close()
        self._indexes = {}

    def _flush(self):
        tmp = self.cache_path + ".part"
        with open(tmp, "w") as f:
            json.dump(self.cache, f)
        os.replace(tmp, self.cache_path)
