#!/usr/bin/env python3
"""
build_real_corpus.py — CSE407 Dark Data Lab
Assembles a real-data corpus from Kaggle-sourced datasets for
side-by-side comparison with the synthetic pipeline.

Reads targets and source list from results/corpus_scale_decision.json.
Accepts a LIST of source paths per category (Phase 2 may add fallbacks).

CT201 has 512 MB RAM — all large files are streamed, never fully loaded.
"""
import os, sys, csv, re, time, json, random, datetime, argparse
import random as pyrand

random.seed(42)
pyrand.seed(42)

csv.field_size_limit(10000000)

BASE    = "/mnt/datastore"
SOURCE  = "/mnt/datastore/real-datasets"
RESULTS = "/mnt/datastore/results"
CHUNK_ROWS_WHITE = 2000
CHUNK_LINES_GREY = 5000

def load_decision():
    with open(f"{RESULTS}/corpus_scale_decision.json") as f:
        return json.load(f)

def epoch_from_rfc2822(raw):
    """Parse RFC 2822 Date header (Enron) to epoch."""
    from email.utils import parsedate_to_datetime
    try:
        dt = parsedate_to_datetime(raw)
        if dt is None:
            return None
        return dt.timestamp()
    except Exception:
        return None

def set_mtime(path, epoch):
    if epoch and epoch > 0:
        os.utime(path, (epoch, epoch))

# ---------------------------------------------------------------------------
# WHITE  — retail CSV + fallback vehicle-sales CSV
# ---------------------------------------------------------------------------
def detect_date_column(df_cols):
    """Return the first column name that looks like a date, else None."""
    prefs = ["invoicedate", "saledate", "date", "timestamp", "orderdate",
             "createdat", "created", "datetime"]
    lower = {c.lower(): c for c in df_cols}
    for p in prefs:
        if p in lower:
            return lower[p]
    return None

def parse_date_generic(val):
    """Try several real-world date formats; return epoch or None."""
    if not isinstance(val, str):
        val = str(val)
    val = val.strip()
    fmts = [
        "%m/%d/%Y %H:%M", "%m/%d/%Y %H:%M:%S",
        "%Y-%m-%d %H:%M:%S", "%Y-%m-%d",
        "%a %b %d %Y %H:%M:%S", "%d/%m/%Y %H:%M",
    ]
    for fmt in fmts:
        try:
            return datetime.datetime.strptime(val[:len(val)], fmt).timestamp()
        except ValueError:
            continue
    # vehicle saledate has trailing "GMT-0800 (PST)" — strip after seconds
    m = re.match(r"(\w{3} \w{3} \d{1,2} \d{4} \d{2}:\d{2}:\d{2})", val)
    if m:
        try:
            return datetime.datetime.strptime(m.group(1),
                                              "%a %b %d %Y %H:%M:%S").timestamp()
        except ValueError:
            pass
    return None

def build_white(target_bytes, sources, dry_run=False):
    import pandas as pd
    written, i, files = 0, 0, []
    t0 = time.time()
    for src in sources:
        fpath = src if os.path.isabs(src) else f"{SOURCE}/{src}"
        if not os.path.exists(fpath):
            print(f"  [white] WARNING source not found: {fpath}"); continue
        df = pd.read_csv(fpath)
        date_col = detect_date_column(list(df.columns))
        print(f"  [white] source {os.path.basename(fpath)}: date column = {date_col}")
        header = ",".join(str(c) for c in df.columns)
        # chunk into ~CHUNK_ROWS_WHITE rows
        for start in range(0, len(df), CHUNK_ROWS_WHITE):
            if written >= target_bytes:
                break
            chunk = df.iloc[start:start + CHUNK_ROWS_WHITE]
            content = header + "\n" + "\n".join(
                ",".join(str(v) for v in r) for r in chunk.values
            ) + "\n"
            content_bytes = content.encode()
            if dry_run:
                written += len(content_bytes); i += 1; continue
            fname = f"{BASE}/white/white_{i:05d}.csv"
            with open(fname, "wb") as f:
                f.write(content_bytes)
            # mtime from first row's date (real timestamp where available)
            ep = None
            if date_col and date_col in chunk.columns:
                ep = parse_date_generic(chunk.iloc[0][date_col])
            set_mtime(fname, ep)
            written += os.path.getsize(fname)
            files.append(fname)
            i += 1
        if written >= target_bytes:
            break
    print(f"  [white] done: {written/1024**3:.3f} GB, {i} files, {time.time()-t0:.1f}s")
    return written, i

# ---------------------------------------------------------------------------
# GREY  — HDFS log (streamed line by line)
# ---------------------------------------------------------------------------
GREY_DATE_RE = re.compile(r"^(\d{6})\s+(\d{6})\b")  # YYMMDD HHMMSS

def parse_hdfs_ts(line):
    m = GREY_DATE_RE.match(line)
    if not m:
        return None
    try:
        dt = datetime.datetime.strptime(m.group(1) + m.group(2),
                                        "%y%m%d%H%M%S")
        return dt.timestamp()
    except ValueError:
        return None

def build_grey(target_bytes, sources, dry_run=False):
    written, i, line_buf = 0, 0, []
    t0 = time.time()
    ts_first = None
    for src in sources:
        fpath = src if os.path.isabs(src) else f"{SOURCE}/{src}"
        if not os.path.exists(fpath):
            print(f"  [grey] WARNING source not found: {fpath}"); continue
        with open(fpath, "r", errors="ignore") as f:
            for line in f:
                if written >= target_bytes and len(line_buf) == 0:
                    break
                line_buf.append(line)
                if ts_first is None:
                    ts_first = parse_hdfs_ts(line)
                if len(line_buf) >= CHUNK_LINES_GREY:
                    chunk_bytes = "".join(line_buf).encode()
                    if dry_run:
                        written += len(chunk_bytes); line_buf = []; i += 1; continue
                    fname = f"{BASE}/grey/grey_{i:05d}.log"
                    with open(fname, "wb") as out:
                        out.write(chunk_bytes)
                    set_mtime(fname, ts_first)
                    written += os.path.getsize(fname)
                    line_buf = []; i += 1; ts_first = None
            # flush remainder
            if line_buf and written < target_bytes:
                chunk_bytes = "".join(line_buf).encode()
                if dry_run:
                    written += len(chunk_bytes); i += 1
                else:
                    fname = f"{BASE}/grey/grey_{i:05d}.log"
                    with open(fname, "wb") as out:
                        out.write(chunk_bytes)
                    set_mtime(fname, ts_first)
                    written += os.path.getsize(fname)
                    i += 1
                line_buf = []
        if written >= target_bytes:
            break
    print(f"  [grey] done: {written/1024**3:.3f} GB, {i} files, {time.time()-t0:.1f}s")
    return written, i

# ---------------------------------------------------------------------------
# DARK  — Enron emails.csv (streamed row by row; each email = one file)
# ---------------------------------------------------------------------------
def build_dark(target_bytes, sources, dry_run=False):
    written, i = 0, 0
    t0 = time.time()
    date_re = re.compile(r"^Date:\s*(.+)$", re.MULTILINE)
    for src in sources:
        fpath = src if os.path.isabs(src) else f"{SOURCE}/{src}"
        if not os.path.exists(fpath):
            print(f"  [dark] WARNING source not found: {fpath}"); continue
        with open(fpath, "r", errors="ignore") as f:
            reader = csv.DictReader(f)
            while written < target_bytes:
                try:
                    row = next(reader)
                except StopIteration:
                    break
                except Exception:
                    continue
                msg = row.get("message", "")
                fpath_rel = row.get("file", "")
                # folder-of-origin = 2nd path component
                parts = fpath_rel.split("/")
                folder = parts[1] if len(parts) > 1 else "unknown"
                # parse real Date header
                m = date_re.search(msg)
                ep = epoch_from_rfc2822(m.group(1).strip()) if m else None
                # subject as short name component
                subj_m = re.search(r"^Subject:\s*(.+)$", msg, re.MULTILINE)
                subj = re.sub(r"[^A-Za-z0-9]", "_", subj_m.group(1).strip()[:25]) if subj_m else ""
                if dry_run:
                    written += len(msg.encode()); i += 1
                    if i % 50000 == 0:
                        print(f"    [dark] {i} emails, {written/1024**3:.3f} GB ...")
                    continue
                fname = f"{BASE}/dark/dark_{i:05d}_{folder}.txt"
                with open(fname, "wb") as out:
                    out.write(msg.encode("utf-8", errors="ignore"))
                set_mtime(fname, ep)
                written += os.path.getsize(fname)
                i += 1
                if i % 50000 == 0:
                    print(f"    [dark] {i} emails, {written/1024**3:.3f} GB ...")
        if written >= target_bytes:
            break
    print(f"  [dark] done: {written/1024**3:.3f} GB, {i} files, {time.time()-t0:.1f}s")
    return written, i


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target-gb", type=float, default=None,
                    help="Override total target GB (default from decision)")
    ap.add_argument("--dry-run-check", action="store_true",
                    help="Small-scale sanity run before full build")
    args = ap.parse_args()

    dec = load_decision()

    if args.dry_run_check:
        print("=== DRY RUN (0.5 GB target) ===")
        total_w = 0.5 * 1024**3
        # split 0.5 GB by actual ratio
        rw = total_w * 0.041; rg = total_w * 0.508; rd = total_w * 0.45
        for d in ["white", "grey", "dark"]:
            os.makedirs(f"{BASE}/{d}", exist_ok=True)
        build_white(int(rw),
                    [s["file"] for s in dec["sources_used"]["white"]],
                    dry_run=True)
        build_grey(int(rg),
                   [s["file"] for s in dec["sources_used"]["grey"]],
                   dry_run=True)
        build_dark(int(rd),
                   [s["file"] for s in dec["sources_used"]["dark"]],
                   dry_run=True)
        print("DRY RUN OK")
        return

    if args.target_gb:
        scale = args.target_gb / dec["total_target_gb"]
    else:
        scale = 1.0

    white_t = dec["white_gb"] * 1024**3 * scale
    grey_t  = dec["grey_gb"]  * 1024**3 * scale
    dark_t  = dec["dark_gb"]  * 1024**3 * scale

    print("=" * 60)
    print("  build_real_corpus.py — real-data corpus assembly")
    print(f"  Target: {white_t/1024**3:.3f} W / {grey_t/1024**3:.3f} G / {dark_t/1024**3:.3f} D GB")
    print("=" * 60)

    for d in ["white", "grey", "dark"]:
        # Clear any prior corpus so leftovers don't pollute this run
        dpath = f"{BASE}/{d}"
        if os.path.isdir(dpath):
            for fn in os.listdir(dpath):
                fp = os.path.join(dpath, fn)
                if os.path.isfile(fp):
                    os.remove(fp)
        os.makedirs(dpath, exist_ok=True)

    tw, nw = build_white(int(white_t),
                         [s["file"] for s in dec["sources_used"]["white"]])
    tg, ng = build_grey(int(grey_t),
                        [s["file"] for s in dec["sources_used"]["grey"]])
    td, nd = build_dark(int(dark_t),
                        [s["file"] for s in dec["sources_used"]["dark"]])

    total = tw + tg + td
    print("=" * 60)
    print("  Final sizes")
    print("=" * 60)
    print(f"  white: {nw:6d} files   {tw/1024**3:6.3f} GB")
    print(f"  grey:  {ng:6d} files   {tg/1024**3:6.3f} GB")
    print(f"  dark:  {nd:6d} files   {td/1024**3:6.3f} GB")
    print(f"  TOTAL:            {total/1024**3:6.3f} GB")
    print("=" * 60)


if __name__ == "__main__":
    main()
