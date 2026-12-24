"""Materialize ONLY the held-out temporal test slice (ts >= T_split) onto CT211 / datastore.

Reads ``results/test_manifest.parquet``, ``results/test_locators.parquet``, and
``results/split_meta.json`` produced by Kaggle training, enforces strict
``created_ts >= t_split_per_source[source_dataset]``, reconstructs authentic
files using the exact same byte serializers as Kaggle training, preserves real
timestamps via ``os.utime()``, and writes ``<datastore>/manifest.parquet``.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import csv
import hashlib
import json
import os
import shutil
import sys
import urllib.request
from pathlib import Path
from typing import Any

import pandas as pd

from dark_data_lab.config import ExperimentConfig, build_repro_metadata, load_config
from dark_data_lab.dataset_split import (
    audit_manifest_overlap,
    build_manifest_df,
    format_arxiv_metadata_bytes,
    format_enron_bytes,
    format_zanbil_bytes,
    parse_nginx_line,
    recompute_is_duplicate,
    sha256_bytes,
)


def _fetch_pdf_to_disk(
    url: str,
    dest: Path,
    created_ts: float,
    last_access_ts: float,
    timeout_sec: int,
    max_single_pdf_bytes: int = 50 * 1024 * 1024,
) -> tuple[int, str] | None:
    """Stream PDF straight to disk in 64 KiB chunks; return (size_bytes, sha256) or None.

    Avoids pinning multi-GB PDF payloads inside ThreadPoolExecutor Future results.
    """
    tmp = dest.with_suffix(".pdf.part")
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "dark-data-lab/2.1 (academic research)"})
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            if resp.status != 200:
                return None
            first = resp.read(65536)
            if not first or first[:4] != b"%PDF":
                return None
            dest.parent.mkdir(parents=True, exist_ok=True)
            h = hashlib.sha256()
            size = 0
            with tmp.open("wb") as fh:
                chunk = first
                while chunk:
                    size += len(chunk)
                    if size > max_single_pdf_bytes:
                        raise ValueError("PDF exceeded single-file safety cap")
                    h.update(chunk)
                    fh.write(chunk)
                    chunk = resp.read(65536)
        tmp.replace(dest)
        os.utime(dest, (float(last_access_ts), float(created_ts)))
        return size, h.hexdigest()
    except Exception:
        try:
            if tmp.exists():
                tmp.unlink()
        except OSError:
            pass
        return None


def _select_stratified_subset(df: pd.DataFrame, max_pdf_count: int, seed: int) -> pd.DataFrame:
    """For --dry-run-small: keep all sources/classes while bounding heavy PDF fetches."""
    pdf_rows = df[df["extension"] == ".pdf"]
    non_pdf_rows = df[df["extension"] != ".pdf"]
    if len(pdf_rows) > max_pdf_count:
        keep_pdf_parts = []
        per_cls = max(1, max_pdf_count // 3)
        for cls in ("white", "grey", "dark"):
            sub = pdf_rows[pdf_rows["ground_truth_label"] == cls]
            if len(sub) > per_cls:
                sub = sub.sample(n=per_cls, random_state=seed)
            keep_pdf_parts.append(sub)
        kept_pdf = pd.concat(keep_pdf_parts, ignore_index=True) if keep_pdf_parts else pdf_rows.iloc[0:0]
    else:
        kept_pdf = pdf_rows
    return pd.concat([non_pdf_rows, kept_pdf], ignore_index=True)


def _write_file_with_mtime(dest: Path, data: bytes, created_ts: float, last_access_ts: float) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(data)
    os.utime(dest, (float(last_access_ts), float(created_ts)))


def _assert_held_out_only(test_df: pd.DataFrame, t_split_per_source: dict[str, float]) -> None:
    """Hard leakage guard: refuse to materialize any record with created_ts < T_split."""
    for src, cutoff in t_split_per_source.items():
        sub = test_df[test_df["source_dataset"] == src]
        if len(sub) == 0:
            continue
        min_ts = float(sub["created_ts"].min())
        if min_ts < float(cutoff):
            raise AssertionError(
                f"Leakage guard aborted! Source '{src}' contains row with created_ts={min_ts} < T_split={cutoff}"
            )


def _find_raw_file(raw_dir: Path, filename: str) -> Path:
    direct = raw_dir / filename
    if direct.is_file():
        return direct
    matches = sorted(raw_dir.rglob(filename))
    if not matches:
        raise FileNotFoundError(f"Raw source '{filename}' not found under {raw_dir}")
    return matches[0]


def materialize_corpus(
    *,
    cfg: ExperimentConfig,
    raw_dir: Path | None = None,
    datastore_dir: Path | None = None,
    results_dir: Path | None = None,
    dry_run_small_gb: float | None = None,
    clean: bool = True,
) -> dict[str, Any]:
    raw_root = raw_dir or cfg.paths.raw_cache_dir
    ds_root = datastore_dir or cfg.paths.datastore_dir
    res_root = results_dir or cfg.paths.results_dir

    test_manifest_path = res_root / "test_manifest.parquet"
    test_locators_path = res_root / "test_locators.parquet"
    split_meta_path = res_root / "split_meta.json"
    for req in (test_manifest_path, test_locators_path, split_meta_path):
        if not req.is_file():
            raise FileNotFoundError(f"Missing required Phase 2 artifact: {req}")

    test_df = pd.read_parquet(test_manifest_path)
    loc_df = pd.read_parquet(test_locators_path)
    split_meta = json.loads(split_meta_path.read_text(encoding="utf-8"))
    t_split = split_meta["t_split_per_source"]

    _assert_held_out_only(test_df, t_split)

    # For --dry-run-small, keep all lightweight records + cap real PDF downloads to target GB.
    lim = cfg.kaggle.train_limits
    max_pdfs = lim.max_test_arxiv_pdfs_full
    if dry_run_small_gb is not None:
        target_bytes = int(dry_run_small_gb * 1000**3)
        # Estimate ~1.4 MB average arXiv PDF size so quick mode stays bounded near target_bytes.
        max_pdfs = max(30, min(lim.max_test_arxiv_pdfs_full, int((target_bytes * 0.70) / 1_400_000)))
        work_df = _select_stratified_subset(test_df, max_pdf_count=max_pdfs, seed=cfg.experiment.seeds[0])
    else:
        target_bytes = int(cfg.corpus.target_corpus_gb * 1000**3)
        work_df = test_df.copy()

    # Plain Python dict (avoid storing 124k heavy pd.Series objects in CT211's 1.5 GB RAM).
    loc_map: dict[str, tuple[str, str, float]] = {}
    t_hist_col = loc_df["t_hist"].tolist() if "t_hist" in loc_df.columns else [0.0] * len(loc_df)
    for fid, lkind, lval, th in zip(
        loc_df["file_id"].tolist(),
        loc_df["locator_kind"].tolist(),
        loc_df["locator_value"].tolist(),
        t_hist_col,
    ):
        loc_map[str(fid)] = (str(lkind), str(lval), float(th) if pd.notna(th) else 0.0)
    del loc_df, test_df

    if clean and ds_root.exists():
        # Preserve mount point itself if /mnt/datastore is a mount; remove children only.
        for child in ds_root.iterdir():
            if child.is_dir():
                shutil.rmtree(child)
            else:
                child.unlink()
    ds_root.mkdir(parents=True, exist_ok=True)

    # Group rows as plain dicts for single-pass streaming reads with low memory overhead.
    enron_recs = work_df[work_df["source_dataset"] == "enron"].to_dict(orient="records")
    zanbil_recs = work_df[work_df["source_dataset"] == "zanbil"].to_dict(orient="records")
    arxiv_recs = work_df[work_df["source_dataset"] == "arxiv"].to_dict(orient="records")
    del work_df

    materialized: list[dict[str, Any]] = []
    total_bytes = 0
    pdf_fetched_ok = 0
    pdf_fallback_meta = 0

    # 1. Enron held-out emails (exact row indices from emails.csv)
    if enron_recs:
        emails_csv = _find_raw_file(raw_root, "emails.csv")
        csv.field_size_limit(min(sys.maxsize, 10_000_000))
        target_idx_to_row: dict[int, dict[str, Any]] = {}
        for r in enron_recs:
            loc = loc_map.get(str(r["file_id"]))
            if loc is not None:
                target_idx_to_row[int(loc[1])] = r
        max_row_idx = max(target_idx_to_row.keys()) if target_idx_to_row else -1
        with emails_csv.open("r", encoding="utf-8", errors="ignore", newline="") as fh:
            reader = csv.DictReader(fh)
            for row_idx, csv_row in enumerate(reader):
                if row_idx > max_row_idx:
                    break
                r = target_idx_to_row.get(row_idx)
                if r is None:
                    continue
                payload = format_enron_bytes(csv_row.get("message") or "", str(r["extension"]))
                if not payload:
                    continue
                dest = ds_root / str(r["rel_path"])
                _write_file_with_mtime(dest, payload, float(r["created_ts"]), float(r["last_access_ts"]))
                r["size_bytes"] = len(payload)
                r["sha256"] = sha256_bytes(payload)
                materialized.append(r)
                total_bytes += len(payload)
        del target_idx_to_row, enron_recs
        print(f"[enron] materialized {sum(1 for m in materialized if m['source_dataset']=='enron')} held-out files", flush=True)

    # 2. Zanbil held-out log segments (strictly < t_hist lines; zero future info)
    if zanbil_recs:
        access_log = _find_raw_file(raw_root, "access.log")
        path_to_rows: dict[str, list[tuple[dict[str, Any], float]]] = {}
        for r in zanbil_recs:
            loc = loc_map.get(str(r["file_id"]))
            if loc is None:
                continue
            key = loc[1]
            t_hist = loc[2]
            path_to_rows.setdefault(key, []).append((r, t_hist))

        seg_data: dict[str, dict[str, Any]] = {
            k: {"hits": 0, "first_ts": float("inf"), "last_ts": 0.0, "samples": []}
            for k in path_to_rows
        }
        scanned = 0
        with access_log.open("r", encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                parsed = parse_nginx_line(line)
                if parsed is None:
                    continue
                scanned += 1
                ts, raw_path, _st, _b = parsed
                key = raw_path[:180]
                if key in seg_data:
                    t_hist = path_to_rows[key][0][1]
                    if ts < t_hist:
                        sd = seg_data[key]
                        sd["hits"] += 1
                        if ts < sd["first_ts"]:
                            sd["first_ts"] = ts
                        if ts > sd["last_ts"]:
                            sd["last_ts"] = ts
                        if len(sd["samples"]) < lim.zanbil_max_sample_lines:
                            sd["samples"].append(line.strip())
                if scanned >= lim.max_zanbil_lines:
                    break

        z_count = 0
        for key, rows in path_to_rows.items():
            sd = seg_data[key]
            if sd["hits"] == 0:
                continue
            for r, _ in rows:
                payload = format_zanbil_bytes(
                    resource_path=key,
                    extension=str(r["extension"]),
                    sample_lines=sd["samples"],
                    history_hits=sd["hits"],
                    first_ts=sd["first_ts"],
                    last_hist_ts=sd["last_ts"],
                )
                dest = ds_root / str(r["rel_path"])
                _write_file_with_mtime(dest, payload, float(r["created_ts"]), float(r["last_access_ts"]))
                r["size_bytes"] = len(payload)
                r["sha256"] = sha256_bytes(payload)
                materialized.append(r)
                total_bytes += len(payload)
                z_count += 1
        del path_to_rows, seg_data, zanbil_recs
        print(f"[zanbil] materialized {z_count} held-out segments", flush=True)

    # 3. arXiv held-out papers (real PDFs from GCS mirror + leak-free JSON/TEX metadata)
    if arxiv_recs:
        arxiv_json = _find_raw_file(raw_root, "arxiv-metadata-oai-snapshot.json")
        needed_pids: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]] = {}
        pdf_jobs: list[tuple[dict[str, Any], dict[str, Any]]] = []
        for r in arxiv_recs:
            loc = loc_map.get(str(r["file_id"]))
            if loc is None:
                continue
            lkind, lval, _ = loc
            info = json.loads(lval)
            pid = str(info["id"])
            needed_pids.setdefault(pid, []).append((r, info))
            if lkind == "arxiv_gcs_pdf" and str(r["extension"]) == ".pdf":
                pdf_jobs.append((r, info))

        # Keep metadata snapshot indexed only for needed held-out paper IDs.
        paper_meta: dict[str, dict[str, Any]] = {}
        with arxiv_json.open("r", encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                if len(paper_meta) >= len(needed_pids):
                    break
                try:
                    p = json.loads(line)
                except ValueError:
                    continue
                pid = str(p.get("id", "")).strip()
                if pid in needed_pids:
                    paper_meta[pid] = {
                        "id": pid,
                        "categories": p.get("categories", ""),
                        "title": p.get("title", ""),
                        "authors": p.get("authors", ""),
                        "abstract": p.get("abstract", ""),
                    }

        # If dry-run needs more PDFs than currently marked .pdf, also upgrade arxiv_gcs_pdf locators up to max_pdfs.
        extra_pdf_candidates: list[tuple[dict[str, Any], dict[str, Any]]] = []
        if len(pdf_jobs) < max_pdfs:
            already = {str(r["file_id"]) for r, _ in pdf_jobs}
            for r in arxiv_recs:
                fid = str(r["file_id"])
                if fid in already:
                    continue
                loc = loc_map.get(fid)
                if loc is not None and loc[0] == "arxiv_gcs_pdf":
                    extra_pdf_candidates.append((r, json.loads(loc[1])))
            extra_pdf_candidates.sort(
                key=lambda item: hashlib.blake2b(str(item[0]["file_id"]).encode("utf-8"), digest_size=4).digest()
            )
            pdf_jobs.extend(extra_pdf_candidates[: max_pdfs - len(pdf_jobs)])
        del loc_map, arxiv_recs

        # Stream fetched PDFs straight to disk in bounded waves (O(workers) RAM, zero Future byte retention).
        written_pdfs: dict[str, tuple[str, int, str]] = {}
        planned_pdf_bytes = 0
        non_pdf_budget_used = int(total_bytes)
        pdf_byte_cap = max(0, target_bytes - non_pdf_budget_used)
        # Remove any half-written .pdf.part files from an interrupted run.
        arxiv_dir = ds_root / "arxiv"
        if arxiv_dir.is_dir():
            for stale_part in arxiv_dir.rglob("*.pdf.part"):
                try:
                    stale_part.unlink()
                except OSError:
                    pass

        # Reuse already-valid %PDF files when clean=False (resume after reboot/interrupt).
        remaining_pdf_jobs: list[tuple[dict[str, Any], dict[str, Any]]] = []
        reused_ok = 0
        if not clean:
            for r_chk, info_chk in pdf_jobs:
                rel_chk = str(r_chk["rel_path"])
                if not rel_chk.endswith(".pdf"):
                    rel_chk = str(Path(rel_chk).with_suffix(".pdf"))
                dest_chk = ds_root / rel_chk
                if dest_chk.is_file():
                    try:
                        with dest_chk.open("rb") as fh:
                            first = fh.read(65536)
                            if first[:4] == b"%PDF":
                                h = hashlib.sha256()
                                sz = 0
                                chunk = first
                                while chunk:
                                    sz += len(chunk)
                                    h.update(chunk)
                                    chunk = fh.read(65536)
                                if planned_pdf_bytes + sz <= pdf_byte_cap:
                                    os.utime(dest_chk, (float(r_chk["last_access_ts"]), float(r_chk["created_ts"])))
                                    written_pdfs[str(r_chk["file_id"])] = (rel_chk, sz, h.hexdigest())
                                    planned_pdf_bytes += sz
                                    pdf_fetched_ok += 1
                                    reused_ok += 1
                                    continue
                                else:
                                    dest_chk.unlink()
                                    continue
                    except OSError:
                        pass
                remaining_pdf_jobs.append((r_chk, info_chk))
            if reused_ok:
                print(
                    f"[arxiv] reused {reused_ok} valid cached PDFs ({planned_pdf_bytes/1e6:.1f} MB) from disk",
                    flush=True,
                )
        else:
            remaining_pdf_jobs = pdf_jobs

        if remaining_pdf_jobs and planned_pdf_bytes < int(pdf_byte_cap * 0.995) and pdf_byte_cap > 0:
            print(
                f"[arxiv] streaming up to {len(remaining_pdf_jobs)} held-out PDFs from GCS mirror "
                f"(cap={pdf_byte_cap/1e6:.0f} MB, used={planned_pdf_bytes/1e6:.1f} MB, workers={lim.pdf_fetch_workers}, constant-RAM streaming)...",
                flush=True,
            )
            max_in_flight = max(lim.pdf_fetch_workers * 2, 16)
            job_iter = iter(remaining_pdf_jobs)
            done_cnt = 0
            stop_submitting = False
            pool = concurrent.futures.ThreadPoolExecutor(max_workers=lim.pdf_fetch_workers)
            try:
                in_flight: dict[concurrent.futures.Future[tuple[int, str] | None], tuple[dict[str, Any], Path]] = {}

                def _fill() -> None:
                    while not stop_submitting and len(in_flight) < max_in_flight:
                        try:
                            r_next, info_next = next(job_iter)
                        except StopIteration:
                            break
                        rel_next = str(r_next["rel_path"])
                        if not rel_next.endswith(".pdf"):
                            rel_next = str(Path(rel_next).with_suffix(".pdf"))
                        dest_next = ds_root / rel_next
                        fut_next = pool.submit(
                            _fetch_pdf_to_disk,
                            str(info_next["url"]),
                            dest_next,
                            float(r_next["created_ts"]),
                            float(r_next["last_access_ts"]),
                            lim.pdf_timeout_sec,
                        )
                        in_flight[fut_next] = (r_next, dest_next)

                _fill()
                while in_flight:
                    done_set, _pending = concurrent.futures.wait(
                        in_flight.keys(), return_when=concurrent.futures.FIRST_COMPLETED
                    )
                    for fut in done_set:
                        r, dest = in_flight.pop(fut)
                        done_cnt += 1
                        try:
                            res = fut.result()
                        except Exception:
                            res = None
                        if res is None:
                            continue
                        sz, digest = res
                        if planned_pdf_bytes + sz > pdf_byte_cap:
                            try:
                                dest.unlink()
                            except OSError:
                                pass
                            if planned_pdf_bytes >= int(pdf_byte_cap * 0.96):
                                stop_submitting = True
                            continue
                        fid = str(r["file_id"])
                        rel_path = str(r["rel_path"])
                        if not rel_path.endswith(".pdf"):
                            rel_path = str(Path(rel_path).with_suffix(".pdf"))
                        written_pdfs[fid] = (rel_path, sz, digest)
                        planned_pdf_bytes += sz
                        pdf_fetched_ok += 1
                        if pdf_fetched_ok % 200 == 0:
                            print(
                                f"  [arxiv] wrote {pdf_fetched_ok} PDFs ({planned_pdf_bytes/1e6:.1f} MB, checked {done_cnt}/{len(pdf_jobs)})",
                                flush=True,
                            )
                        if planned_pdf_bytes >= int(pdf_byte_cap * 0.995):
                            stop_submitting = True
                    _fill()
            finally:
                pool.shutdown(wait=True, cancel_futures=True)

        ax_count = 0
        for pid, items in needed_pids.items():
            paper = paper_meta.get(pid)
            for r, info in items:
                fid = str(r["file_id"])
                if fid in written_pdfs:
                    rel_path, sz, digest = written_pdfs[fid]
                    ext = ".pdf"
                else:
                    if paper is None:
                        continue
                    rel_path = str(r["rel_path"])
                    ext = str(r["extension"])
                    ext = ext if ext != ".pdf" else ".json"
                    if rel_path.endswith(".pdf"):
                        rel_path = str(Path(rel_path).with_suffix(".json"))
                    payload = format_arxiv_metadata_bytes(paper, {"version": info["version"]}, ext)
                    if str(r["extension"]) == ".pdf":
                        pdf_fallback_meta += 1
                    dest = ds_root / rel_path
                    _write_file_with_mtime(dest, payload, float(r["created_ts"]), float(r["last_access_ts"]))
                    sz = len(payload)
                    digest = sha256_bytes(payload)

                r["rel_path"] = rel_path
                r["extension"] = ext
                r["size_bytes"] = sz
                r["sha256"] = digest
                materialized.append(r)
                total_bytes += sz
                ax_count += 1
        del paper_meta, needed_pids, written_pdfs
        print(
            f"[arxiv] materialized {ax_count} held-out records "
            f"(pdfs_fetched={pdf_fetched_ok}, pdf_meta_fallbacks={pdf_fallback_meta})",
            flush=True,
        )

    mat_df = recompute_is_duplicate(build_manifest_df(materialized))
    _assert_held_out_only(mat_df, t_split)
    manifest_out = ds_root / "manifest.parquet"
    mat_df.to_parquet(manifest_out, index=False)

    audit = audit_manifest_overlap(mat_df)
    dup_info = audit["duplicate_bytes_summary"]
    summary = {
        "repro_metadata": build_repro_metadata(cfg),
        "datastore_dir": str(ds_root),
        "manifest_path": str(manifest_out),
        "dry_run_small_gb": dry_run_small_gb,
        "total_bytes": int(total_bytes),
        "total_gb_decimal": round(total_bytes / 1e9, 6),
        "pdf_fetched_ok": pdf_fetched_ok,
        "pdf_meta_fallbacks": pdf_fallback_meta,
        "t_split_per_source": t_split,
        "audit": audit,
    }
    summary_path = res_root / "heldout_corpus_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(
        f"Materialized {len(mat_df)} held-out files ({total_bytes / 1e9:.4f} GB) -> {ds_root}\n"
        f"Overlapping extensions across all classes: {audit['overlapping_extensions_all_classes']}\n"
        f"On-disk exact SHA-256 duplicates: {dup_info['redundant_files']} files, "
        f"{dup_info['redundant_bytes'] / 1e6:.2f} MB ({dup_info['redundant_pct_of_corpus']:.2f}% of corpus), "
        f"cross-class={dup_info['cross_class_redundant_bytes'] / 1e6:.2f} MB "
        f"({dup_info['cross_class_redundant_pct_of_corpus']:.2f}%)\n"
        f"Summary: {summary_path}"
    )
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Materialize held-out temporal test slice onto datastore.")
    parser.add_argument("--config", default="config/experiment.yaml")
    parser.add_argument("--raw-dir", default=None)
    parser.add_argument("--datastore", default=None)
    parser.add_argument("--results-dir", default=None)
    parser.add_argument("--dry-run-small", type=float, default=None, help="Cap held-out slice near N GB (decimal).")
    parser.add_argument("--no-clean", action="store_true")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    materialize_corpus(
        cfg=cfg,
        raw_dir=Path(args.raw_dir) if args.raw_dir else None,
        datastore_dir=Path(args.datastore) if args.datastore else None,
        results_dir=Path(args.results_dir) if args.results_dir else None,
        dry_run_small_gb=args.dry_run_small,
        clean=not args.no_clean,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
