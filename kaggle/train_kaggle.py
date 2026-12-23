#!/usr/bin/env python3
"""Standalone Kaggle cloud-training entrypoint (100% reproducible via Kaggle CLI).

Reproduce without MCP:
    kaggle kernels push -p kaggle/
    bash scripts/pull_kaggle_artifact.sh --config config/experiment.yaml

Reads mounted Kaggle datasets:
  - wcukierski/enron-email-dataset      -> emails.csv
  - eliasdabbas/web-server-access-logs  -> access.log
  - Cornell-University/arxiv            -> arxiv-metadata-oai-snapshot.json
  - ahmedtashin/dark-data-lab-src-v2    -> dark_data_lab package + config/experiment.yaml

Writes to /kaggle/working/:
  - models/model.onnx (or model.joblib fallback)
  - models/vectorizer_vocab.json
  - models/scaler_params.json (if applicable)
  - models/artifact_meta.json
  - results/classification_benchmark.json
  - results/dataset_audit.json
  - test_manifest.parquet
  - test_locators.parquet
  - split_meta.json
"""
from __future__ import annotations

import concurrent.futures
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path
from typing import Any

ON_KAGGLE = Path("/kaggle").is_dir()
WORK_DIR = Path("/kaggle/working") if ON_KAGGLE else Path("data/kaggle_local_work")
INPUT_DIR = Path("/kaggle/input")


def _find_input_file(filename: str) -> Path:
    matches = sorted(INPUT_DIR.rglob(filename))
    if not matches:
        raise FileNotFoundError(f"Could not find '{filename}' under {INPUT_DIR}")
    return matches[0]


def _bootstrap_package() -> Path:
    """Install dark_data_lab + training extras on Kaggle; return config path."""
    if ON_KAGGLE:
        import importlib
        import tarfile

        pkg_pyproject = _find_input_file("pyproject.toml")
        src_root = pkg_pyproject.parent
        local_pkg = Path("/tmp/_ddl_pkg")
        if local_pkg.exists():
            shutil.rmtree(local_pkg)
        local_pkg.mkdir(parents=True, exist_ok=True)
        for item in src_root.iterdir():
            dest = local_pkg / item.name
            if item.is_dir():
                shutil.copytree(item, dest)
            elif item.suffix == ".tar":
                with tarfile.open(item, "r:*") as tf:
                    tf.extractall(local_pkg, filter="data")
            else:
                shutil.copy2(item, dest)

        subprocess.run(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "-q",
                "pypdf>=4.0",
                "onnxruntime>=1.17",
                "codecarbon>=2.3",
                "shap>=0.44",
                "skl2onnx>=1.16",
                "onnxmltools>=1.12",
            ],
            check=True,
        )
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", "--no-deps", str(local_pkg)],
            check=True,
        )
        src_dir = str(local_pkg / "src")
        if src_dir not in sys.path:
            sys.path.insert(0, src_dir)
        git_commit_file = local_pkg / "git_commit.txt"
        if git_commit_file.is_file():
            commit_val = git_commit_file.read_text(encoding="utf-8").strip()
            if commit_val and commit_val.lower() != "unknown":
                os.environ["DDL_GIT_COMMIT"] = commit_val
        importlib.invalidate_caches()
        return local_pkg / "config" / "experiment.yaml"

    repo_root = Path(__file__).resolve().parent.parent
    if str(repo_root / "src") not in sys.path:
        sys.path.insert(0, str(repo_root / "src"))
    return repo_root / "config" / "experiment.yaml"


def _hash_pick(key: str, seed: int) -> int:
    h = hashlib.blake2b(f"{seed}:{key}".encode("utf-8"), digest_size=4).digest()
    return int.from_bytes(h, "big")


def _fetch_pdf(url: str, timeout_sec: int) -> bytes | None:
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "dark-data-lab/2.0 (academic research)"})
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            if resp.status != 200:
                return None
            data = resp.read()
            if data[:4] != b"%PDF":
                return None
            return data
    except Exception:
        return None


def _build_enron_records(
    emails_csv: Path,
    *,
    max_records: int,
    read_window_bytes: int,
    seed: int,
) -> tuple[list[dict[str, Any]], dict[str, str], list[dict[str, Any]]]:
    from dark_data_lab.dataset_split import (
        classify_enron_folder,
        enron_extension_for_body,
        format_enron_bytes,
        parse_enron_message,
        sha256_bytes,
    )
    from dark_data_lab.features import extract_text_from_bytes

    csv.field_size_limit(min(sys.maxsize, 10_000_000))
    per_class_cap = max(1, max_records // 3)
    counts = {"white": 0, "grey": 0, "dark": 0}
    seen_body_hash: dict[str, str] = {}
    records: list[dict[str, Any]] = []
    texts: dict[str, str] = {}
    locators: list[dict[str, Any]] = []

    with emails_csv.open("r", encoding="utf-8", errors="ignore", newline="") as fh:
        reader = csv.DictReader(fh)
        for row_idx, row in enumerate(reader):
            if all(v >= per_class_cap for v in counts.values()):
                break
            raw_msg = row.get("message") or ""
            parsed = parse_enron_message(raw_msg)
            if parsed is None:
                continue
            label, subtype = classify_enron_folder(parsed["x_folder"])
            body_key = hashlib.sha256(
                " ".join(parsed["body"].lower().split()).encode("utf-8", errors="ignore")
            ).hexdigest()
            is_dup = body_key in seen_body_hash
            if is_dup and label != "white":
                label = "dark"
                subtype = "rot_duplicate"
            if counts[label] >= per_class_cap:
                continue
            # Keep authentic cross-mailbox duplicates unconditionally; stride only unique rows
            # to spread across all mailboxes without discarding real duplicate groups.
            if not is_dup and _hash_pick(f"enron:{row_idx}", seed) % 10 >= 8:
                continue

            seen_body_hash.setdefault(body_key, f"enron_{row_idx}")
            file_id = f"enron_{row_idx}"
            ext = enron_extension_for_body(body_key)
            payload = format_enron_bytes(raw_msg, ext)
            if not payload:
                continue
            digest = sha256_bytes(payload)
            counts[label] += 1

            records.append(
                {
                    "file_id": file_id,
                    "rel_path": f"enron/{row_idx // 1000:04d}/{file_id}{ext}",
                    "source_dataset": "enron",
                    "extension": ext,
                    "size_bytes": len(payload),
                    "created_ts": parsed["created_ts"],
                    "last_access_ts": parsed["created_ts"],
                    "history_access_count": 0,  # filled strictly below T_split_enron after split
                    "future_access_count": 0,
                    "sha256": digest,
                    "is_duplicate": bool(is_dup),
                    "is_superseded": False,
                    "ground_truth_label": label,
                    "dark_subtype": subtype,
                    "_subject_norm": parsed["subject_norm"],
                }
            )
            # Hash-sample text extraction uniformly across all mailboxes (no alphabetical skew)
            # while bounding RAM usage cleanly for Kaggle CPU workers.
            if _hash_pick(f"enron_txt:{file_id}", seed) % 10 < 4:
                texts[file_id] = extract_text_from_bytes(payload, ext, read_window_bytes=read_window_bytes)
            locators.append(
                {
                    "file_id": file_id,
                    "source_dataset": "enron",
                    "locator_kind": "enron_csv_row",
                    "locator_value": str(row_idx),
                    "extension": ext,
                }
            )

    # Compute history_access_count strictly from earlier emails sharing normalized subject
    # (no future timestamps leak into any row's thread count!).
    subj_seen: dict[str, int] = {}
    for rec in sorted(records, key=lambda r: (r["created_ts"], r["file_id"])):
        sn = rec.pop("_subject_norm")
        if sn:
            rec["history_access_count"] = subj_seen.get(sn, 0)
            subj_seen[sn] = subj_seen.get(sn, 0) + 1

    print(f"[enron] collected {len(records)} records: {counts}")
    return records, texts, locators


def _build_zanbil_records(
    access_log: Path,
    *,
    max_lines: int,
    max_segments: int,
    max_sample_lines: int,
    history_fraction: float,
    read_window_bytes: int,
    seed: int,
) -> tuple[list[dict[str, Any]], dict[str, str], list[dict[str, Any]]]:
    from dark_data_lab.dataset_split import (
        format_zanbil_bytes,
        label_zanbil_segment,
        parse_nginx_line,
        sha256_bytes,
        zanbil_extension_for_key,
    )
    from dark_data_lab.features import extract_text_from_bytes

    # Pass 1: find time range across first max_lines parsed entries using sparse sampling.
    ts_samples: list[float] = []
    parsed_count = 0
    with access_log.open("r", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            parsed = parse_nginx_line(line)
            if parsed is None:
                continue
            parsed_count += 1
            if parsed_count % 50 == 0:
                ts_samples.append(parsed[0])
            if parsed_count >= max_lines:
                break
    if not ts_samples:
        raise RuntimeError(f"No valid Nginx lines parsed from {access_log}")
    ts_samples.sort()
    t_hist = ts_samples[int(len(ts_samples) * history_fraction)]
    print(f"[zanbil] pass 1 parsed={parsed_count}, T_hist={t_hist:.0f}")

    # Pass 2: aggregate history (< T_hist) and future (>= T_hist) strictly separately.
    stats: dict[str, dict[str, Any]] = {}
    scanned = 0
    with access_log.open("r", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            parsed = parse_nginx_line(line)
            if parsed is None:
                continue
            scanned += 1
            ts, raw_path, _status, _b = parsed
            key = raw_path[:180]
            if ts < t_hist:
                entry = stats.get(key)
                if entry is None:
                    if len(stats) >= max_segments * 8:
                        continue
                    stats[key] = {
                        "hist_hits": 1,
                        "fut_hits": 0,
                        "first_ts": ts,
                        "last_hist_ts": ts,
                        "samples": [line.strip()],
                    }
                else:
                    entry["hist_hits"] += 1
                    if ts < entry["first_ts"]:
                        entry["first_ts"] = ts
                    if ts > entry["last_hist_ts"]:
                        entry["last_hist_ts"] = ts
                    if len(entry["samples"]) < max_sample_lines:
                        entry["samples"].append(line.strip())
            else:
                entry = stats.get(key)
                if entry is not None:
                    entry["fut_hits"] += 1
            if scanned >= max_lines:
                break

    per_class_cap = max(1, max_segments // 3)
    counts = {"white": 0, "grey": 0, "dark": 0}
    seen_sha: set[str] = set()
    records: list[dict[str, Any]] = []
    texts: dict[str, str] = {}
    locators: list[dict[str, Any]] = []

    keys_sorted = sorted(stats.keys(), key=lambda k: _hash_pick(f"zanbil:{k}", seed))
    for idx, key in enumerate(keys_sorted):
        if all(v >= per_class_cap for v in counts.values()):
            break
        entry = stats[key]
        label, subtype = label_zanbil_segment(entry["hist_hits"], entry["fut_hits"])
        if counts[label] >= per_class_cap:
            continue
        file_id = f"zanbil_{idx}"
        ext = zanbil_extension_for_key(key)
        payload = format_zanbil_bytes(
            resource_path=key,
            extension=ext,
            sample_lines=entry["samples"],
            history_hits=entry["hist_hits"],
            first_ts=entry["first_ts"],
            last_hist_ts=entry["last_hist_ts"],
        )
        digest = sha256_bytes(payload)
        is_dup = digest in seen_sha
        seen_sha.add(digest)
        counts[label] += 1

        records.append(
            {
                "file_id": file_id,
                "rel_path": f"zanbil/{idx // 1000:04d}/{file_id}{ext}",
                "source_dataset": "zanbil",
                "extension": ext,
                "size_bytes": len(payload),
                "created_ts": entry["first_ts"],
                "last_access_ts": entry["last_hist_ts"],
                "history_access_count": int(entry["hist_hits"]),
                "future_access_count": int(entry["fut_hits"]),
                "sha256": digest,
                "is_duplicate": bool(is_dup),
                "is_superseded": False,
                "ground_truth_label": label,
                "dark_subtype": subtype,
            }
        )
        texts[file_id] = extract_text_from_bytes(payload, ext, read_window_bytes=read_window_bytes)
        locators.append(
            {
                "file_id": file_id,
                "source_dataset": "zanbil",
                "locator_kind": "zanbil_resource_path",
                "locator_value": key,
                "extension": ext,
                "t_hist": float(t_hist),
            }
        )

    print(f"[zanbil] collected {len(records)} segments: {counts}")
    return records, texts, locators


def _build_arxiv_records(
    meta_json: Path,
    *,
    max_papers: int,
    max_train_pdfs: int,
    pdf_workers: int,
    pdf_timeout_sec: int,
    gcs_base: str,
    read_window_bytes: int,
    seed: int,
) -> tuple[list[dict[str, Any]], dict[str, str], list[dict[str, Any]]]:
    from dark_data_lab.dataset_split import (
        build_arxiv_pdf_url,
        format_arxiv_metadata_bytes,
        is_modern_arxiv_id,
        label_arxiv_version,
        parse_rfc2822_ts,
        sha256_bytes,
    )
    from dark_data_lab.features import extract_text_from_bytes

    papers: list[dict[str, Any]] = []
    max_ts_seen = 0.0
    # Deterministic uniform hash sampling across the full 2007-2026 snapshot.
    sample_threshold = 160_000_000  # ~3.7% of 2^32 across modern multi-version papers
    with meta_json.open("r", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            if len(papers) >= max_papers:
                break
            try:
                paper = json.loads(line)
            except ValueError:
                continue
            pid = str(paper.get("id", "")).strip()
            if not is_modern_arxiv_id(pid):
                continue
            versions = paper.get("versions") or []
            if len(versions) < 2:
                continue
            if _hash_pick(f"arxiv:{pid}", seed) > sample_threshold:
                continue
            parsed_vs = []
            for v in versions:
                ts = parse_rfc2822_ts(v.get("created"))
                if ts is not None:
                    parsed_vs.append((v, ts))
                    if ts > max_ts_seen:
                        max_ts_seen = ts
            if len(parsed_vs) < 2:
                continue
            papers.append({"paper": paper, "parsed_vs": parsed_vs})

    if not papers:
        raise RuntimeError(f"No multi-version modern arXiv papers sampled from {meta_json}")

    # Emit v1 (superseded -> dark) and v_latest (white or grey) per paper.
    candidates: list[dict[str, Any]] = []
    for item in papers:
        paper = item["paper"]
        parsed_vs = item["parsed_vs"]
        pid = str(paper["id"]).strip()
        total_v = len(parsed_vs)
        chosen = [(0, parsed_vs[0]), (total_v - 1, parsed_vs[-1])]
        for idx0, (v_entry, ts) in chosen:
            label, subtype, is_sup = label_arxiv_version(
                version_idx_1based=idx0 + 1,
                total_versions=total_v,
                created_ts=ts,
                ref_ts=max_ts_seen,
            )
            ver = str(v_entry.get("version", f"v{idx0 + 1}")).strip()
            file_id = f"arxiv_{pid.replace('.', '_')}_{ver}"
            # Key ext preference by paper ID so v1 and v_latest keep matched formats on disk.
            h = _hash_pick(f"arxiv_ext:{pid}", seed) % 10
            ext_pref = ".pdf" if h < 6 else (".tex" if h < 8 else ".json")
            url = build_arxiv_pdf_url(pid, ver, gcs_base)
            candidates.append(
                {
                    "file_id": file_id,
                    "paper": paper,
                    "v_entry": v_entry,
                    "pid": pid,
                    "ver": ver,
                    "url": url,
                    "ext_pref": ext_pref,
                    "created_ts": ts,
                    "history_access_count": idx0,  # prior revisions seen before this revision
                    "is_superseded": is_sup,
                    "label": label,
                    "subtype": subtype,
                }
            )

    # Fetch bounded set of real PDFs uniformly spread across classes & years.
    pdf_candidates = [c for c in candidates if c["ext_pref"] == ".pdf"]
    pdf_candidates.sort(key=lambda c: _hash_pick(f"pdf_fetch:{c['file_id']}", seed))
    pdf_targets = pdf_candidates[:max_train_pdfs]
    pdf_bytes_map: dict[str, bytes] = {}
    if pdf_targets:
        print(f"[arxiv] fetching up to {len(pdf_targets)} real PDFs from GCS mirror ({pdf_workers} workers)...")
        with concurrent.futures.ThreadPoolExecutor(max_workers=pdf_workers) as pool:
            futs = {pool.submit(_fetch_pdf, c["url"], pdf_timeout_sec): c["file_id"] for c in pdf_targets}
            for fut in concurrent.futures.as_completed(futs):
                fid = futs[fut]
                data = fut.result()
                if data:
                    pdf_bytes_map[fid] = data
        print(f"[arxiv] fetched {len(pdf_bytes_map)}/{len(pdf_targets)} PDFs successfully")

    records: list[dict[str, Any]] = []
    texts: dict[str, str] = {}
    locators: list[dict[str, Any]] = []
    seen_sha: set[str] = set()
    counts = {"white": 0, "grey": 0, "dark": 0}

    for idx, c in enumerate(candidates):
        fid = c["file_id"]
        if fid in pdf_bytes_map:
            ext = ".pdf"
            payload = pdf_bytes_map[fid]
            pdf_fetched = True
        else:
            ext = c["ext_pref"] if c["ext_pref"] != ".pdf" else ".json"
            payload = format_arxiv_metadata_bytes(c["paper"], c["v_entry"], ext)
            pdf_fetched = False

        digest = sha256_bytes(payload)
        is_dup = digest in seen_sha
        seen_sha.add(digest)
        counts[c["label"]] += 1

        records.append(
            {
                "file_id": fid,
                "rel_path": f"arxiv/{idx // 1000:04d}/{fid}{ext}",
                "source_dataset": "arxiv",
                "extension": ext,
                "size_bytes": len(payload),
                "created_ts": c["created_ts"],
                "last_access_ts": c["created_ts"],
                "history_access_count": int(c["history_access_count"]),
                "future_access_count": 0,
                "sha256": digest,
                "is_duplicate": bool(is_dup),
                "is_superseded": bool(c["is_superseded"]),
                "ground_truth_label": c["label"],
                "dark_subtype": c["subtype"],
            }
        )
        texts[fid] = extract_text_from_bytes(payload, ext, read_window_bytes=read_window_bytes)
        locators.append(
            {
                "file_id": fid,
                "source_dataset": "arxiv",
                "locator_kind": "arxiv_gcs_pdf" if c["ext_pref"] == ".pdf" else "arxiv_oai_meta",
                "locator_value": json.dumps(
                    {
                        "id": c["pid"],
                        "version": c["ver"],
                        "url": c["url"],
                        "pdf_fetched_train": pdf_fetched,
                    }
                ),
                "extension": ext,
            }
        )

    print(f"[arxiv] collected {len(records)} version records: {counts}")
    return records, texts, locators


def main() -> int:
    cfg_path = _bootstrap_package()
    import pandas as pd

    from dark_data_lab.config import load_config
    from dark_data_lab.dataset_split import (
        audit_manifest_overlap,
        build_manifest_df,
        recompute_is_duplicate,
        split_temporal_manifest,
    )
    from dark_data_lab.km_train import run_training

    WORK_DIR.mkdir(parents=True, exist_ok=True)
    models_out = WORK_DIR / "models"
    results_out = WORK_DIR / "results"
    models_out.mkdir(parents=True, exist_ok=True)
    results_out.mkdir(parents=True, exist_ok=True)

    cfg = load_config(cfg_path)
    lim = cfg.kaggle.train_limits
    seed = cfg.experiment.seeds[0]
    read_win = cfg.experiment.read_window_bytes

    emails_csv = _find_input_file("emails.csv")
    access_log = _find_input_file("access.log")
    arxiv_json = _find_input_file("arxiv-metadata-oai-snapshot.json")
    print(f"Found inputs:\n  enron={emails_csv}\n  zanbil={access_log}\n  arxiv={arxiv_json}")

    all_records: list[dict[str, Any]] = []
    all_texts: dict[str, str] = {}
    all_locators: list[dict[str, Any]] = []

    en_recs, en_txt, en_loc = _build_enron_records(
        emails_csv, max_records=lim.max_enron_records, read_window_bytes=read_win, seed=seed
    )
    all_records.extend(en_recs)
    all_texts.update(en_txt)
    all_locators.extend(en_loc)

    za_recs, za_txt, za_loc = _build_zanbil_records(
        access_log,
        max_lines=lim.max_zanbil_lines,
        max_segments=lim.max_zanbil_segments,
        max_sample_lines=lim.zanbil_max_sample_lines,
        history_fraction=cfg.corpus.zanbil_history_fraction,
        read_window_bytes=read_win,
        seed=seed,
    )
    all_records.extend(za_recs)
    all_texts.update(za_txt)
    all_locators.extend(za_loc)

    ax_recs, ax_txt, ax_loc = _build_arxiv_records(
        arxiv_json,
        max_papers=lim.max_arxiv_papers,
        max_train_pdfs=lim.max_train_arxiv_pdfs,
        pdf_workers=lim.pdf_fetch_workers,
        pdf_timeout_sec=lim.pdf_timeout_sec,
        gcs_base=cfg.kaggle.arxiv_gcs_base,
        read_window_bytes=read_win,
        seed=seed,
    )
    all_records.extend(ax_recs)
    all_texts.update(ax_txt)
    all_locators.extend(ax_loc)

    manifest_df = recompute_is_duplicate(build_manifest_df(all_records))
    audit_all = audit_manifest_overlap(manifest_df)
    split = split_temporal_manifest(manifest_df, quantile=cfg.corpus.t_split_quantile)
    train_df_clean = recompute_is_duplicate(split.train_df)
    test_df_clean = recompute_is_duplicate(split.test_df)
    audit_train = audit_manifest_overlap(train_df_clean)
    audit_test = audit_manifest_overlap(test_df_clean)

    # Save held-out test manifest & locators ONLY (never put training rows in test_manifest!).
    test_df_clean.to_parquet(WORK_DIR / "test_manifest.parquet", index=False)
    test_ids = set(test_df_clean["file_id"])
    test_loc_df = pd.DataFrame([loc for loc in all_locators if loc["file_id"] in test_ids])
    test_loc_df.to_parquet(WORK_DIR / "test_locators.parquet", index=False)

    split_meta = {
        "t_split_per_source": split.t_split_per_source,
        "ref_ts_per_source": split.ref_ts_per_source,
        "cross_split_organic_duplicates": split.cross_split_organic_duplicates,
        "n_train": int(len(train_df_clean)),
        "n_test": int(len(test_df_clean)),
    }
    with (WORK_DIR / "split_meta.json").open("w", encoding="utf-8") as fh:
        json.dump(split_meta, fh, indent=2)
    with (results_out / "dataset_audit.json").open("w", encoding="utf-8") as fh:
        json.dump({"all": audit_all, "train": audit_train, "test": audit_test, "split": split_meta}, fh, indent=2)

    train_with_text = train_df_clean[train_df_clean["file_id"].isin(all_texts)].reset_index(drop=True)
    train_texts = [all_texts[fid] for fid in train_with_text["file_id"].tolist()]
    out = run_training(
        cfg=cfg,
        train_df=train_with_text,
        texts=train_texts,
        ref_ts_per_source=split.ref_ts_per_source,
        t_split_per_source=split.t_split_per_source,
        output_models_dir=models_out,
        output_results_dir=results_out,
        enable_codecarbon=True,
    )

    print("=== KAGGLE TRAINING COMPLETE ===")
    print(f"Best model : {out['benchmark']['best_ablation']} / {out['benchmark']['best_model']}")
    print(f"Artifact   : {out['artifact_meta']['artifact_filename']} ({out['artifact_meta']['artifact_format']})")
    print(f"SHA-256    : {out['artifact_meta']['model_artifact_sha256']}")
    print(f"CodeCarbon : {out['artifact_meta']['codecarbon']}")
    print(f"Test rows  : {len(split.test_df)} | Train rows: {len(split.train_df)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
