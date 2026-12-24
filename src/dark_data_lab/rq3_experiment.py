"""Fair five-policy RQ3 lifecycle engine with cross-directory dedup and net carbon.

Policies (each executed independently on a clean snapshot-isolated datastore):
  - P1_ttl5           : Delete age > 5 yr (per-source epoch).
  - P2_ttl5_dedup     : Cross-dir SHA-256 + byte-verified dedup using observable
                        metadata only (never inspects ground_truth_label), then
                        delete survivors age > 5 yr (per-source epoch).
  - P3_ttl3_cold_noml : Cross-dir dedup, delete age > 5 yr, migrate 3 yr < age <= 5 yr
                        to cold archive (R_c = 1), per-source epoch.
  - P4_ml_dedup_cold  : Cross-dir dedup, delete ML high-conf ROT (prob_dark >= theta_high),
                        migrate uncertain ROT (theta_mid <= prob_dark < theta_high) and
                        aged non-ROT (age > 3 yr per-source epoch) to cold archive (R_c = 1).
  - P5_oracle         : Delete true ROT (rot_duplicate, rot_superseded, rot_deleted,
                        rot_obsolete), migrate true cold_salvageable to cold archive,
                        zero false deletions.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import time
from pathlib import Path
from typing import Any

import pandas as pd

from dark_data_lab.config import ExperimentConfig, build_repro_metadata, load_config
from dark_data_lab.energy_meter import EnergyMeter
from dark_data_lab.power_model import compute_four_tier_net_carbon, compute_net_carbon

POLICIES: tuple[str, ...] = (
    "P1_ttl5",
    "P2_ttl5_dedup",
    "P3_ttl3_cold_noml",
    "P4_ml_dedup_cold",
    "P5_oracle",
)

TRUE_ROT_SUBTYPES: frozenset[str] = frozenset(
    {"rot_duplicate", "rot_superseded", "rot_deleted", "rot_obsolete"}
)

SECONDS_PER_YEAR = 365.25 * 86400.0


def _files_identical(a: Path, b: Path) -> bool:
    try:
        with a.open("rb") as fa, b.open("rb") as fb:
            while True:
                ba = fa.read(1 << 20)
                bb = fb.read(1 << 20)
                if ba != bb:
                    return False
                if not ba:
                    return True
    except OSError:
        return False


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _keeper_priority(row: dict[str, Any]) -> tuple[int, float, float, str]:
    """Observable-only keeper priority (zero oracle leakage).

    Ranks duplicate keepers strictly by observable filesystem/history metadata:
    ``(history_access_count, last_access_ts, created_ts, file_id)``.
    Never inspects ``ground_truth_label`` or ``dark_subtype``.
    """
    return (
        int(row.get("history_access_count", 0) or 0),
        float(row.get("last_access_ts", row["created_ts"])),
        float(row["created_ts"]),
        str(row["file_id"]),
    )


def _cross_dir_dedup(
    df: pd.DataFrame,
    ds_root: Path,
) -> tuple[set[str], int, int]:
    """Cross-directory byte-verified dedup across entire datastore (zero oracle leakage).

    Always retains the copy ranking highest on observable metadata
    (:func:`_keeper_priority`). Hashes size-colliding candidates once in
    ``rel_path`` order for HDD/filesystem locality (identical results, far fewer
    random seeks) and performs byte-for-byte verification on digest matches.
    Returns ``(removed_ids, dedup_bytes, dedup_count)``.
    """
    by_size: dict[int, list[dict[str, Any]]] = {}
    for rec in df.to_dict(orient="records"):
        by_size.setdefault(int(rec["size_bytes"]), []).append(rec)

    # Collect only files belonging to colliding size_bytes buckets and sweep in
    # rel_path order so physical disk reads stay sequential.
    candidates: list[dict[str, Any]] = []
    for group in by_size.values():
        if len(group) >= 2:
            candidates.extend(group)
    candidates.sort(key=lambda r: str(r["rel_path"]))

    digests: dict[str, str] = {}
    for rec in candidates:
        p = ds_root / str(rec["rel_path"])
        try:
            digests[str(rec["file_id"])] = _sha256_file(p)
        except OSError:
            continue

    removed_ids: set[str] = set()
    dedup_bytes = 0
    dedup_count = 0

    for size, group in by_size.items():
        if len(group) < 2:
            continue
        group_with_digest = [r for r in group if str(r["file_id"]) in digests]
        if len(group_with_digest) < 2:
            continue
        group_with_digest.sort(key=_keeper_priority, reverse=True)
        keepers: dict[str, tuple[Path, dict[str, Any]]] = {}
        for rec in group_with_digest:
            fid = str(rec["file_id"])
            digest = digests[fid]
            p = ds_root / str(rec["rel_path"])
            first = keepers.get(digest)
            if first is None:
                keepers[digest] = (p, rec)
                continue
            first_path, _first_rec = first
            if _files_identical(first_path, p):
                try:
                    p.unlink()
                except OSError:
                    continue
                removed_ids.add(fid)
                dedup_bytes += size
                dedup_count += 1
    return removed_ids, dedup_bytes, dedup_count


def _write_exporter_state(state_path: Path | None, payload: dict[str, Any]) -> None:
    if state_path is None:
        return
    try:
        state_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload), encoding="utf-8")
        tmp.replace(state_path)
    except OSError:
        pass


def _load_artifact_meta(artifact_meta_path: Path) -> dict[str, Any]:
    if not artifact_meta_path.is_file():
        return {}
    try:
        data = json.loads(artifact_meta_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError, TypeError):
        return {}


def _load_training_co2_kg(artifact_meta: dict[str, Any]) -> float:
    return float(artifact_meta.get("codecarbon", {}).get("emissions_kg_co2", 0.0) or 0.0)


def _resolve_ref_ts_per_source(
    artifact_meta: dict[str, Any],
    full_df: pd.DataFrame,
    *,
    ref_ts_scalar: float | None = None,
    ref_ts_per_source_override: dict[str, float] | None = None,
) -> dict[str, float]:
    """Resolve TTL reference epoch strictly per ``source_dataset``."""
    sources = sorted(full_df["source_dataset"].astype(str).unique().tolist())
    if ref_ts_per_source_override is not None:
        base = {str(k): float(v) for k, v in ref_ts_per_source_override.items()}
        for src in sources:
            if src not in base:
                base[src] = float(full_df.loc[full_df["source_dataset"] == src, "created_ts"].max())
        return base
    if ref_ts_scalar is not None:
        val = float(ref_ts_scalar)
        return {src: val for src in sources}
    meta_refs = artifact_meta.get("ref_ts_per_source") or {}
    resolved: dict[str, float] = {}
    for src in sources:
        if src in meta_refs:
            resolved[src] = float(meta_refs[src])
        else:
            resolved[src] = float(full_df.loc[full_df["source_dataset"] == src, "created_ts"].max())
    return resolved


def _load_infer_energy_joules(results_dir: Path) -> float:
    p = results_dir / "inference_metrics.json"
    if not p.is_file():
        return 0.0
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        # Prefer real host Intel RAPL reading when present.
        if "host_intel_rapl" in data:
            return float(data["host_intel_rapl"].get("energy_joules", 0.0) or 0.0)
        return float(data.get("energy", {}).get("energy_joules", 0.0) or 0.0)
    except (OSError, ValueError, TypeError):
        return 0.0


def run_policy(
    *,
    cfg: ExperimentConfig,
    policy: str,
    seed: int,
    datastore_dir: Path | None = None,
    cold_archive_dir: Path | None = None,
    results_dir: Path | None = None,
    artifact_meta_path: Path | None = None,
    sample_fraction: float = 0.80,
    ref_ts: float | None = None,
    ref_ts_per_source: dict[str, float] | None = None,
    external_energy_joules: float | None = None,
    external_mode: str | None = None,
    state_file: Path | None = None,
    clear_cold: bool = True,
) -> dict[str, Any]:
    if policy not in POLICIES:
        raise ValueError(f"Unknown policy '{policy}'; expected one of {POLICIES}")
    if not (0.0 < sample_fraction <= 1.0):
        raise ValueError(f"sample_fraction must be in (0, 1], got {sample_fraction}")

    ds_root = datastore_dir or cfg.paths.datastore_dir
    cold_root = cold_archive_dir or cfg.paths.cold_archive_dir
    res_root = results_dir or cfg.paths.results_dir
    meta_path = artifact_meta_path or cfg.paths.artifact_meta_path
    artifact_meta = _load_artifact_meta(meta_path)

    man_path = ds_root / "manifest.parquet"
    preds_path = res_root / "classification_results.parquet"
    if not man_path.is_file():
        raise FileNotFoundError(f"Missing manifest: {man_path}")

    full_df = pd.read_parquet(man_path)
    if preds_path.is_file():
        preds_df = pd.read_parquet(preds_path)[["file_id", "prob_dark", "predicted_label", "tier"]]
        full_df = full_df.merge(preds_df, on="file_id", how="left")
    else:
        if policy == "P4_ml_dedup_cold":
            raise FileNotFoundError(f"Policy {policy} requires predictions at {preds_path}")
        full_df["prob_dark"] = 0.0
        full_df["predicted_label"] = "grey"
        full_df["tier"] = "salvageable"

    # Paired stratified slice for the given seed (same exact file_ids across P1-P5 for a seed!).
    if sample_fraction < 1.0:
        parts = []
        for _cls, grp in full_df.groupby("ground_truth_label", sort=True):
            n_take = max(1, int(round(len(grp) * sample_fraction)))
            parts.append(grp.sample(n=min(len(grp), n_take), random_state=seed))
        df = pd.concat(parts, ignore_index=True)
    else:
        df = full_df.copy()

    # Per-source TTL evaluation epochs (never judge Enron 2002 / Zanbil 2019 against arXiv 2026).
    eff_ref_ts_map = _resolve_ref_ts_per_source(
        artifact_meta,
        full_df,
        ref_ts_scalar=ref_ts,
        ref_ts_per_source_override=ref_ts_per_source,
    )
    ttl_del_cutoffs = {
        src: ref - cfg.experiment.ttl_delete_years * SECONDS_PER_YEAR
        for src, ref in eff_ref_ts_map.items()
    }
    ttl_cold_cutoffs = {
        src: ref - cfg.experiment.ttl_cold_years * SECONDS_PER_YEAR
        for src, ref in eff_ref_ts_map.items()
    }

    # Prefer validation-selected operating thresholds from models/artifact_meta.json.
    theta_high = float(artifact_meta.get("chosen_theta_high", cfg.experiment.chosen_theta_high))
    theta_mid = float(artifact_meta.get("chosen_theta_mid", cfg.experiment.chosen_theta_mid))

    if clear_cold and cold_root.exists():
        for child in cold_root.iterdir():
            if child.is_dir():
                shutil.rmtree(child)
            else:
                child.unlink()
    cold_root.mkdir(parents=True, exist_ok=True)

    baseline_total_bytes = int(df["size_bytes"].sum())
    baseline_white_count = int((df["ground_truth_label"] == "white").sum())
    baseline_white_bytes = int(df.loc[df["ground_truth_label"] == "white", "size_bytes"].sum())
    baseline_grey_bytes = int(df.loc[df["ground_truth_label"] == "grey", "size_bytes"].sum())
    baseline_dark_bytes = int(df.loc[df["ground_truth_label"] == "dark", "size_bytes"].sum())
    baseline_salv_count = int((df["dark_subtype"] == "cold_salvageable").sum())

    _write_exporter_state(
        state_file,
        {
            "policy": policy,
            "seed": seed,
            "phase": "running",
            "tier_bytes": {
                "white": baseline_white_bytes,
                "grey": baseline_grey_bytes,
                "dark": baseline_dark_bytes,
                "cold": 0,
            },
            "migration_throughput_mb_s": 0.0,
            "energy_joules": 0.0,
            "co2_net_saved_kg_yr": 0.0,
        },
    )

    dedup_removed: set[str] = set()
    bytes_dedup = 0
    dedup_count = 0
    bytes_deleted = 0
    bytes_cold_migrated = 0
    dark_bytes_cold = 0
    fd_white_count = 0
    fd_white_bytes = 0
    fd_salv_count = 0
    fd_salv_bytes = 0
    fc_white_count = 0
    fc_white_bytes = 0
    fc_grey_count = 0
    fc_grey_bytes = 0
    deleted_ids: set[str] = set()
    migrated_ids: set[str] = set()
    mig_wall_s = 0.0

    with EnergyMeter(
        cfg.energy,
        phase_name=f"{policy}_seed{seed}",
        external_energy_joules=external_energy_joules,
        external_mode=external_mode,
    ) as meter:
        if policy in ("P2_ttl5_dedup", "P3_ttl3_cold_noml", "P4_ml_dedup_cold"):
            dedup_removed, bytes_dedup, dedup_count = _cross_dir_dedup(df, ds_root)

        survivors = df[~df["file_id"].isin(dedup_removed)].copy()

        mig_t0 = time.perf_counter()
        for rec in survivors.to_dict(orient="records"):
            fid = str(rec["file_id"])
            src = str(rec["source_dataset"])
            fpath = ds_root / str(rec["rel_path"])
            if not fpath.is_file():
                continue
            size = int(rec["size_bytes"])
            # Read authentic file mtime preserved by os.utime().
            try:
                mtime = float(os.stat(fpath).st_mtime)
            except OSError:
                mtime = float(rec["created_ts"])
            ttl_del_cutoff = ttl_del_cutoffs[src]
            ttl_cold_cutoff = ttl_cold_cutoffs[src]
            prob_dark = float(rec.get("prob_dark") or 0.0)

            action = "keep"
            if policy == "P1_ttl5":
                if mtime < ttl_del_cutoff:
                    action = "delete"
            elif policy == "P2_ttl5_dedup":
                if mtime < ttl_del_cutoff:
                    action = "delete"
            elif policy == "P3_ttl3_cold_noml":
                if mtime < ttl_del_cutoff:
                    action = "delete"
                elif mtime < ttl_cold_cutoff:
                    action = "cold"
            elif policy == "P4_ml_dedup_cold":
                if prob_dark >= theta_high:
                    action = "delete"
                elif prob_dark >= theta_mid or mtime < ttl_cold_cutoff:
                    action = "cold"
            elif policy == "P5_oracle":
                # ground_truth_label / dark_subtype inspected ONLY inside P5_oracle.
                label_o = str(rec["ground_truth_label"])
                subtype_o = str(rec["dark_subtype"])
                if label_o == "dark" and subtype_o in TRUE_ROT_SUBTYPES:
                    action = "delete"
                elif label_o == "dark" and subtype_o == "cold_salvageable":
                    action = "cold"

            # Post-action accounting reads ground truth strictly for evaluation metrics.
            if action == "delete":
                try:
                    fpath.unlink()
                except OSError:
                    continue
                deleted_ids.add(fid)
                bytes_deleted += size
                label_eval = str(rec["ground_truth_label"])
                subtype_eval = str(rec["dark_subtype"])
                if label_eval == "white":
                    fd_white_count += 1
                    fd_white_bytes += size
                if subtype_eval == "cold_salvageable":
                    fd_salv_count += 1
                    fd_salv_bytes += size
            elif action == "cold":
                dest = cold_root / str(rec["rel_path"])
                dest.parent.mkdir(parents=True, exist_ok=True)
                try:
                    shutil.move(str(fpath), str(dest))
                except OSError:
                    continue
                migrated_ids.add(fid)
                bytes_cold_migrated += size
                label_eval = str(rec["ground_truth_label"])
                if label_eval == "dark":
                    dark_bytes_cold += size
                elif label_eval == "white":
                    fc_white_count += 1
                    fc_white_bytes += size
                elif label_eval == "grey":
                    fc_grey_count += 1
                    fc_grey_bytes += size
        mig_wall_s = max(0.0, time.perf_counter() - mig_t0)

    reading = meter.reading
    assert reading is not None

    hot_df = df[~df["file_id"].isin(dedup_removed | deleted_ids | migrated_ids)]
    bytes_remaining_hot = int(hot_df["size_bytes"].sum())
    bytes_remaining_white = int(hot_df.loc[hot_df["ground_truth_label"] == "white", "size_bytes"].sum())
    bytes_remaining_grey = int(hot_df.loc[hot_df["ground_truth_label"] == "grey", "size_bytes"].sum())
    bytes_remaining_dark = int(hot_df.loc[hot_df["ground_truth_label"] == "dark", "size_bytes"].sum())

    mig_mb_s = (bytes_cold_migrated / 1e6 / mig_wall_s) if (mig_wall_s > 0 and bytes_cold_migrated > 0) else 0.0

    # Carbon accounting: attribute Kaggle C_train + on-prem C_infer strictly to ML policy P4.
    # Pass ALL cold-migrated bytes (white + grey + dark) so every file on CT214 incurs R_c = 1.
    cloud_train_co2 = _load_training_co2_kg(artifact_meta) if policy == "P4_ml_dedup_cold" else 0.0
    ml_infer_joules = _load_infer_energy_joules(res_root) if policy == "P4_ml_dedup_cold" else 0.0
    total_overhead_joules = float(reading.energy_joules) + ml_infer_joules
    eff_corpus_tb = (baseline_total_bytes / 1e12) if baseline_total_bytes > 0 else 1e-6

    net_res = compute_net_carbon(
        baseline_dark_gb=baseline_dark_bytes / 1e9,
        remaining_dark_gb=bytes_remaining_dark / 1e9,
        cold_migrated_gb=bytes_cold_migrated / 1e9,
        pm=cfg.power_model,
        corpus_tb=eff_corpus_tb,
        cloud_train_co2_kg=cloud_train_co2,
        overhead_joules=total_overhead_joules,
    )

    white_fdr_frac = (fd_white_count / baseline_white_count) if baseline_white_count else 0.0
    salv_fdr_frac = (fd_salv_count / baseline_salv_count) if baseline_salv_count else 0.0
    four_tier_res = compute_four_tier_net_carbon(
        baseline_volumes_gb={
            "white": baseline_white_bytes / 1e9,
            "grey": baseline_grey_bytes / 1e9,
            "dark": baseline_dark_bytes / 1e9,
            "cold": 0.0,
        },
        post_volumes_gb={
            "white": bytes_remaining_white / 1e9,
            "grey": bytes_remaining_grey / 1e9,
            "dark": bytes_remaining_dark / 1e9,
            "cold": bytes_cold_migrated / 1e9,
        },
        pm=cfg.power_model,
        corpus_tb=eff_corpus_tb,
        cloud_train_co2_kg=cloud_train_co2,
        overhead_joules=total_overhead_joules,
        white_fdr_fraction=white_fdr_frac,
        salvageable_fdr_fraction=salv_fdr_frac,
        white_fdr_cap=cfg.experiment.white_fdr_cap,
        salvageable_fdr_cap=cfg.experiment.salvageable_fdr_cap,
    )

    white_fdr_cnt_pct = 100.0 * white_fdr_frac
    white_fdr_bytes_pct = (100.0 * fd_white_bytes / baseline_white_bytes) if baseline_white_bytes else 0.0
    salv_fdr_cnt_pct = 100.0 * salv_fdr_frac
    white_cold_fpr_cnt_pct = (100.0 * fc_white_count / baseline_white_count) if baseline_white_count else 0.0
    white_cold_fpr_bytes_pct = (100.0 * fc_white_bytes / baseline_white_bytes) if baseline_white_bytes else 0.0

    row: dict[str, Any] = {
        "policy": policy,
        "seed": int(seed),
        "sample_fraction": sample_fraction,
        "ref_ts_per_source": eff_ref_ts_map,
        "ttl_delete_cutoffs_per_source": ttl_del_cutoffs,
        "ttl_cold_cutoffs_per_source": ttl_cold_cutoffs,
        "chosen_theta_high": theta_high,
        "chosen_theta_mid": theta_mid,
        "n_files_baseline": int(len(df)),
        "bytes_baseline_total": baseline_total_bytes,
        "bytes_baseline_white": baseline_white_bytes,
        "bytes_baseline_grey": baseline_grey_bytes,
        "bytes_baseline_dark": baseline_dark_bytes,
        "dedup_removed_count": int(dedup_count),
        "bytes_deduplicated": int(bytes_dedup),
        "bytes_deleted": int(bytes_deleted),
        "bytes_cold_migrated": int(bytes_cold_migrated),
        "dark_bytes_cold_migrated": int(dark_bytes_cold),
        "bytes_remaining_hot": bytes_remaining_hot,
        "bytes_remaining_white": bytes_remaining_white,
        "bytes_remaining_grey": bytes_remaining_grey,
        "bytes_remaining_dark": bytes_remaining_dark,
        "dark_freed_or_cold_gb": round((baseline_dark_bytes - bytes_remaining_dark) / 1e9, 6),
        "false_deletions_white_count": int(fd_white_count),
        "false_deletions_white_bytes": int(fd_white_bytes),
        "white_fdr_count_pct": round(white_fdr_cnt_pct, 4),
        "white_fdr_bytes_pct": round(white_fdr_bytes_pct, 4),
        "false_deletions_salvageable_count": int(fd_salv_count),
        "false_deletions_salvageable_bytes": int(fd_salv_bytes),
        "salvageable_fdr_count_pct": round(salv_fdr_cnt_pct, 4),
        "false_cold_white_count": int(fc_white_count),
        "false_cold_white_bytes": int(fc_white_bytes),
        "white_cold_fpr_count_pct": round(white_cold_fpr_cnt_pct, 4),
        "white_cold_fpr_bytes_pct": round(white_cold_fpr_bytes_pct, 4),
        "false_cold_grey_count": int(fc_grey_count),
        "false_cold_grey_bytes": int(fc_grey_bytes),
        "safety_violation": bool(four_tier_res.safety_violation),
        "migration_wall_time_s": round(mig_wall_s, 6),
        "migration_throughput_mb_s": round(mig_mb_s, 4),
        "dedup_and_migration_joules": round(reading.energy_joules, 6),
        "energy_measurement_mode": reading.measurement_mode,
        "ml_inference_joules": round(ml_infer_joules, 6),
        "cloud_train_co2_kg": round(cloud_train_co2, 10),
        "net_carbon": net_res.to_dict(),
        "four_tier_carbon": four_tier_res.to_dict(),
        "repro_metadata": build_repro_metadata(cfg),
    }

    _write_exporter_state(
        state_file,
        {
            "policy": policy,
            "seed": seed,
            "phase": "complete",
            "tier_bytes": {
                "white": bytes_remaining_white,
                "grey": bytes_remaining_grey,
                "dark": bytes_remaining_dark,
                "cold": int(bytes_cold_migrated),
            },
            "migration_throughput_mb_s": round(mig_mb_s, 4),
            "energy_joules": round(reading.energy_joules, 6),
            "co2_net_saved_kg_yr": round(net_res.net_co2_saved_kg_yr, 6),
        },
    )
    return row


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run fair RQ3 lifecycle policy on isolated datastore.")
    parser.add_argument("--config", default="config/experiment.yaml")
    parser.add_argument("--policy", required=True, choices=list(POLICIES))
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--sample-fraction", type=float, default=0.80)
    parser.add_argument("--datastore", default=None)
    parser.add_argument("--cold-archive", default=None)
    parser.add_argument("--results-dir", default=None)
    parser.add_argument("--artifact-meta", default=None)
    parser.add_argument("--ref-ts", type=float, default=None)
    parser.add_argument("--ref-ts-json", default=None, help="Optional JSON mapping source_dataset -> ref_ts")
    parser.add_argument("--external-energy-joules", type=float, default=None)
    parser.add_argument("--external-mode", default=None)
    parser.add_argument("--state-file", default=None)
    parser.add_argument("--out-json", default=None)
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    ref_map = json.loads(args.ref_ts_json) if args.ref_ts_json else None
    res = run_policy(
        cfg=cfg,
        policy=args.policy,
        seed=args.seed,
        datastore_dir=Path(args.datastore) if args.datastore else None,
        cold_archive_dir=Path(args.cold_archive) if args.cold_archive else None,
        results_dir=Path(args.results_dir) if args.results_dir else None,
        artifact_meta_path=Path(args.artifact_meta) if args.artifact_meta else None,
        sample_fraction=args.sample_fraction,
        ref_ts=args.ref_ts,
        ref_ts_per_source=ref_map,
        external_energy_joules=args.external_energy_joules,
        external_mode=args.external_mode,
        state_file=Path(args.state_file) if args.state_file else None,
    )

    out_path = Path(args.out_json) if args.out_json else (cfg.paths.results_dir / f"rq3_{args.policy}_seed{args.seed}.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")

    nc = res["net_carbon"]
    print(
        f"[{args.policy} | seed={args.seed}] "
        f"dedup={res['bytes_deduplicated']/1e6:.2f}MB del={res['bytes_deleted']/1e6:.2f}MB "
        f"cold={res['bytes_cold_migrated']/1e6:.2f}MB | white_FDR={res['white_fdr_count_pct']:.2f}% "
        f"cold_FPR={res['white_cold_fpr_count_pct']:.2f}% violation={res['safety_violation']} | "
        f"net_CO2={nc['net_co2_saved_kg_yr']:.6f} kg/yr"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
