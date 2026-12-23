"""Regression tests for RQ3 per-source clocks, zero dedup leakage, and cold accounting."""
from __future__ import annotations

import datetime as dt
import json
import os
from pathlib import Path

import pandas as pd
import pytest

from dark_data_lab.config import load_config
from dark_data_lab.dataset_split import build_manifest_df, sha256_bytes
from dark_data_lab.power_model import compute_four_tier_net_carbon, tier_co2_breakdown_kg_yr
from dark_data_lab.rq3_experiment import _keeper_priority, run_policy

CONFIG_PATH = Path(__file__).resolve().parent.parent / "config" / "experiment.yaml"


def _ts(year: int, month: int = 6, day: int = 15) -> float:
    return float(dt.datetime(year, month, day, tzinfo=dt.timezone.utc).timestamp())


def _materialize_fixture(
    tmp_path: Path,
    entries: list[dict],
    *,
    preds: list[dict] | None = None,
    artifact_meta: dict | None = None,
) -> tuple[Path, Path, Path, Path]:
    ds_dir = tmp_path / "datastore"
    cold_dir = tmp_path / "cold"
    res_dir = tmp_path / "results"
    meta_path = tmp_path / "artifact_meta.json"
    ds_dir.mkdir(parents=True, exist_ok=True)
    cold_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)

    records = []
    for e in entries:
        payload = e["content"].encode("utf-8")
        fp = ds_dir / e["rel_path"]
        fp.parent.mkdir(parents=True, exist_ok=True)
        fp.write_bytes(payload)
        os.utime(fp, (e["created_ts"], e["created_ts"]))
        records.append(
            {
                "file_id": e["file_id"],
                "rel_path": e["rel_path"],
                "source_dataset": e["source_dataset"],
                "extension": Path(e["rel_path"]).suffix,
                "size_bytes": len(payload),
                "created_ts": float(e["created_ts"]),
                "last_access_ts": float(e.get("last_access_ts", e["created_ts"])),
                "history_access_count": int(e.get("history_access_count", 0)),
                "future_access_count": int(e.get("future_access_count", 0)),
                "sha256": sha256_bytes(payload),
                "is_duplicate": bool(e.get("is_duplicate", False)),
                "is_superseded": bool(e.get("is_superseded", False)),
                "ground_truth_label": e["ground_truth_label"],
                "dark_subtype": e.get("dark_subtype", "none"),
            }
        )
    df = build_manifest_df(records)
    df.to_parquet(ds_dir / "manifest.parquet", index=False)

    if preds is not None:
        pd.DataFrame(preds).to_parquet(res_dir / "classification_results.parquet", index=False)
    if artifact_meta is not None:
        meta_path.write_text(json.dumps(artifact_meta), encoding="utf-8")
    else:
        meta_path.write_text(json.dumps({}), encoding="utf-8")
    return ds_dir, cold_dir, res_dir, meta_path


def test_keeper_priority_invariant_to_ground_truth_label_flip():
    base = {
        "file_id": "enron_001",
        "history_access_count": 3,
        "last_access_ts": _ts(2002, 5, 1),
        "created_ts": _ts(2001, 1, 1),
        "ground_truth_label": "white",
        "dark_subtype": "none",
    }
    flipped_dark = {**base, "ground_truth_label": "dark", "dark_subtype": "rot_duplicate"}
    flipped_grey = {**base, "ground_truth_label": "grey", "dark_subtype": "none"}

    assert _keeper_priority(base) == _keeper_priority(flipped_dark)
    assert _keeper_priority(base) == _keeper_priority(flipped_grey)

    # Observable ranking: history_access_count > last_access_ts > created_ts > file_id.
    higher_hist = {**base, "history_access_count": 4, "last_access_ts": _ts(2000, 1, 1)}
    newer_access = {**base, "history_access_count": 3, "last_access_ts": _ts(2002, 6, 1)}
    assert _keeper_priority(higher_hist) > _keeper_priority(base)
    assert _keeper_priority(newer_access) > _keeper_priority(base)


def test_per_source_ttl_clocks_protect_recent_enron_and_zanbil_white_files(tmp_path: Path):
    cfg = load_config(CONFIG_PATH)
    ref_map = {
        "enron": _ts(2002, 12, 1),
        "zanbil": _ts(2019, 1, 23),
        "arxiv": _ts(2026, 12, 1),
    }
    entries = [
        {
            "file_id": "enron_white_recent",
            "rel_path": "enron/w_recent.eml",
            "source_dataset": "enron",
            "content": "recent enron white message",
            "created_ts": _ts(2002, 6, 1),
            "ground_truth_label": "white",
        },
        {
            "file_id": "enron_dark_old",
            "rel_path": "enron/d_old.eml",
            "source_dataset": "enron",
            "content": "old enron deleted message",
            "created_ts": _ts(1995, 1, 1),
            "ground_truth_label": "dark",
            "dark_subtype": "rot_deleted",
        },
        {
            "file_id": "zanbil_white_recent",
            "rel_path": "zanbil/w_recent.log",
            "source_dataset": "zanbil",
            "content": "recent zanbil live log",
            "created_ts": _ts(2019, 1, 20),
            "ground_truth_label": "white",
        },
        {
            "file_id": "arxiv_white_recent",
            "rel_path": "arxiv/w_recent.pdf",
            "source_dataset": "arxiv",
            "content": "recent arxiv live paper",
            "created_ts": _ts(2026, 6, 1),
            "ground_truth_label": "white",
        },
    ]
    preds = [
        {"file_id": e["file_id"], "prob_dark": 0.90 if "old" in e["file_id"] else 0.10, "predicted_label": "dark" if "old" in e["file_id"] else "white", "tier": "high_rot" if "old" in e["file_id"] else "salvageable"}
        for e in entries
    ]
    meta = {
        "ref_ts_per_source": ref_map,
        "chosen_theta_high": 0.70,
        "chosen_theta_mid": 0.60,
        "codecarbon": {"emissions_kg_co2": 0.004},
    }

    for pol in ("P1_ttl5", "P2_ttl5_dedup", "P3_ttl3_cold_noml", "P4_ml_dedup_cold"):
        sub = tmp_path / pol
        ds_dir, cold_dir, res_dir, meta_path = _materialize_fixture(sub, entries, preds=preds, artifact_meta=meta)
        out = run_policy(
            cfg=cfg,
            policy=pol,
            seed=7,
            datastore_dir=ds_dir,
            cold_archive_dir=cold_dir,
            results_dir=res_dir,
            artifact_meta_path=meta_path,
            sample_fraction=1.0,
        )
        assert out["false_deletions_white_count"] == 0, f"{pol} wrongly deleted recent white files!"
        assert out["white_fdr_count_pct"] == 0.0
        assert out["false_cold_white_count"] == 0, f"{pol} wrongly cold-migrated recent white files!"
        assert out["bytes_deleted"] > 0, f"{pol} failed to delete genuinely old enron_dark_old!"
        assert (ds_dir / "enron/w_recent.eml").is_file()
        assert (ds_dir / "zanbil/w_recent.log").is_file()
        assert (ds_dir / "arxiv/w_recent.pdf").is_file()
        assert not (ds_dir / "enron/d_old.eml").exists()


def test_white_cold_migration_tracks_fpr_and_charges_cold_residual(tmp_path: Path):
    cfg = load_config(CONFIG_PATH)
    entries = [
        {
            "file_id": "w_mis_cold",
            "rel_path": "arxiv/w_mis_cold.txt",
            "source_dataset": "arxiv",
            "content": "W" * 10000,
            "created_ts": _ts(2026, 6, 1),
            "ground_truth_label": "white",
        },
        {
            "file_id": "w_kept",
            "rel_path": "arxiv/w_kept.txt",
            "source_dataset": "arxiv",
            "content": "K" * 10000,
            "created_ts": _ts(2026, 6, 2),
            "ground_truth_label": "white",
        },
        {
            "file_id": "g_mis_cold",
            "rel_path": "arxiv/g_mis_cold.txt",
            "source_dataset": "arxiv",
            "content": "G" * 5000,
            "created_ts": _ts(2026, 6, 1),
            "ground_truth_label": "grey",
        },
        {
            "file_id": "d_cold",
            "rel_path": "arxiv/d_cold.txt",
            "source_dataset": "arxiv",
            "content": "D" * 2000,
            "created_ts": _ts(2026, 6, 1),
            "ground_truth_label": "dark",
            "dark_subtype": "cold_salvageable",
        },
    ]
    preds = [
        {"file_id": "w_mis_cold", "prob_dark": 0.65, "predicted_label": "dark", "tier": "uncertain_rot"},
        {"file_id": "w_kept", "prob_dark": 0.10, "predicted_label": "white", "tier": "salvageable"},
        {"file_id": "g_mis_cold", "prob_dark": 0.62, "predicted_label": "dark", "tier": "uncertain_rot"},
        {"file_id": "d_cold", "prob_dark": 0.64, "predicted_label": "dark", "tier": "uncertain_rot"},
    ]
    meta = {
        "ref_ts_per_source": {"arxiv": _ts(2026, 12, 1)},
        "chosen_theta_high": 0.70,
        "chosen_theta_mid": 0.60,
        "codecarbon": {"emissions_kg_co2": 0.0},
    }
    ds_dir, cold_dir, res_dir, meta_path = _materialize_fixture(tmp_path, entries, preds=preds, artifact_meta=meta)
    out = run_policy(
        cfg=cfg,
        policy="P4_ml_dedup_cold",
        seed=7,
        datastore_dir=ds_dir,
        cold_archive_dir=cold_dir,
        results_dir=res_dir,
        artifact_meta_path=meta_path,
        sample_fraction=1.0,
    )

    assert out["false_cold_white_count"] == 1
    assert out["false_cold_white_bytes"] == 10000
    assert out["white_cold_fpr_count_pct"] == pytest.approx(50.0)
    assert out["white_cold_fpr_bytes_pct"] == pytest.approx(50.0)
    assert out["false_cold_grey_count"] == 1
    assert out["false_cold_grey_bytes"] == 5000
    assert out["bytes_cold_migrated"] == 17000
    assert out["dark_bytes_cold_migrated"] == 2000

    _, _, expected_cold_all = tier_co2_breakdown_kg_yr("cold", 17000 / 1e9, cfg.power_model)
    _, _, dark_only_cold = tier_co2_breakdown_kg_yr("cold", 2000 / 1e9, cfg.power_model)
    assert out["net_carbon"]["cold_residual_co2_kg_yr"] == pytest.approx(expected_cold_all, abs=1e-7)
    assert out["net_carbon"]["cold_residual_co2_kg_yr"] > dark_only_cold
    assert out["four_tier_carbon"]["cold_residual_co2_kg_yr"] == pytest.approx(expected_cold_all, abs=1e-7)


def test_p2_dedup_without_oracle_beats_p1_and_uses_artifact_meta_thresholds(tmp_path: Path):
    cfg = load_config(CONFIG_PATH)
    entries = [
        {
            "file_id": "dup_keep",
            "rel_path": "enron/inbox/msg.eml",
            "source_dataset": "enron",
            "content": "identical body payload " * 100,
            "created_ts": _ts(2002, 1, 1),
            "last_access_ts": _ts(2002, 2, 1),
            "history_access_count": 5,
            "ground_truth_label": "white",
        },
        {
            "file_id": "dup_drop",
            "rel_path": "enron/deleted/msg.eml",
            "source_dataset": "enron",
            "content": "identical body payload " * 100,
            "created_ts": _ts(2002, 1, 1),
            "last_access_ts": _ts(2002, 1, 1),
            "history_access_count": 0,
            "ground_truth_label": "dark",
            "dark_subtype": "rot_duplicate",
            "is_duplicate": True,
        },
        {
            "file_id": "rot_thresh",
            "rel_path": "arxiv/rot.txt",
            "source_dataset": "arxiv",
            "content": "R" * 500,
            "created_ts": _ts(2026, 5, 1),
            "ground_truth_label": "dark",
            "dark_subtype": "rot_superseded",
        },
    ]
    preds = [
        {"file_id": "dup_keep", "prob_dark": 0.10, "predicted_label": "white", "tier": "salvageable"},
        {"file_id": "dup_drop", "prob_dark": 0.50, "predicted_label": "dark", "tier": "salvageable"},
        # Between artifact_meta chosen_theta_high (0.70) and YAML default (0.80):
        {"file_id": "rot_thresh", "prob_dark": 0.75, "predicted_label": "dark", "tier": "high_rot"},
    ]
    meta = {
        "ref_ts_per_source": {"enron": _ts(2002, 12, 1), "arxiv": _ts(2026, 12, 1)},
        "chosen_theta_high": 0.70,
        "chosen_theta_mid": 0.60,
        "codecarbon": {"emissions_kg_co2": 0.0},
    }

    p1_dir, p1_cold, p1_res, p1_meta = _materialize_fixture(tmp_path / "p1", entries, preds=preds, artifact_meta=meta)
    r1 = run_policy(cfg=cfg, policy="P1_ttl5", seed=7, datastore_dir=p1_dir, cold_archive_dir=p1_cold, results_dir=p1_res, artifact_meta_path=p1_meta, sample_fraction=1.0)
    assert r1["bytes_deduplicated"] == 0 and r1["bytes_deleted"] == 0

    p2_dir, p2_cold, p2_res, p2_meta = _materialize_fixture(tmp_path / "p2", entries, preds=preds, artifact_meta=meta)
    r2 = run_policy(cfg=cfg, policy="P2_ttl5_dedup", seed=7, datastore_dir=p2_dir, cold_archive_dir=p2_cold, results_dir=p2_res, artifact_meta_path=p2_meta, sample_fraction=1.0)
    assert r2["bytes_deduplicated"] == len(("identical body payload " * 100).encode("utf-8"))
    assert r2["dedup_removed_count"] == 1
    assert (p2_dir / "enron/inbox/msg.eml").is_file()
    assert not (p2_dir / "enron/deleted/msg.eml").exists()

    p4_dir, p4_cold, p4_res, p4_meta = _materialize_fixture(tmp_path / "p4", entries, preds=preds, artifact_meta=meta)
    r4 = run_policy(cfg=cfg, policy="P4_ml_dedup_cold", seed=7, datastore_dir=p4_dir, cold_archive_dir=p4_cold, results_dir=p4_res, artifact_meta_path=p4_meta, sample_fraction=1.0)
    assert r4["chosen_theta_high"] == 0.70
    assert r4["bytes_deleted"] == 500
    assert not (p4_dir / "arxiv/rot.txt").exists()


def test_four_tier_carbon_safety_violation_and_oracle_exact_match(tmp_path: Path):
    cfg = load_config(CONFIG_PATH)
    entries = [
        {
            "file_id": "w1",
            "rel_path": "arxiv/w1.txt",
            "source_dataset": "arxiv",
            "content": "W" * 1000,
            "created_ts": _ts(2026, 6, 1),
            "ground_truth_label": "white",
        },
        {
            "file_id": "d_rot",
            "rel_path": "arxiv/d_rot.txt",
            "source_dataset": "arxiv",
            "content": "R" * 4000,
            "created_ts": _ts(2026, 6, 1),
            "ground_truth_label": "dark",
            "dark_subtype": "rot_superseded",
        },
        {
            "file_id": "d_salv",
            "rel_path": "arxiv/d_salv.txt",
            "source_dataset": "arxiv",
            "content": "S" * 2000,
            "created_ts": _ts(2026, 6, 1),
            "ground_truth_label": "dark",
            "dark_subtype": "cold_salvageable",
        },
    ]
    ds_dir, cold_dir, res_dir, meta_path = _materialize_fixture(tmp_path, entries, artifact_meta={"ref_ts_per_source": {"arxiv": _ts(2026, 12, 1)}})
    oracle = run_policy(
        cfg=cfg,
        policy="P5_oracle",
        seed=7,
        datastore_dir=ds_dir,
        cold_archive_dir=cold_dir,
        results_dir=res_dir,
        artifact_meta_path=meta_path,
        sample_fraction=1.0,
    )
    assert oracle["white_fdr_count_pct"] == 0.0
    assert oracle["white_cold_fpr_count_pct"] == 0.0
    assert oracle["safety_violation"] is False
    assert oracle["net_carbon"]["net_co2_saved_kg_yr"] == pytest.approx(
        oracle["four_tier_carbon"]["net_co2_saved_kg_yr"], abs=1e-7
    )

    bad = compute_four_tier_net_carbon(
        baseline_volumes_gb={"white": 100.0, "grey": 50.0, "dark": 50.0, "cold": 0.0},
        post_volumes_gb={"white": 20.0, "grey": 50.0, "dark": 50.0, "cold": 0.0},
        pm=cfg.power_model,
        white_fdr_fraction=0.80,
        white_fdr_cap=0.01,
    )
    assert bad.safety_violation is True
    assert bad.safety_constrained_net_co2_saved_kg_yr is None
    assert bad.net_co2_saved_kg_yr > 0.0
