"""Dimensional consistency, physical sanity, and config tests for power_model."""
from __future__ import annotations

import dataclasses
import math
from pathlib import Path

import pytest

from dark_data_lab.config import build_repro_metadata, load_config
from dark_data_lab.power_model import (
    GB_PER_TB,
    compute_net_carbon,
    deprov_lag_factor,
    embodied_co2_kg_yr,
    operational_co2_kg_yr,
    tier_co2_breakdown_kg_yr,
)

CONFIG_PATH = Path(__file__).resolve().parent.parent / "config" / "experiment.yaml"


def _load_pm():
    return load_config(CONFIG_PATH).power_model


def test_1tb_dark_storage_physically_realistic():
    """Guard against 1,000x unit slips: 1 TB 2x-replicated HDD dark in [10, 45] kg/yr."""
    pm = _load_pm()
    op, emb, total = tier_co2_breakdown_kg_yr("dark", GB_PER_TB, pm, pue=1.58, carbon_intensity_kg_per_kwh=0.596)
    assert op > 0
    assert emb > 0
    assert 10.0 <= total <= 45.0, f"Unexpected 1 TB dark CO2/yr: {total:.4f}"


def test_cold_residual_positive_and_lower_than_dark():
    """Cold-migrated bytes (R_c=1) incur strictly positive residual CO2 < dark (R_d=2)."""
    pm = _load_pm()
    _, _, dark_total = tier_co2_breakdown_kg_yr("dark", GB_PER_TB, pm)
    _, _, cold_total = tier_co2_breakdown_kg_yr("cold", GB_PER_TB, pm)
    assert cold_total > 0.0
    assert cold_total < dark_total

    res = compute_net_carbon(
        baseline_dark_gb=GB_PER_TB,
        remaining_dark_gb=0.0,
        cold_migrated_gb=GB_PER_TB,
        pm=pm,
    )
    assert res.cold_residual_co2_kg_yr == pytest.approx(cold_total, rel=1e-9)
    assert res.net_co2_saved_kg_yr < res.gross_co2_saved_kg_yr
    assert res.net_co2_saved_kg_yr > 0.0


def test_deprovisioning_lag_matches_exponential_decay():
    pm = _load_pm()
    tau = pm.deprov_tau_days
    assert deprov_lag_factor(0.0, tau) == pytest.approx(0.0, abs=1e-12)
    assert deprov_lag_factor(tau, tau) == pytest.approx(1.0 - math.exp(-1.0), abs=1e-4)
    assert deprov_lag_factor(3.0 * tau, tau) == pytest.approx(1.0 - math.exp(-3.0), abs=1e-4)


def test_cloud_train_and_infer_overhead_strictly_reduce_net_savings():
    pm = _load_pm()
    base = compute_net_carbon(
        baseline_dark_gb=GB_PER_TB,
        remaining_dark_gb=200.0,
        cold_migrated_gb=300.0,
        pm=pm,
        cloud_train_co2_kg=0.0,
        overhead_joules=0.0,
    )
    with_train = compute_net_carbon(
        baseline_dark_gb=GB_PER_TB,
        remaining_dark_gb=200.0,
        cold_migrated_gb=300.0,
        pm=pm,
        cloud_train_co2_kg=0.75,
        overhead_joules=0.0,
    )
    with_both = compute_net_carbon(
        baseline_dark_gb=GB_PER_TB,
        remaining_dark_gb=200.0,
        cold_migrated_gb=300.0,
        pm=pm,
        cloud_train_co2_kg=0.75,
        overhead_joules=3.6e6,  # 1 kWh IT -> PUE * C kg CO2
    )
    assert with_train.net_co2_saved_kg_yr < base.net_co2_saved_kg_yr
    assert with_both.net_co2_saved_kg_yr < with_train.net_co2_saved_kg_yr
    assert with_both.infer_and_migration_co2_kg == pytest.approx(pm.pue * pm.carbon_intensity_kg_per_kwh, rel=1e-9)
    assert with_both.breakeven_corpus_tb is not None and with_both.breakeven_corpus_tb > 0.0


def test_non_linear_terms_do_not_collapse():
    """Ensure idle, backup, and embodied terms each strictly increase total CO2."""
    pm = _load_pm()
    dark_no_idle = dataclasses.replace(pm.tiers["dark"], idle_w_per_tb=0.0)
    pm_no_idle = dataclasses.replace(pm, tiers={**pm.tiers, "dark": dark_no_idle})
    pm_no_backup = dataclasses.replace(pm, backup_overhead_fraction=0.0)
    pm_no_emb = dataclasses.replace(pm, embodied_co2_kg_per_tb_yr=0.0)

    full_op = operational_co2_kg_yr({"dark": GB_PER_TB}, pm)
    full_emb = embodied_co2_kg_yr({"dark": GB_PER_TB}, pm)

    assert full_op > operational_co2_kg_yr({"dark": GB_PER_TB}, pm_no_idle)
    assert full_op > operational_co2_kg_yr({"dark": GB_PER_TB}, pm_no_backup)
    assert full_emb > embodied_co2_kg_yr({"dark": GB_PER_TB}, pm_no_emb)


def test_breakeven_none_when_no_positive_savings():
    pm = _load_pm()
    res = compute_net_carbon(
        baseline_dark_gb=100.0,
        remaining_dark_gb=100.0,
        cold_migrated_gb=0.0,
        pm=pm,
        cloud_train_co2_kg=1.0,
    )
    assert res.breakeven_corpus_tb is None


def test_config_rejects_forbidden_vmid_and_emits_repro_metadata():
    cfg = load_config(CONFIG_PATH)
    assert 201 in cfg.proxmox.forbidden_vmids
    assert all(c.vmid not in cfg.proxmox.forbidden_vmids for c in cfg.proxmox.containers.values())
    assert len(cfg.experiment.seeds) == 6
    meta = build_repro_metadata(cfg)
    for key in ("git_commit", "timestamp_utc", "config_hash", "model_artifact_sha256", "seeds"):
        assert key in meta
    assert meta["config_hash"] == cfg.config_hash
