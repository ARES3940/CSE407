"""Datasheet-calibrated storage power & net carbon model (SI decimal units).

Unit conversion identity:
    1 TB = 1000 GB
    1 W  = 1e-3 kW
    1 W/TB = 1e-3 kW / 1000 GB = 1e-6 kWh/GB/hr

All terms — active replicated power, idle enclosure/bay allocation, backup
overhead, amortized embodied hardware carbon, cold-tier residual carbon
(R_c = 1), Kaggle cloud training CO2 (C_train), and on-prem inference +
migration energy (C_infer) — enter every reported NetCarbonResult explicitly.

Note on embodied carbon:
    Deleting bytes does not un-manufacture drives already installed, but in a
    growing estate it defers future capacity expansion over the 5-year drive
    replacement cycle. Embodied carbon is therefore amortized linearly at
    ``embodied_co2_kg_per_tb_yr`` (scaled by tier replication factor).
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

from dark_data_lab.config import PowerModelConfig, TierPowerConfig

W_PER_TB_TO_KWH_PER_GB_HR = 1e-6
GB_PER_TB = 1000.0
HOURS_PER_YEAR = 8760.0
JOULES_PER_KWH = 3.6e6


@dataclass(frozen=True)
class NetCarbonResult:
    """Complete net-carbon accounting result for a lifecycle policy or profile."""

    corpus_tb: float
    pue: float
    carbon_intensity_kg_per_kwh: float
    baseline_dark_co2_kg_yr: float
    remaining_dark_co2_kg_yr: float
    operational_co2_kg_yr: float
    embodied_co2_kg_yr: float
    cold_residual_co2_kg_yr: float
    cloud_train_co2_kg: float
    infer_and_migration_co2_kg: float
    gross_co2_saved_kg_yr: float
    steady_state_net_co2_saved_kg_yr: float
    net_co2_saved_kg_yr: float
    lagged_saved_day7_kg_yr: float
    lagged_saved_day30_kg_yr: float
    breakeven_corpus_tb: float | None

    def to_dict(self) -> dict[str, float | None]:
        return {k: (round(v, 8) if isinstance(v, float) else v) for k, v in asdict(self).items()}


@dataclass(frozen=True)
class FourTierCarbonResult:
    """Four-tier (white/grey/dark/cold) conservation-exact carbon accounting."""

    corpus_tb: float
    pue: float
    carbon_intensity_kg_per_kwh: float
    baseline_tier_co2_kg_yr: dict[str, float]
    post_tier_co2_kg_yr: dict[str, float]
    baseline_total_co2_kg_yr: float
    post_total_co2_kg_yr: float
    cold_residual_co2_kg_yr: float
    cloud_train_co2_kg: float
    infer_and_migration_co2_kg: float
    steady_state_net_co2_saved_kg_yr: float
    net_co2_saved_kg_yr: float
    white_fdr_fraction: float
    salvageable_fdr_fraction: float
    safety_violation: bool
    safety_constrained_net_co2_saved_kg_yr: float | None
    lagged_saved_day7_kg_yr: float
    lagged_saved_day30_kg_yr: float
    breakeven_corpus_tb: float | None

    def to_dict(self) -> dict[str, object]:
        out: dict[str, object] = {}
        for k, v in asdict(self).items():
            if isinstance(v, float):
                out[k] = round(v, 8)
            elif isinstance(v, dict):
                out[k] = {tk: round(float(tv), 8) for tk, tv in v.items()}
            else:
                out[k] = v
        return out


def compute_four_tier_net_carbon(
    *,
    baseline_volumes_gb: dict[str, float],
    post_volumes_gb: dict[str, float],
    pm: PowerModelConfig,
    corpus_tb: float | None = None,
    cloud_train_co2_kg: float = 0.0,
    overhead_joules: float = 0.0,
    white_fdr_fraction: float = 0.0,
    salvageable_fdr_fraction: float = 0.0,
    white_fdr_cap: float = 0.01,
    salvageable_fdr_cap: float = 0.01,
    pue: float | None = None,
    carbon_intensity_kg_per_kwh: float | None = None,
) -> FourTierCarbonResult:
    """Compute exact 4-tier (white/grey/dark/cold) net carbon with safety gating.

    Every byte migrated to cold (white, grey, or dark) incurs ``R_c = 1``
    residual operational + embodied carbon. Any policy exceeding
    ``white_fdr_cap`` or ``salvageable_fdr_cap`` is flagged
    ``safety_violation=True`` so destructive deletions cannot masquerade as
    valid carbon savings.
    """
    tiers = ("white", "grey", "dark", "cold")
    for name, vol_map in (("baseline", baseline_volumes_gb), ("post", post_volumes_gb)):
        for t, v in vol_map.items():
            if t not in tiers:
                raise KeyError(f"Unknown tier '{t}' in {name}_volumes_gb")
            if v < 0:
                raise ValueError(f"{name}_volumes_gb['{t}'] must be >= 0, got {v}")
    if cloud_train_co2_kg < 0:
        raise ValueError(f"cloud_train_co2_kg must be >= 0, got {cloud_train_co2_kg}")
    if overhead_joules < 0:
        raise ValueError(f"overhead_joules must be >= 0, got {overhead_joules}")

    eff_pue = pm.pue if pue is None else float(pue)
    eff_carbon = pm.carbon_intensity_kg_per_kwh if carbon_intensity_kg_per_kwh is None else float(carbon_intensity_kg_per_kwh)
    base_total_gb = sum(float(baseline_volumes_gb.get(t, 0.0)) for t in tiers)
    eff_corpus_tb = (base_total_gb / GB_PER_TB) if corpus_tb is None else float(corpus_tb)

    base_tier_co2 = {
        t: tier_co2_breakdown_kg_yr(
            t, float(baseline_volumes_gb.get(t, 0.0)), pm, pue=eff_pue, carbon_intensity_kg_per_kwh=eff_carbon
        )[2]
        for t in tiers
    }
    post_tier_co2 = {
        t: tier_co2_breakdown_kg_yr(
            t, float(post_volumes_gb.get(t, 0.0)), pm, pue=eff_pue, carbon_intensity_kg_per_kwh=eff_carbon
        )[2]
        for t in tiers
    }

    base_total = sum(base_tier_co2.values())
    post_total = sum(post_tier_co2.values())
    cold_residual = post_tier_co2["cold"]
    infer_mig_co2 = joules_to_co2_kg(
        overhead_joules, pm, pue=eff_pue, carbon_intensity_kg_per_kwh=eff_carbon
    )
    steady_state_net_saved = base_total - post_total
    one_time_overhead = cloud_train_co2_kg + infer_mig_co2
    net_saved = steady_state_net_saved - one_time_overhead

    safety_violation = (white_fdr_fraction > white_fdr_cap) or (salvageable_fdr_fraction > salvageable_fdr_cap)
    constrained_saved: float | None = None if safety_violation else net_saved

    lag_day7 = steady_state_net_saved * deprov_lag_factor(7.0, pm.deprov_tau_days)
    lag_day30 = steady_state_net_saved * deprov_lag_factor(30.0, pm.deprov_tau_days)
    if eff_corpus_tb > 0 and steady_state_net_saved > 0:
        breakeven_tb: float | None = one_time_overhead / (steady_state_net_saved / eff_corpus_tb)
    else:
        breakeven_tb = None

    return FourTierCarbonResult(
        corpus_tb=eff_corpus_tb,
        pue=eff_pue,
        carbon_intensity_kg_per_kwh=eff_carbon,
        baseline_tier_co2_kg_yr=base_tier_co2,
        post_tier_co2_kg_yr=post_tier_co2,
        baseline_total_co2_kg_yr=base_total,
        post_total_co2_kg_yr=post_total,
        cold_residual_co2_kg_yr=cold_residual,
        cloud_train_co2_kg=cloud_train_co2_kg,
        infer_and_migration_co2_kg=infer_mig_co2,
        steady_state_net_co2_saved_kg_yr=steady_state_net_saved,
        net_co2_saved_kg_yr=net_saved,
        white_fdr_fraction=float(white_fdr_fraction),
        salvageable_fdr_fraction=float(salvageable_fdr_fraction),
        safety_violation=bool(safety_violation),
        safety_constrained_net_co2_saved_kg_yr=constrained_saved,
        lagged_saved_day7_kg_yr=lag_day7,
        lagged_saved_day30_kg_yr=lag_day30,
        breakeven_corpus_tb=breakeven_tb,
    )


def tier_power_kw(
    volume_gb: float,
    tier_cfg: TierPowerConfig,
    backup_overhead_fraction: float,
) -> tuple[float, float, float]:
    """Return ``(active_kw, idle_kw, backup_kw)`` for a tier, including replication."""
    if volume_gb < 0:
        raise ValueError(f"volume_gb must be >= 0, got {volume_gb}")
    eff_gb = volume_gb * tier_cfg.replication
    active_kw = eff_gb * (tier_cfg.w_per_tb * W_PER_TB_TO_KWH_PER_GB_HR)
    idle_kw = eff_gb * (tier_cfg.idle_w_per_tb * W_PER_TB_TO_KWH_PER_GB_HR)
    backup_kw = backup_overhead_fraction * active_kw
    return active_kw, idle_kw, backup_kw


def total_it_power_kw(volumes_gb: dict[str, float], pm: PowerModelConfig) -> float:
    """Sum IT power (active + idle + backup) across all specified tiers in kW."""
    total = 0.0
    for tier, gb in volumes_gb.items():
        if tier not in pm.tiers:
            raise KeyError(f"Unknown storage tier '{tier}'; expected one of {sorted(pm.tiers)}")
        active_kw, idle_kw, backup_kw = tier_power_kw(gb, pm.tiers[tier], pm.backup_overhead_fraction)
        total += active_kw + idle_kw + backup_kw
    return total


def operational_co2_kg_yr(
    volumes_gb: dict[str, float],
    pm: PowerModelConfig,
    *,
    pue: float | None = None,
    carbon_intensity_kg_per_kwh: float | None = None,
) -> float:
    """Annual operational CO2 (kg/yr): PUE * (active + idle + backup) * 8760 * C."""
    eff_pue = pm.pue if pue is None else float(pue)
    eff_carbon = pm.carbon_intensity_kg_per_kwh if carbon_intensity_kg_per_kwh is None else float(carbon_intensity_kg_per_kwh)
    it_kw = total_it_power_kw(volumes_gb, pm)
    return eff_pue * it_kw * HOURS_PER_YEAR * eff_carbon


def embodied_co2_kg_yr(volumes_gb: dict[str, float], pm: PowerModelConfig) -> float:
    """Annual amortized embodied manufacturing CO2 (kg/yr), scaled by replication."""
    total = 0.0
    for tier, gb in volumes_gb.items():
        if tier not in pm.tiers:
            raise KeyError(f"Unknown storage tier '{tier}'; expected one of {sorted(pm.tiers)}")
        if gb < 0:
            raise ValueError(f"volume_gb must be >= 0, got {gb}")
        eff_tb = (gb / GB_PER_TB) * pm.tiers[tier].replication
        total += eff_tb * pm.embodied_co2_kg_per_tb_yr
    return total


def tier_co2_breakdown_kg_yr(
    tier: str,
    volume_gb: float,
    pm: PowerModelConfig,
    *,
    pue: float | None = None,
    carbon_intensity_kg_per_kwh: float | None = None,
) -> tuple[float, float, float]:
    """Return ``(operational_kg_yr, embodied_kg_yr, total_kg_yr)`` for a single tier."""
    op = operational_co2_kg_yr({tier: volume_gb}, pm, pue=pue, carbon_intensity_kg_per_kwh=carbon_intensity_kg_per_kwh)
    emb = embodied_co2_kg_yr({tier: volume_gb}, pm)
    return op, emb, op + emb


def deprov_lag_factor(days_elapsed: float, tau_days: float) -> float:
    """Fraction of steady-state savings realized after deprovisioning lag."""
    if days_elapsed < 0:
        raise ValueError(f"days_elapsed must be >= 0, got {days_elapsed}")
    if tau_days <= 0:
        raise ValueError(f"tau_days must be > 0, got {tau_days}")
    return 1.0 - math.exp(-days_elapsed / tau_days)


def joules_to_co2_kg(
    joules: float,
    pm: PowerModelConfig,
    *,
    pue: float | None = None,
    carbon_intensity_kg_per_kwh: float | None = None,
) -> float:
    """Convert measured compute/migration energy in Joules to facility CO2 (kg)."""
    if joules < 0:
        raise ValueError(f"joules must be >= 0, got {joules}")
    eff_pue = pm.pue if pue is None else float(pue)
    eff_carbon = pm.carbon_intensity_kg_per_kwh if carbon_intensity_kg_per_kwh is None else float(carbon_intensity_kg_per_kwh)
    return (joules / JOULES_PER_KWH) * eff_pue * eff_carbon


def compute_net_carbon(
    *,
    baseline_dark_gb: float,
    remaining_dark_gb: float,
    cold_migrated_gb: float,
    pm: PowerModelConfig,
    corpus_tb: float | None = None,
    cloud_train_co2_kg: float = 0.0,
    overhead_joules: float = 0.0,
    pue: float | None = None,
    carbon_intensity_kg_per_kwh: float | None = None,
) -> NetCarbonResult:
    """Compute full operational, embodied, cold-residual, and net carbon savings."""
    if min(baseline_dark_gb, remaining_dark_gb, cold_migrated_gb) < 0:
        raise ValueError("Storage volumes must be >= 0")
    if cloud_train_co2_kg < 0:
        raise ValueError(f"cloud_train_co2_kg must be >= 0, got {cloud_train_co2_kg}")
    if overhead_joules < 0:
        raise ValueError(f"overhead_joules must be >= 0, got {overhead_joules}")

    eff_pue = pm.pue if pue is None else float(pue)
    eff_carbon = pm.carbon_intensity_kg_per_kwh if carbon_intensity_kg_per_kwh is None else float(carbon_intensity_kg_per_kwh)
    eff_corpus_tb = (baseline_dark_gb / GB_PER_TB) if corpus_tb is None else float(corpus_tb)

    _, _, baseline_dark_total = tier_co2_breakdown_kg_yr(
        "dark", baseline_dark_gb, pm, pue=eff_pue, carbon_intensity_kg_per_kwh=eff_carbon
    )
    rem_dark_op, rem_dark_emb, rem_dark_total = tier_co2_breakdown_kg_yr(
        "dark", remaining_dark_gb, pm, pue=eff_pue, carbon_intensity_kg_per_kwh=eff_carbon
    )
    cold_op, cold_emb, cold_total = tier_co2_breakdown_kg_yr(
        "cold", cold_migrated_gb, pm, pue=eff_pue, carbon_intensity_kg_per_kwh=eff_carbon
    )

    infer_mig_co2 = joules_to_co2_kg(
        overhead_joules, pm, pue=eff_pue, carbon_intensity_kg_per_kwh=eff_carbon
    )
    gross_saved = baseline_dark_total - rem_dark_total
    steady_state_net_saved = gross_saved - cold_total
    one_time_overhead = cloud_train_co2_kg + infer_mig_co2
    net_saved = steady_state_net_saved - one_time_overhead

    lag_day7 = steady_state_net_saved * deprov_lag_factor(7.0, pm.deprov_tau_days)
    lag_day30 = steady_state_net_saved * deprov_lag_factor(30.0, pm.deprov_tau_days)

    if eff_corpus_tb > 0 and steady_state_net_saved > 0:
        saving_per_corpus_tb_yr = steady_state_net_saved / eff_corpus_tb
        breakeven_tb: float | None = one_time_overhead / saving_per_corpus_tb_yr
    else:
        breakeven_tb = None

    return NetCarbonResult(
        corpus_tb=eff_corpus_tb,
        pue=eff_pue,
        carbon_intensity_kg_per_kwh=eff_carbon,
        baseline_dark_co2_kg_yr=baseline_dark_total,
        remaining_dark_co2_kg_yr=rem_dark_total,
        operational_co2_kg_yr=rem_dark_op + cold_op,
        embodied_co2_kg_yr=rem_dark_emb + cold_emb,
        cold_residual_co2_kg_yr=cold_total,
        cloud_train_co2_kg=cloud_train_co2_kg,
        infer_and_migration_co2_kg=infer_mig_co2,
        gross_co2_saved_kg_yr=gross_saved,
        steady_state_net_co2_saved_kg_yr=steady_state_net_saved,
        net_co2_saved_kg_yr=net_saved,
        lagged_saved_day7_kg_yr=lag_day7,
        lagged_saved_day30_kg_yr=lag_day30,
        breakeven_corpus_tb=breakeven_tb,
    )
