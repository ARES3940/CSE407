"""Multi-organization dark-data carbon simulation (0.025 TB–1 PB, 4 grids x 3 PUE).

All mandatory regulatory holds are routed to the cold archive tier (R_c = 1)
rather than left on warm/dark storage (R_d = 2).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from dark_data_lab.config import ExperimentConfig, build_repro_metadata, load_config
from dark_data_lab.power_model import GB_PER_TB, compute_net_carbon, deprov_lag_factor


def run_simulation(cfg: ExperimentConfig) -> dict[str, Any]:
    """Evaluate all configured industry profiles across enterprise scales and grids."""
    pm = cfg.power_model
    orgs_out: dict[str, Any] = {}

    for org_name, profile in cfg.organizations.items():
        scale_rows: dict[str, Any] = {}
        for scale_tb in cfg.power_model.enterprise_scales_tb:
            total_gb = scale_tb * GB_PER_TB
            dark_gb = total_gb * profile.dark_ratio
            mandatory_hold_gb = dark_gb * profile.mandatory_hold_fraction
            removable_gb = dark_gb - mandatory_hold_gb

            base_net = compute_net_carbon(
                baseline_dark_gb=dark_gb,
                remaining_dark_gb=0.0,
                cold_migrated_gb=mandatory_hold_gb,
                pm=pm,
                corpus_tb=scale_tb,
            )

            sensitivity: dict[str, dict[str, Any]] = {}
            for grid_name, grid_c in pm.grid_sensitivity_kg_per_kwh.items():
                pue_map: dict[str, Any] = {}
                for pue_val in pm.pue_sensitivity:
                    res = compute_net_carbon(
                        baseline_dark_gb=dark_gb,
                        remaining_dark_gb=0.0,
                        cold_migrated_gb=mandatory_hold_gb,
                        pm=pm,
                        corpus_tb=scale_tb,
                        pue=pue_val,
                        carbon_intensity_kg_per_kwh=grid_c,
                    )
                    pue_map[f"{pue_val:.2f}"] = {
                        "baseline_dark_co2_kg_yr": round(res.baseline_dark_co2_kg_yr, 4),
                        "cold_residual_co2_kg_yr": round(res.cold_residual_co2_kg_yr, 4),
                        "net_co2_saved_kg_yr": round(res.net_co2_saved_kg_yr, 4),
                    }
                sensitivity[grid_name] = pue_map

            scale_key = f"{scale_tb:g}_TB"
            scale_rows[scale_key] = {
                "scale_tb": scale_tb,
                "dark_gb": round(dark_gb, 4),
                "mandatory_hold_cold_gb": round(mandatory_hold_gb, 4),
                "removable_gb": round(removable_gb, 4),
                "default_result": base_net.to_dict(),
                "sensitivity": sensitivity,
            }

        orgs_out[org_name] = {
            "industry": profile.industry,
            "retention_norm": profile.retention_norm,
            "dark_ratio": profile.dark_ratio,
            "grey_ratio": profile.grey_ratio,
            "white_ratio": profile.white_ratio,
            "mandatory_hold_fraction": profile.mandatory_hold_fraction,
            "dominant_types": list(profile.dominant_types),
            "scales": scale_rows,
        }

    return {
        "repro_metadata": build_repro_metadata(cfg),
        "power_model_params": {
            "pue": pm.pue,
            "carbon_intensity_kg_per_kwh": pm.carbon_intensity_kg_per_kwh,
            "backup_overhead_fraction": pm.backup_overhead_fraction,
            "embodied_co2_kg_per_tb_yr": pm.embodied_co2_kg_per_tb_yr,
            "deprov_tau_days": pm.deprov_tau_days,
            "cold_replication": pm.tiers["cold"].replication,
            "dark_replication": pm.tiers["dark"].replication,
            "enterprise_scales_tb": list(pm.enterprise_scales_tb),
            "grid_sensitivity_kg_per_kwh": dict(pm.grid_sensitivity_kg_per_kwh),
            "pue_sensitivity": list(pm.pue_sensitivity),
        },
        "deprov_lag_factors": {
            "day_7": round(deprov_lag_factor(7.0, pm.deprov_tau_days), 6),
            "day_21": round(deprov_lag_factor(21.0, pm.deprov_tau_days), 6),
            "day_30": round(deprov_lag_factor(30.0, pm.deprov_tau_days), 6),
        },
        "organizations": orgs_out,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Multi-organization dark-data carbon simulation.")
    parser.add_argument("--config", default="config/experiment.yaml", help="Path to YAML config.")
    parser.add_argument("--output", default=None, help="Optional output JSON path.")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    payload = run_simulation(cfg)

    out_path = Path(args.output) if args.output else (cfg.paths.results_dir / "multi_org_simulation.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)

    print("=" * 74)
    print("  Multi-Organization Dark Data Carbon Simulation (v2 Calibrated Model)")
    print("=" * 74)
    print(f"  Scales (TB) : {list(cfg.power_model.enterprise_scales_tb)}")
    print(f"  Grids       : {list(cfg.power_model.grid_sensitivity_kg_per_kwh.keys())}")
    print(f"  PUEs        : {list(cfg.power_model.pue_sensitivity)}")
    print("-" * 74)
    print(f"  {'Organization':<24} {'100 TB Base':>14} {'Cold Hold':>12} {'Net Saved':>14}")
    print(f"  {'':<24} {'(kg CO2/yr)':>14} {'(kg CO2/yr)':>12} {'(kg CO2/yr)':>14}")
    print("-" * 74)
    for org_name, data in payload["organizations"].items():
        if "100_TB" not in data["scales"]:
            continue
        r = data["scales"]["100_TB"]["default_result"]
        short = org_name.replace("Org_", "").replace("_", " ")
        print(
            f"  {short:<24} {r['baseline_dark_co2_kg_yr']:>14.2f} "
            f"{r['cold_residual_co2_kg_yr']:>12.2f} {r['net_co2_saved_kg_yr']:>14.2f}"
        )
    print("-" * 74)
    print(f"  Saved to {out_path}")
    print("=" * 74)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
