"""
multi_org_simulation.py — CSE407 Dark Data Lab
Multi-organization dark data carbon simulation across
Healthcare (HIPAA), Finance (SOX), and General Enterprise profiles.
Run on: CT203  |  Reads: /mnt/datastore  |  Writes: /mnt/datastore/results/
"""
import os, json, sys
sys.path.insert(0, '/root')
from power_model import cf_penalty, annual, cf_saved_with_lag

RESULTS = "/mnt/datastore/results"
os.makedirs(RESULTS, exist_ok=True)

ORGS = {
    "Org_A_Healthcare": {
        "industry"                  : "Healthcare",
        "retention_norm"            : "HIPAA (6-10 yr legal hold)",
        "total_storage_gb"          : 25.0,
        "dark_ratio"                : 0.48,
        "grey_ratio"                : 0.30,
        "white_ratio"               : 0.22,
        "dominant_types"            : ["PDF", "structured records", "imaging metadata"],
        "mandatory_hold_gb_fraction": 0.35,
    },
    "Org_B_Finance": {
        "industry"                  : "Financial Services",
        "retention_norm"            : "SOX (7 yr mandatory)",
        "total_storage_gb"          : 25.0,
        "dark_ratio"                : 0.61,
        "grey_ratio"                : 0.24,
        "white_ratio"               : 0.15,
        "dominant_types"            : ["CSV", "transaction logs", "audit trails"],
        "mandatory_hold_gb_fraction": 0.45,
    },
    "Org_C_Enterprise": {
        "industry"                  : "General Enterprise",
        "retention_norm"            : "No mandated framework",
        "total_storage_gb"          : 25.0,
        "dark_ratio"                : 0.54,
        "grey_ratio"                : 0.26,
        "white_ratio"               : 0.20,
        "dominant_types"            : ["logs", "backups", "mixed exports"],
        "mandatory_hold_gb_fraction": 0.00,
    },
}

print("=" * 68)
print("  Multi-Organization Dark Data Carbon Simulation")
print("=" * 68)

results = {}
for org_name, cfg in ORGS.items():
    total        = cfg["total_storage_gb"]
    dark_gb      = total * cfg["dark_ratio"]
    mandatory_gb = dark_gb * cfg["mandatory_hold_gb_fraction"]
    removable_gb = dark_gb - mandatory_gb
    baseline_cf  = cf_penalty(dark_gb)
    post_ml_cf   = cf_penalty(mandatory_gb)
    cf_freed     = baseline_cf - post_ml_cf

    print(f"\n  {org_name}")
    print(f"  Industry   : {cfg['industry']}")
    print(f"  Retention  : {cfg['retention_norm']}")
    print(f"  Dark data  : {dark_gb:.2f} GB ({cfg['dark_ratio']*100:.0f}% of {total} GB)")
    print(f"  Mandatory  : {mandatory_gb:.2f} GB  |  Removable: {removable_gb:.2f} GB")
    print(f"  Baseline   : {baseline_cf:.6f} kg CO2/hr ({annual(baseline_cf):.3f} kg/yr)")
    print(f"  After ML   : {post_ml_cf:.6f} kg CO2/hr ({annual(post_ml_cf):.3f} kg/yr)")
    print(f"  Saving     : {annual(cf_freed):.4f} kg CO2/yr")
    print(f"  Deprov lag : day-7={cf_saved_with_lag(cf_freed,7):.6f}  "
          f"day-30={cf_saved_with_lag(cf_freed,30):.6f} kg CO2/hr")

    results[org_name] = {
        "industry"           : cfg["industry"],
        "retention_norm"     : cfg["retention_norm"],
        "total_gb"           : total,
        "dark_gb"            : round(dark_gb, 4),
        "mandatory_dark_gb"  : round(mandatory_gb, 4),
        "removable_dark_gb"  : round(removable_gb, 4),
        "baseline_cf_per_hr" : round(baseline_cf, 6),
        "post_ml_cf_per_hr"  : round(post_ml_cf, 6),
        "annual_baseline_kg" : round(annual(baseline_cf), 4),
        "annual_post_ml_kg"  : round(annual(post_ml_cf), 4),
        "annual_saving_kg"   : round(annual(cf_freed), 4),
        "saved_day7_kg_hr"   : round(cf_saved_with_lag(cf_freed, 7), 6),
        "saved_day30_kg_hr"  : round(cf_saved_with_lag(cf_freed, 30), 6),
    }

out = f"{RESULTS}/multi_org_simulation.json"
with open(out, "w") as f:
    json.dump(results, f, indent=2)
print(f"\n  Results saved to {out}")
print("=" * 68)
