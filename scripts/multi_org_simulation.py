"""
multi_org_simulation.py — CSE407 Dark Data Lab
Multi-organization dark data carbon simulation across
eight industry profiles (Healthcare, Finance, General Enterprise,
Education, Government, Pharmaceutical, Telecommunications, Retail).
Run on: CT203  |  Reads: /mnt/datastore  |  Writes: /mnt/datastore/results/
"""
import os, json, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from lab_config import RESULTS
from power_model import cf_penalty, annual, cf_saved_with_lag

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
    # FERPA mandates 5-year retention of education records; large
    # volumes of lecture video and LMS data accumulate as dark data
    # after course completion
    "Org_D_Education": {
        "industry"                  : "Education",
        "retention_norm"            : "FERPA (5 yr student record hold)",
        "total_storage_gb"          : 25.0,
        "dark_ratio"                : 0.58,
        "grey_ratio"                : 0.25,
        "white_ratio"               : 0.17,
        "dominant_types"            : ["student records", "lecture recordings", "LMS exports"],
        "mandatory_hold_gb_fraction": 0.22,
    },
    # Government agencies have the highest mandatory-hold fraction
    # due to NARA requirements and FOIA obligations — much of what
    # looks like dark data cannot be deleted regardless of access
    # patterns
    "Org_E_Government": {
        "industry"                  : "Government / Public Sector",
        "retention_norm"            : "Federal Records Act / NARA (permanent or 7-30 yr)",
        "total_storage_gb"          : 25.0,
        "dark_ratio"                : 0.67,
        "grey_ratio"                : 0.20,
        "white_ratio"               : 0.13,
        "dominant_types"            : ["policy documents", "correspondence logs", "audit trails"],
        "mandatory_hold_gb_fraction": 0.58,
    },
    # FDA regulations require 15-year retention of clinical trial
    # source data; legacy trial data is functionally dark but
    # legally untouchable — the highest per-file retention period
    # of any sector modelled
    "Org_F_Pharmaceutical": {
        "industry"                  : "Pharmaceutical / Life Sciences",
        "retention_norm"            : "FDA 21 CFR Part 11 (15 yr clinical trial data)",
        "total_storage_gb"          : 25.0,
        "dark_ratio"                : 0.52,
        "grey_ratio"                : 0.28,
        "white_ratio"               : 0.20,
        "dominant_types"            : ["clinical trial data", "lab instrument logs", "regulatory submissions"],
        "mandatory_hold_gb_fraction": 0.42,
    },
    # Telcos generate the highest dark-data ratio of any sector
    # modelled due to massive CDR and network-log volumes; mandatory
    # hold is relatively low (18 months) compared to healthcare/
    # pharma, meaning the removable fraction is actually large
    # despite the high dark ratio
    "Org_G_Telecommunications": {
        "industry"                  : "Telecommunications",
        "retention_norm"            : "CALEA / CDR retention (18 months mandatory)",
        "total_storage_gb"          : 25.0,
        "dark_ratio"                : 0.71,
        "grey_ratio"                : 0.19,
        "white_ratio"               : 0.10,
        "dominant_types"            : ["call detail records", "network logs", "billing exports"],
        "mandatory_hold_gb_fraction": 0.28,
    },
    # Retail has a relatively low dark ratio and very low mandatory
    # hold (PCI-DSS requires only 1-year transactional retention),
    # making it the sector with the highest PROPORTION of dark data
    # that is freely removable — the best-case ML pruning scenario
    "Org_H_Retail": {
        "industry"                  : "Retail / E-Commerce",
        "retention_norm"            : "PCI-DSS (1 yr transactional) + GDPR (where applicable)",
        "total_storage_gb"          : 25.0,
        "dark_ratio"                : 0.46,
        "grey_ratio"                : 0.28,
        "white_ratio"               : 0.26,
        "dominant_types"            : ["transaction logs", "customer clickstreams", "inventory snapshots"],
        "mandatory_hold_gb_fraction": 0.08,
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
