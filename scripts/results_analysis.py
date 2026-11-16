#!/usr/bin/env python3
import json, os, csv, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from lab_config import RESULTS


def load(name):
    p = f"{RESULTS}/{name}"
    if not os.path.exists(p): print(f"  [missing] {name}"); return None
    with open(p) as f: return json.load(f)

km  = load("classification_meta.json")
rq3 = load("rq3_summary.json")

print("=" * 68)
print("  CSE407 — Dark Data Experiment: Consolidated Results")
print("=" * 68)

if km:
    print("\nRQ2 — KM Framework (5-fold CV RandomForest + Confidence Scoring)")
    print("-" * 68)
    print(f"  Total files classified   : {km['total_files']}")
    print(f"  Dark files analysed      : {km['total_dark']}")
    print(f"\n  5-fold CV accuracy       : {km['cv_accuracy']:.4f}")
    print(f"  5-fold CV F1-macro       : {km['cv_f1_macro']:.4f}")
    if "test_accuracy" in km:
        print(f"  Held-out test accuracy   : {km['test_accuracy']:.4f}")
        print(f"  Held-out test F1-macro   : {km['test_f1_macro']:.4f}")
    print(f"\n  Thresholds  high-ROT >= {km['thresh_high']:.0%}   uncertain >= {km['thresh_med']:.0%}")
    print(f"  High-confidence ROT      : {km['high_conf_rot']} files")
    print(f"  Uncertain ROT            : {km['uncertain_rot']} files")
    print(f"  Salvageable              : {km['salvageable']} files ({km['conversion_rate_pct']}%)")
    print(f"    -> converted to White  : {km['white_converted']}")
    print(f"    -> converted to Grey   : {km['grey_converted']}")

if rq3:
    a, c, b = rq3["group_a"], rq3["group_c"], rq3["group_b"]
    cmp     = rq3["comparisons"]
    bl      = rq3["baseline_gb"]
    W = 34
    print("\nRQ3 — Pruning Strategy Comparison")
    print("-" * 68)
    print(f"{'Metric':<{W}} {'Group A':>10} {'Group C':>10} {'Group B':>10}")
    print("-" * 68)
    print(f"{'Baseline dark data (GB)':<{W}} {bl:>10.4f} {bl:>10.4f} {bl:>10.4f}")
    print(f"{'Storage freed (GB)':<{W}} {a['storage_freed_gb']:>10.4f} {c['storage_freed_gb']:>10.4f} {b['storage_freed_gb']:>10.4f}")
    print(f"{'Annual CO2 saved (kg/yr)':<{W}} {a['annual_co2_saved']:>10.4f} {c['annual_co2_saved']:>10.4f} {b['annual_co2_saved']:>10.4f}")
    print(f"{'CF delta (kg CO2/hr)':<{W}} {a['cf_reduction']:>10.8f} {c['cf_reduction']:>10.8f} {b['cf_reduction']:>10.8f}")
    print("-" * 68)
    print(f"  C vs A: {cmp['C_vs_A_pct']:+.1f}%  |  B vs A: {cmp['B_vs_A_pct']:+.1f}%  |  B vs C: {cmp['B_vs_C_pct']:+.1f}%")
    print(f"\n  Group C: time-freed {c['time_freed_gb']:.4f} GB ({c['time_deleted']} files)  "
          f"dedup {c['dedup_freed_gb']:.4f} GB")
    print(f"  Group B: ML-deleted {b['rot_deleted']} files ({b['rot_freed_gb']:.4f} GB)  "
          f"cold-migrated {b['migrated_count']} files ({b['migrated_gb']:.4f} GB)")
    print(f"           cold archive this run: {b['cold_archive_gb']:.4f} GB")
    if "cold_archive_total_gb" in b:
        print(f"           cold archive on disk : {b['cold_archive_total_gb']:.4f} GB")
    annual = b["annual_co2_saved"]
    print(f"\n  Group B saves {annual:.4f} kg CO2/yr  ~= {annual/0.192:.1f} km passenger car")

log = f"{RESULTS}/rq3_timeline.csv"
if os.path.exists(log):
    with open(log) as f: rows = sum(1 for _ in csv.reader(f)) - 1
    print(f"\n  Timeline samples: {rows} rows  ({log})")

print("\n" + "=" * 68)
print("  Paste these figures into your LaTeX results tables.")
# Multi-org simulation results
mo = load("multi_org_simulation.json")
if mo:
    print("\nMulti-Organization Simulation")
    print("-" * 68)
    W = 26
    print(f"  {'Organization':<{W}} {'Dark GB':>8} {'Baseline kg/yr':>15} {'After ML kg/yr':>15} {'Saving kg/yr':>13}")
    print("  " + "-" * 64)
    for org, d in mo.items():
        short = org.replace("Org_", "").replace("_", " ")
        print(f"  {short:<{W}} {d['dark_gb']:>8.2f} {d['annual_baseline_kg']:>15.4f} "
              f"{d['annual_post_ml_kg']:>15.4f} {d['annual_saving_kg']:>13.4f}")
    print(f"\n  Note: deprov lag reduces realised savings to ~63% at day 7, ~95% at day 30")
print("=" * 68)
