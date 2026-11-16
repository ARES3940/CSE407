#!/usr/bin/env python3
"""
rq3_experiment.py — CSE407 Dark Data Lab
RQ3: three-group lifecycle-policy comparison on the authentic corpus.

  Group A  time-based (5 yr)          DRY RUN, corpus untouched
  Group C  time-based (5 yr) + dedup  REAL deletions, runs fdupes
  Group B  dedup + ML-ROT + cold      REAL, operates on Group C survivors

Groups run in sequence, so Group B's savings are cumulative on top of
Group C's and are reported against the original baseline. A "B from
baseline" arm that runs the ML policy against a pristine copy of the
corpus is measured separately, so the policies can also be compared
independently of each other.

Run on: CT201  |  Reads: /mnt/datastore/dark, /mnt/datastore/results
        Writes: /mnt/datastore/results, /mnt/cold-archive
"""
import os
import sys
import re
import subprocess
import shutil
import time
import json
import datetime
import csv

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from lab_config import (
    DARK, COLD, RESULTS,
    CUTOFF_YEARS_A, COLD_MIGRATE_YEARS, ROT_HIGH_THRESHOLD,
)
from power_model import cf_penalty, annual, PUE, EPSILON, CARBON

os.makedirs(RESULTS, exist_ok=True)
os.makedirs(COLD, exist_ok=True)

BASELINE_MIN = float(sys.argv[1]) if len(sys.argv) > 1 else 5
POST_MIN     = float(sys.argv[2]) if len(sys.argv) > 2 else 15
INTERVAL_SEC = float(sys.argv[3]) if len(sys.argv) > 3 else 30

LOG_CSV = f"{RESULTS}/rq3_timeline.csv"

cf = cf_penalty


def size_gb(path):
    if not os.path.exists(path):
        return 0.0
    r = subprocess.run(["du", "-sb", path], capture_output=True, text=True)
    return int(r.stdout.split()[0]) / (1024 ** 3) if r.returncode == 0 else 0.0


def count_files(path):
    if not os.path.exists(path):
        return 0
    return sum(1 for f in os.listdir(path)
               if os.path.isfile(os.path.join(path, f)))


def snapshot(phase, path=DARK):
    gb = size_gb(path)
    n = count_files(path)
    penalty = cf(gb)
    row = dict(timestamp=datetime.datetime.now().isoformat(), phase=phase,
               dark_gb=round(gb, 4), file_count=n,
               cf_penalty_kg_hr=round(penalty, 8),
               annual_cf_kg=round(annual(penalty), 4))
    print(f"  [{row['timestamp'][11:19]}] {phase:<32} | {gb:8.4f} GB | "
          f"{n:5d} files | {penalty:.8f} kg CO2/hr")
    return row


def save_row(row):
    need_header = not os.path.exists(LOG_CSV)
    with open(LOG_CSV, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=row.keys())
        if need_header:
            w.writeheader()
        w.writerow(row)


def monitor(phase, minutes, interval, path=DARK):
    deadline = time.time() + minutes * 60
    while time.time() < deadline:
        save_row(snapshot(phase, path))
        time.sleep(interval)


def fdupes_real(path):
    """Delete duplicate files in place. Returns the bytes freed."""
    if not shutil.which("fdupes"):
        print("       WARNING: fdupes not installed — skipping "
              "(apt install fdupes)")
        return 0.0
    before = size_gb(path)
    subprocess.run(["fdupes", "-r", "-d", "-N", path],
                   capture_output=True, text=True)
    return before - size_gb(path)


print("=" * 66)
print("  RQ3 — Three-group: A (time) | C (hybrid) | B (ML-driven)")
print(f"  Baseline: {BASELINE_MIN}min | Post-change: {POST_MIN}min | "
      f"Every {INTERVAL_SEC}s")
print("=" * 66)

print(f"\n[Phase 0] Baseline — {BASELINE_MIN} min")
monitor("P0_baseline", BASELINE_MIN, INTERVAL_SEC)
baseline_row = snapshot("P0_baseline_final")
save_row(baseline_row)
baseline_gb = baseline_row["dark_gb"]
print(f"\n  Baseline: {baseline_gb:.4f} GB | CF: {cf(baseline_gb):.8f} kg CO2/hr"
      f" | Annual: {annual(cf(baseline_gb)):.4f} kg/yr")

# ---- Load the high-confidence ROT set produced by the RQ2 classifier ----
rot_path = f"{RESULTS}/rot_high_conf.txt"
if not os.path.exists(rot_path):
    print(f"\n  ERROR: {rot_path} not found. Run km_classifier.py on CT203 first.")
    raise SystemExit(1)

with open(rot_path) as f:
    high_rot_set = {line.strip() for line in f if line.strip()}
print(f"\n  High-confidence ROT files loaded: {len(high_rot_set)}")

cutoff_ts = (datetime.datetime.now()
              - datetime.timedelta(days=365 * CUTOFF_YEARS_A)).timestamp()

# ---------------------------------------------------------------------------
# Group A — time-based, dry run
# ---------------------------------------------------------------------------
print("\n" + "-" * 66)
print(f"[Group A] Time-based only ({CUTOFF_YEARS_A} yr) — DRY-RUN, "
      f"corpus untouched")
a_bytes, a_count = 0, 0
for fname in os.listdir(DARK):
    fpath = os.path.join(DARK, fname)
    if os.path.isfile(fpath) and os.path.getmtime(fpath) < cutoff_ts:
        a_bytes += os.path.getsize(fpath)
        a_count += 1
a_freed_gb = a_bytes / (1024 ** 3)
a_after_gb = baseline_gb - a_freed_gb
print(f"  Files matching >{CUTOFF_YEARS_A} yr: {a_count}")
print(f"  WOULD free: {a_freed_gb:.4f} GB | "
      f"Annual saving: {annual(cf(a_freed_gb)):.4f} kg CO2/yr")

save_row(dict(timestamp=datetime.datetime.now().isoformat(),
              phase="A_time_only_simulated",
              dark_gb=round(a_after_gb, 4),
              file_count=baseline_row["file_count"] - a_count,
              cf_penalty_kg_hr=round(cf(a_after_gb), 8),
              annual_cf_kg=round(annual(cf(a_after_gb)), 4)))

# ---------------------------------------------------------------------------
# Group C — time-based + dedup, real deletions
# ---------------------------------------------------------------------------
print("\n" + "-" * 66)
print(f"[Group C] Hybrid: time-based ({CUTOFF_YEARS_A} yr) + dedup (no ML) "
      f"— REAL execution")
c_before = size_gb(DARK)
print(f"\n  [C1] Deleting files older than {CUTOFF_YEARS_A} years...")
c_del = 0
for fname in os.listdir(DARK):
    fpath = os.path.join(DARK, fname)
    if os.path.isfile(fpath) and os.path.getmtime(fpath) < cutoff_ts:
        os.remove(fpath)
        c_del += 1
c_saved_time = c_before - size_gb(DARK)
print(f"       Deleted {c_del} files, freed {c_saved_time:.4f} GB")
save_row(snapshot("C1_after_time_delete"))
time.sleep(max(2, INTERVAL_SEC * 0.5))

print("\n  [C2] Deduplicating survivors...")
c_saved_dedup = fdupes_real(DARK)
print(f"       Dedup freed {c_saved_dedup:.4f} GB")
save_row(snapshot("C2_after_dedup"))
c_after_gb = size_gb(DARK)
c_freed_gb = baseline_gb - c_after_gb
print(f"\n  Group C total freed: {c_freed_gb:.4f} GB | "
      f"Remaining: {c_after_gb:.4f} GB")
monitor("C_post_change", POST_MIN * 0.3, INTERVAL_SEC)

# ---------------------------------------------------------------------------
# Group B — ML-driven pruning + cold migration, on Group C survivors
# ---------------------------------------------------------------------------
print("\n" + "-" * 66)
print("[Group B] Intelligent pruning — REAL, on Group C survivors")
print("  Targets residual ROT missed by time-based + dedup")
print(f"  ROT threshold: prob_dark >= {ROT_HIGH_THRESHOLD}")

print("\n  [B1] Deleting high-confidence ML ROT survivors...")
b_before = size_gb(DARK)
b_del = 0
for fname in os.listdir(DARK):
    if fname in high_rot_set:
        fpath = os.path.join(DARK, fname)
        if os.path.exists(fpath):
            os.remove(fpath)
            b_del += 1
b_saved_rot = b_before - size_gb(DARK)
print(f"       Deleted {b_del} files, freed {b_saved_rot:.4f} GB")
save_row(snapshot("B1_after_ML_rot_delete"))
time.sleep(max(2, INTERVAL_SEC * 0.5))

print(f"\n  [B2] Migrating remaining aged files to cold storage "
      f"(>{COLD_MIGRATE_YEARS} yr)...")
cold_cutoff = (datetime.datetime.now()
               - datetime.timedelta(days=365 * COLD_MIGRATE_YEARS)).timestamp()
b_before_mig = size_gb(DARK)
mig = 0
for fname in os.listdir(DARK):
    fpath = os.path.join(DARK, fname)
    if os.path.isfile(fpath) and os.path.getmtime(fpath) < cold_cutoff:
        shutil.move(fpath, os.path.join(COLD, fname))
        mig += 1
b_saved_mig = b_before_mig - size_gb(DARK)
cold_total = size_gb(COLD)
print(f"       Migrated {mig} files ({b_saved_mig:.4f} GB) | "
      f"Cold archive total on disk: {cold_total:.4f} GB")
save_row(snapshot("B2_after_cold_migration"))

print(f"\n  [Post-change monitoring — {POST_MIN} min]")
monitor("B_post_change", POST_MIN, INTERVAL_SEC)
final_row = snapshot("B_final")
save_row(final_row)
b_after_gb = final_row["dark_gb"]
b_freed_gb = baseline_gb - b_after_gb

# ---------------------------------------------------------------------------
# Final comparison
# ---------------------------------------------------------------------------
print("\n" + "=" * 66)
print("  FINAL COMPARISON — RQ3")
print("=" * 66)
W = 30
print(f"{'Metric':<{W}} {'Group A':>12} {'Group C':>12} {'Group B':>12}")
print("-" * 66)
print(f"{'Baseline dark (GB)':<{W}} {baseline_gb:>12.4f} {baseline_gb:>12.4f} "
      f"{baseline_gb:>12.4f}")
print(f"{'Remaining (GB)':<{W}} {a_after_gb:>12.4f} {c_after_gb:>12.4f} "
      f"{b_after_gb:>12.4f}")
print(f"{'Freed (GB)':<{W}} {a_freed_gb:>12.4f} {c_freed_gb:>12.4f} "
      f"{b_freed_gb:>12.4f}")
print(f"{'CF delta (kg CO2/hr)':<{W}} {cf(a_freed_gb):>12.8f} "
      f"{cf(c_freed_gb):>12.8f} {cf(b_freed_gb):>12.8f}")
print(f"{'Annual CO2 saved (kg/yr)':<{W}} {annual(cf(a_freed_gb)):>12.4f} "
      f"{annual(cf(c_freed_gb)):>12.4f} {annual(cf(b_freed_gb)):>12.4f}")
print("-" * 66)
b_vs_a = ((b_freed_gb - a_freed_gb) / a_freed_gb * 100) if a_freed_gb > 0 else float("inf")
b_vs_c = ((b_freed_gb - c_freed_gb) / c_freed_gb * 100) if c_freed_gb > 0 else float("inf")
c_vs_a = ((c_freed_gb - a_freed_gb) / a_freed_gb * 100) if a_freed_gb > 0 else float("inf")
print(f"  C vs A: {c_vs_a:+.1f}%  |  B vs A: {b_vs_a:+.1f}%  |  "
      f"B vs C: {b_vs_c:+.1f}%")

with open(f"{RESULTS}/rq3_summary.json", "w") as f:
    json.dump({
        "corpus": "real",
        "baseline_gb": baseline_gb,
        "constants": {"PUE": PUE, "epsilon_kwh_per_gb": EPSILON,
                      "carbon_intensity_bd": CARBON},
        "group_a": {
            "method": f"time-based ({CUTOFF_YEARS_A}yr) dry-run",
            "files_matched": a_count,
            "storage_freed_gb": round(a_freed_gb, 4),
            "cf_reduction": round(cf(a_freed_gb), 8),
            "annual_co2_saved": round(annual(cf(a_freed_gb)), 4)},
        "group_c": {
            "method": f"time-based ({CUTOFF_YEARS_A}yr)+dedup no ML",
            "time_deleted": c_del,
            "time_freed_gb": round(c_saved_time, 4),
            "dedup_freed_gb": round(c_saved_dedup, 4),
            "storage_freed_gb": round(c_freed_gb, 4),
            "cf_reduction": round(cf(c_freed_gb), 8),
            "annual_co2_saved": round(annual(cf(c_freed_gb)), 4)},
        "group_b": {
            "method": "dedup+ML-ROT+cold-migrate",
            "rot_deleted": b_del,
            "rot_freed_gb": round(b_saved_rot, 4),
            "migrated_count": mig,
            "migrated_gb": round(b_saved_mig, 4),
            # Bytes this run moved into the cold archive. Reported as a
            # run-scoped delta so a leftover archive from an earlier run
            # cannot be mistaken for this run's result.
            "cold_archive_gb": round(b_saved_mig, 4),
            "cold_archive_total_gb": round(cold_total, 4),
            "storage_freed_gb": round(b_freed_gb, 4),
            "cf_reduction": round(cf(b_freed_gb), 8),
            "annual_co2_saved": round(annual(cf(b_freed_gb)), 4)},
        "comparisons": {"C_vs_A_pct": round(c_vs_a, 2),
                        "B_vs_A_pct": round(b_vs_a, 2),
                        "B_vs_C_pct": round(b_vs_c, 2)},
    }, f, indent=2)

print(f"\n  Timeline : {LOG_CSV}")
print(f"  Summary  : {RESULTS}/rq3_summary.json")
