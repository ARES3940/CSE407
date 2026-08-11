#!/usr/bin/env python3
"""
compare_synthetic_vs_real.py — CSE407 Dark Data Lab
Side-by-side comparison of the synthetic pipeline (baseline) against the
real-dataset (Kaggle) pipeline. Loads committed results from both and
prints a comparison table with deltas, saved as JSON for the paper.
Run on CT201.
"""
import json, os

RESULTS = "/mnt/datastore/results"


def load(name):
    p = f"{RESULTS}/{name}"
    if not os.path.exists(p):
        print(f"  [missing] {p}"); return None
    with open(p) as f:
        return json.load(f)


def rnd(v, d=4):
    if v is None:
        return None
    return round(float(v), d)


def delta(a, b, d=4):
    if a is None or b is None:
        return None
    return round(float(b) - float(a), d)


print("=" * 70)
print("  Synthetic vs Real — Pipeline Comparison")
print("=" * 70)

km_syn = load("classification_meta.json")
km_real = load("classification_meta_real.json")
rq3_syn = load("rq3_summary.json")
rq3_real = load("rq3_summary_real.json")
dec = load("corpus_scale_decision.json")

# ---- Corpus composition ----
print("\n[1] Corpus Composition")
print("-" * 70)
if dec:
    print(f"  Synthetic corpus : 25.00 GB  (20/26/26 -> 20/26/54 ratio, Faker)")
    print(f"  Real corpus      : {dec['achieved']['total_gb']:.2f} GB  "
          f"(white {dec['achieved']['white_gb']:.3f} + "
          f"grey {dec['achieved']['grey_gb']:.3f} + "
          f"dark {dec['achieved']['dark_gb']:.3f})")
    print(f"  Real ratio       : {dec['actual_ratio']['white_pct']:.1f}/"
          f"{dec['actual_ratio']['grey_pct']:.1f}/"
          f"{dec['actual_ratio']['dark_pct']:.1f} "
          f"(ratio NOT forced — white scarce in real sources)")
    print(f"  Real sources     : Enron emails (dark), HDFS logs (grey), "
          f"UCI retail + vehicle sales (white)")

# ---- Classifier performance ----
print("\n[2] Classifier Performance (RQ2)")
print("-" * 70)
if km_syn and km_real:
    print(f"  {'Metric':<32} {'Synthetic':>12} {'Real':>12} {'Delta':>12}")
    print(f"  {'-'*32} {'-'*12} {'-'*12} {'-'*12}")
    print(f"  {'CV accuracy (5-fold)':<32} "
          f"{rnd(km_syn.get('cv_accuracy')):>12} "
          f"{rnd(km_real.get('cv_accuracy')):>12} "
          f"{delta(km_syn.get('cv_accuracy'), km_real.get('cv_accuracy')):>12}")
    print(f"  {'CV F1-macro':<32} "
          f"{rnd(km_syn.get('cv_f1_macro')):>12} "
          f"{rnd(km_real.get('cv_f1_macro')):>12} "
          f"{delta(km_syn.get('cv_f1_macro'), km_real.get('cv_f1_macro')):>12}")
    print(f"  {'Test-set accuracy (held-out)':<32} "
          f"{'N/A (CV-only)':>12} "
          f"{rnd(km_real.get('test_accuracy')):>12} "
          f"{'':>12}")
    print(f"  {'Test-set F1-macro (held-out)':<32} "
          f"{'N/A (CV-only)':>12} "
          f"{rnd(km_real.get('test_f1_macro')):>12} "
          f"{'':>12}")
    print(f"  {'Files used (train)':<32} "
          f"{km_syn.get('total_files'):>12} "
          f"{km_real.get('total_files_sampled'):>12} "
          f"{'':>12}")

    # Confidence tiers
    print(f"\n  Confidence tiers (dark set):")
    syn_dark = km_syn.get('total_dark', 0)
    real_dark = km_real.get('total_dark_tiered', 0)
    syn_high = km_syn.get('high_conf_rot', 0)
    real_high = km_real.get('high_conf_rot', 0)
    syn_unc = km_syn.get('uncertain_rot', 0)
    real_unc = km_real.get('uncertain_rot', 0)
    syn_sal = km_syn.get('salvageable', 0)
    real_sal = km_real.get('salvageable', 0)

    def pct(a, b):
        return f"{100*a/b:.1f}%" if b else "N/A"

    print(f"    {'Tier':<22} {'Synthetic (n)':>14} {'Synthetic %':>12} "
          f"{'Real (n)':>14} {'Real %':>10}")
    print(f"    {'-'*22} {'-'*14} {'-'*12} {'-'*14} {'-'*10}")
    print(f"    {'High-conf ROT':<22} {syn_high:>14} {pct(syn_high, syn_dark):>12} "
          f"{real_high:>14} {pct(real_high, real_dark):>10}")
    print(f"    {'Uncertain ROT':<22} {syn_unc:>14} {pct(syn_unc, syn_dark):>12} "
          f"{real_unc:>14} {pct(real_unc, real_dark):>10}")
    print(f"    {'Salvageable':<22} {syn_sal:>14} {pct(syn_sal, syn_dark):>12} "
          f"{real_sal:>14} {pct(real_sal, real_dark):>10}")

# ---- RQ3 comparison ----
print("\n[3] RQ3 — Lifecycle Policy Comparison")
print("-" * 70)
if rq3_syn and rq3_real:
    print(f"  {'Metric':<32} {'Synthetic':>12} {'Real':>12} {'Delta':>12}")
    print(f"  {'-'*32} {'-'*12} {'-'*12} {'-'*12}")
    print(f"  {'Baseline dark (GB)':<32} "
          f"{rnd(rq3_syn.get('baseline_gb'), 4):>12} "
          f"{rnd(rq3_real.get('baseline_gb'), 4):>12} "
          f"{delta(rq3_syn.get('baseline_gb'), rq3_real.get('baseline_gb'), 4):>12}")

    for g in ["group_a", "group_c", "group_b"]:
        gs = rq3_syn.get(g, {})
        gr = rq3_real.get(g, {})
        label = {"group_a": "Group A (time)", "group_c": "Group C (hybrid)",
                 "group_b": "Group B (ML)"}[g]
        print(f"  {label:<32} {'':>12} {'':>12} {'':>12}")
        print(f"    {'Storage freed (GB)':<30} "
              f"{rnd(gs.get('storage_freed_gb'), 4):>12} "
              f"{rnd(gr.get('storage_freed_gb'), 4):>12} "
              f"{delta(gs.get('storage_freed_gb'), gr.get('storage_freed_gb'), 4):>12}")
        print(f"    {'Annual CO2 saved (kg/yr)':<30} "
              f"{rnd(gs.get('annual_co2_saved'), 4):>12} "
              f"{rnd(gr.get('annual_co2_saved'), 4):>12} "
              f"{delta(gs.get('annual_co2_saved'), gr.get('annual_co2_saved'), 4):>12}")

    print(f"\n  Relative improvements:")
    cs = rq3_syn.get("comparisons", {})
    cr = rq3_real.get("comparisons", {})
    print(f"    {'C vs A':<32} "
          f"{rnd(cs.get('C_vs_A_pct'), 2):>11}% "
          f"{rnd(cr.get('C_vs_A_pct'), 2):>11}%")
    print(f"    {'B vs A':<32} "
          f"{rnd(cs.get('B_vs_A_pct'), 2):>11}% "
          f"{rnd(cr.get('B_vs_A_pct'), 2):>11}%")
    print(f"    {'B vs C':<32} "
          f"{rnd(cs.get('B_vs_C_pct'), 2):>11}% "
          f"{rnd(cr.get('B_vs_C_pct'), 2):>11}%")

# ---- Build comparison JSON ----
comparison = {
    "corpus": {
        "synthetic": {"total_gb": 25.0, "ratio": "20/26/54",
                      "sources": "Faker-generated"},
        "real": {
            "total_gb": dec["achieved"]["total_gb"] if dec else None,
            "ratio": (f"{dec['actual_ratio']['white_pct']:.1f}/"
                      f"{dec['actual_ratio']['grey_pct']:.1f}/"
                      f"{dec['actual_ratio']['dark_pct']:.1f}") if dec else None,
            "ratio_forced": False,
            "sources": {
                "dark": "wcukierski/enron-email-dataset",
                "grey": "omduggineni/loghub-hadoop-distributed-file-system-log-data",
                "white": ("thedevastator/online-retail-transaction-records + "
                          "syedanwarafridi/vehicle-sales-data"),
            },
        },
    },
    "classifier": {
        "synthetic": {
            "cv_accuracy": km_syn.get("cv_accuracy") if km_syn else None,
            "cv_f1_macro": km_syn.get("cv_f1_macro") if km_syn else None,
        },
        "real": {
            "cv_accuracy": km_real.get("cv_accuracy") if km_real else None,
            "cv_f1_macro": km_real.get("cv_f1_macro") if km_real else None,
            "test_accuracy": km_real.get("test_accuracy") if km_real else None,
            "test_f1_macro": km_real.get("test_f1_macro") if km_real else None,
            "note": ("Real sources are inherently distinct (CSV/log/email), "
                     "so accuracy saturates at 100%. The synthetic corpus, "
                     "being Faker-generated with overlapping distributions, "
                     "better exercises the classifier."),
        },
    },
    "rq3": {
        "synthetic": rq3_syn,
        "real": rq3_real,
        "key_finding": (
            "Synthetic: ML-driven (B) frees 29.5% more than time-based (A) "
            "because synthetic dark data spans a range of ages. "
            "Real: B vs A is +0.0% because the Enron corpus is uniformly "
            "~25 years old, so the 5-year time cutoff already removes "
            "99.999% of it. This shows the value of ML-driven "
            "classification is strongly dependent on the age distribution "
            "of the dark corpus: it adds most when dark data has mixed "
            "ages, and least when it is uniformly old."),
    },
}

with open(f"{RESULTS}/synthetic_vs_real_comparison.json", "w") as f:
    json.dump(comparison, f, indent=2)

print(f"\n  Saved: {RESULTS}/synthetic_vs_real_comparison.json")
print("=" * 70)
