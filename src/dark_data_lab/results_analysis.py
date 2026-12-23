"""Aggregate 6-seed RQ3 runs, run Wilcoxon tests, and generate LaTeX tables & PDF figures."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
from scipy.stats import wilcoxon

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from dark_data_lab.config import ExperimentConfig, build_repro_metadata, load_config
from dark_data_lab.rq3_experiment import POLICIES

POLICY_SHORT: dict[str, str] = {
    "P1_ttl5": "P1: TTL-5yr",
    "P2_ttl5_dedup": "P2: TTL-5yr+Dedup",
    "P3_ttl3_cold_noml": "P3: TTL-3yr+Cold",
    "P4_ml_dedup_cold": "P4: ML-KM+Cold",
    "P5_oracle": "P5: Oracle",
}


def _safe_wilcoxon(a: np.ndarray, b: np.ndarray) -> dict[str, Any]:
    diff = a - b
    if len(diff) < 2 or np.allclose(diff, 0.0):
        return {
            "n": int(len(diff)),
            "statistic": None,
            "p_value_two_sided": 1.0,
            "mean_diff": float(diff.mean()) if len(diff) else 0.0,
            "note": "zero_difference_or_insufficient_n",
        }
    res = wilcoxon(a, b, alternative="two-sided", zero_method="wilcox")
    return {
        "n": int(len(diff)),
        "statistic": round(float(res.statistic), 6),
        "p_value_two_sided": round(float(res.pvalue), 6),
        "mean_diff": round(float(diff.mean()), 8),
        "note": "ok",
    }


def _latex_escape(s: str) -> str:
    return s.replace("_", "\\_").replace("%", "\\%").replace("&", "\\&")


def _write_rq2_table(bench: dict[str, Any], out_path: Path) -> None:
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{RQ2 Chronological 5-Fold CV Ablation Study (Mean $\pm$ SD, leak-free).}",
        r"\label{tab:rq2_ablations}",
        r"\begin{tabular}{llccc}",
        r"\toprule",
        r"Feature Set & Model & Accuracy & Macro F1 & Dark PR-AUC \\",
        r"\midrule",
    ]
    ab_labels = {
        "metadata_only": "Metadata Only",
        "km_text_only": "4 KB Text Only",
        "km_plus_metadata": "KM + Metadata",
    }
    mn_labels = {
        "logistic_regression": "LogReg",
        "random_forest": "RandomForest",
        "lightgbm": "LightGBM",
    }
    for ab, models in bench["cv_results"].items():
        for mn, m in models.items():
            mark = r"$\star$ " if (ab == bench["best_ablation"] and mn == bench["best_model"]) else ""
            lines.append(
                f"{mark}{ab_labels.get(ab, ab)} & {mn_labels.get(mn, mn)} & "
                f"{m['accuracy_mean']:.4f} $\\pm$ {m['accuracy_std']:.4f} & "
                f"{m['f1_macro_mean']:.4f} $\\pm$ {m['f1_macro_std']:.4f} & "
                f"{m['dark_pr_auc_mean']:.4f} $\\pm$ {m['dark_pr_auc_std']:.4f} \\\\"
            )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _format_breakeven(tb: float | None) -> str:
    if tb is None:
        return "---"
    if tb < 0.001:
        return f"{tb * 1e6:.1f} MB"
    if tb < 1.0:
        return f"{tb * 1e3:.2f} GB"
    return f"{tb:.3f} TB"


def _write_rq3_table(summary: dict[str, Any], out_path: Path) -> None:
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{RQ3 Fair Policy Comparison (6 paired seeds, Mean $\pm$ SD, per-source TTL epochs, full $R_c=1$ cold residual on all migrated bytes, Kaggle CodeCarbon $C_{\text{train}}$, and on-prem Intel RAPL $C_{\text{infer}}$).}",
        r"\label{tab:rq3_policies}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lcccccccccc}",
        r"\toprule",
        r"Policy & Dedup (MB) & Deleted (MB) & Cold (MB) & White FDR (\%) & White Cold-FPR (\%) & Salv. Del & Net CO$_2$ Saved (kg/yr) & Break-Even & $p$ vs P4 (CO$_2$) & $p$ vs P4 (FDR) \\",
        r"\midrule",
    ]
    tests = summary["wilcoxon_tests"]
    for p in POLICIES:
        s = summary["policies"][p]
        p_co2 = "---"
        p_fdr = "---"
        if p in ("P1_ttl5", "P2_ttl5_dedup", "P3_ttl3_cold_noml"):
            k = f"P4_vs_{p}"
            p_co2 = f"{tests['net_co2_saved_kg_yr'][k]['p_value_two_sided']:.4f}"
            p_fdr = f"{tests['white_fdr_count_pct'][k]['p_value_two_sided']:.4f}"
        be = _format_breakeven(s["breakeven_corpus_tb_mean"]) if p == "P4_ml_dedup_cold" else "---"
        lines.append(
            f"{_latex_escape(POLICY_SHORT[p])} & "
            f"{s['dedup_mb_mean']:.1f} $\\pm$ {s['dedup_mb_std']:.1f} & "
            f"{s['deleted_mb_mean']:.1f} $\\pm$ {s['deleted_mb_std']:.1f} & "
            f"{s['cold_mb_mean']:.1f} $\\pm$ {s['cold_mb_std']:.1f} & "
            f"{s['white_fdr_pct_mean']:.2f} $\\pm$ {s['white_fdr_pct_std']:.2f} & "
            f"{s['white_cold_fpr_pct_mean']:.2f} $\\pm$ {s['white_cold_fpr_pct_std']:.2f} & "
            f"{s['salvageable_del_mean']:.1f} & "
            f"{s['net_co2_saved_mean']:.5f} $\\pm$ {s['net_co2_saved_std']:.5f} & "
            f"{be} & {p_co2} & {p_fdr} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table}"])
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_multiorg_table(mo: dict[str, Any], out_path: Path) -> None:
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Multi-Organization Scaling Projections (Net CO$_2$ Saved, kg/yr, regulatory holds at $R_c=1$, PUE=1.58, C=0.596).}",
        r"\label{tab:multiorg_scaling}",
        r"\begin{tabular}{lcccc}",
        r"\toprule",
        r"Sector & Hold (\%) & 10 TB & 100 TB & 1 PB \\",
        r"\midrule",
    ]
    for org_name, data in mo["organizations"].items():
        label = _latex_escape(org_name.replace("Org_", "").replace("_", " "))
        hold_pct = 100.0 * data["mandatory_hold_fraction"]
        s10 = data["scales"]["10_TB"]["default_result"]["net_co2_saved_kg_yr"]
        s100 = data["scales"]["100_TB"]["default_result"]["net_co2_saved_kg_yr"]
        s1000 = data["scales"]["1000_TB"]["default_result"]["net_co2_saved_kg_yr"]
        lines.append(f"{label} & {hold_pct:.0f}\\% & {s10:,.1f} & {s100:,.1f} & {s1000:,.1f} \\\\")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _plot_ablation_models(bench: dict[str, Any], out_path: Path) -> None:
    ablations = list(bench["cv_results"].keys())
    models = list(bench["cv_results"][ablations[0]].keys())
    x = np.arange(len(ablations))
    width = 0.25
    colors = ["#4c78a8", "#f58518", "#54a24b"]
    labels = {"logistic_regression": "LogReg", "random_forest": "RandomForest", "lightgbm": "LightGBM"}

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
    for i, mn in enumerate(models):
        f1_m = [bench["cv_results"][ab][mn]["f1_macro_mean"] for ab in ablations]
        f1_s = [bench["cv_results"][ab][mn]["f1_macro_std"] for ab in ablations]
        pr_m = [bench["cv_results"][ab][mn]["dark_pr_auc_mean"] for ab in ablations]
        pr_s = [bench["cv_results"][ab][mn]["dark_pr_auc_std"] for ab in ablations]
        axes[0].bar(x + (i - 1) * width, f1_m, width, yerr=f1_s, capsize=3, color=colors[i], label=labels[mn])
        axes[1].bar(x + (i - 1) * width, pr_m, width, yerr=pr_s, capsize=3, color=colors[i], label=labels[mn])

    for ax, title in ((axes[0], "Macro F1 (5-fold Chrono CV)"), (axes[1], "Dark PR-AUC (5-fold Chrono CV)")):
        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels(["Metadata", "4 KB Text", "KM+Meta"])
        ax.set_ylim(0.0, 1.05)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
    axes[1].legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_pareto_fdr(bench: dict[str, Any], out_path: Path) -> None:
    sweep = bench["threshold_sweep"]
    thetas = [r["threshold"] for r in sweep]
    recalls = [100.0 * r["dark_recall"] for r in sweep]
    fdr_w = [100.0 * r["fdr_white"] for r in sweep]
    fdr_s = [100.0 * r["fdr_salvageable"] for r in sweep]
    th_sel = bench.get("theta_selection", {})
    th_high = th_sel.get("chosen_theta_high")
    th_mid = th_sel.get("chosen_theta_mid")

    fig, ax = plt.subplots(figsize=(6.8, 4.4))
    ax.plot(fdr_w, recalls, "o-", color="#e45756", linewidth=2, label="White FDR vs Dark Recall")
    ax.plot(fdr_s, recalls, "s--", color="#4c78a8", linewidth=1.6, label="Salvageable FDR vs Dark Recall")
    for th, fw, rc in zip(thetas, fdr_w, recalls):
        if th_high is not None and abs(th - float(th_high)) < 1e-6:
            ax.scatter([fw], [rc], s=110, color="#2ca02c", zorder=5, edgecolor="#111111", label=f"Selected θ_high={th:.2f}")
            ax.annotate(f"θ_high={th:.2f}", (fw, rc), textcoords="offset points", xytext=(7, 5), fontsize=8, fontweight="bold")
        elif th_mid is not None and abs(th - float(th_mid)) < 1e-6:
            ax.scatter([fw], [rc], s=95, color="#f58518", zorder=5, edgecolor="#111111", label=f"Selected θ_mid={th:.2f}")
            ax.annotate(f"θ_mid={th:.2f}", (fw, rc), textcoords="offset points", xytext=(7, -8), fontsize=8, fontweight="bold")
        elif th in (0.35, 0.50, 0.80, 0.95):
            ax.annotate(f"θ={th:.2f}", (fw, rc), textcoords="offset points", xytext=(6, 4), fontsize=7.5)
    ax.axvline(1.0, color="#333333", linestyle=":", linewidth=1.2, label="1% FDR Safety Target")
    ax.set_xlabel("False Deletion Rate (%)")
    ax.set_ylabel("Dark Recall (%)")
    ax.set_title("RQ2 Confidence Threshold Pareto Curve (Calibrated OOF)")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(frameon=False, loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_policy_comparison(summary: dict[str, Any], out_path: Path) -> None:
    labels = [POLICY_SHORT[p] for p in POLICIES]
    x = np.arange(len(POLICIES))
    net_m = [summary["policies"][p]["net_co2_saved_mean"] for p in POLICIES]
    net_s = [summary["policies"][p]["net_co2_saved_std"] for p in POLICIES]
    fdr_m = [summary["policies"][p]["white_fdr_pct_mean"] for p in POLICIES]
    fdr_s = [summary["policies"][p]["white_fdr_pct_std"] for p in POLICIES]
    cfpr_m = [summary["policies"][p]["white_cold_fpr_pct_mean"] for p in POLICIES]
    cfpr_s = [summary["policies"][p]["white_cold_fpr_pct_std"] for p in POLICIES]

    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.2))
    axes[0].bar(x, net_m, yerr=net_s, capsize=3, color=["#72b7b2", "#4c78a8", "#f58518", "#54a24b", "#b279a2"])
    axes[0].set_title("Net Annual CO₂ Saved (kg/yr)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, rotation=22, ha="right")
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)

    axes[1].bar(x, fdr_m, yerr=fdr_s, capsize=3, color=["#e45756", "#e45756", "#f58518", "#54a24b", "#999999"])
    axes[1].axhline(1.0, color="#222222", linestyle=":", linewidth=1.2, label="1% FDR Cap")
    axes[1].set_title("White-File False Deletion Rate (%)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, rotation=22, ha="right")
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)
    axes[1].legend(frameon=False)

    axes[2].bar(x, cfpr_m, yerr=cfpr_s, capsize=3, color=["#72b7b2", "#4c78a8", "#f58518", "#54a24b", "#999999"])
    axes[2].axhline(5.0, color="#222222", linestyle=":", linewidth=1.2, label="5% Cold-FPR Cap")
    axes[2].set_title("White-File False Cold Migration (%)")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(labels, rotation=22, ha="right")
    axes[2].grid(axis="y", linestyle="--", alpha=0.35)
    axes[2].legend(frameon=False)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_multiorg_heatmap(mo: dict[str, Any], out_path: Path) -> None:
    orgs = list(mo["organizations"].keys())
    grids = list(mo["power_model_params"]["grid_sensitivity_kg_per_kwh"].keys())
    mat = np.zeros((len(orgs), len(grids)), dtype=np.float64)
    for i, org in enumerate(orgs):
        sens = mo["organizations"][org]["scales"]["100_TB"]["sensitivity"]
        for j, g in enumerate(grids):
            mat[i, j] = float(sens[g]["1.58"]["net_co2_saved_kg_yr"])

    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    im = ax.imshow(mat, aspect="auto", cmap="YlGn")
    ax.set_xticks(np.arange(len(grids)))
    ax.set_xticklabels(grids)
    ax.set_yticks(np.arange(len(orgs)))
    ax.set_yticklabels([o.replace("Org_", "").replace("_", " ") for o in orgs])
    ax.set_title("100 TB Net CO₂ Saved (kg/yr) — Sector × Grid (PUE=1.58)")
    for i in range(len(orgs)):
        for j in range(len(grids)):
            ax.text(j, i, f"{mat[i, j]:.0f}", ha="center", va="center", fontsize=8, color="#111111")
    fig.colorbar(im, ax=ax, label="Net CO₂ Saved (kg/yr)")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def run_analysis(cfg: ExperimentConfig) -> dict[str, Any]:
    res_dir = cfg.paths.results_dir
    tables_dir = cfg.paths.tables_dir
    figs_dir = cfg.paths.figures_dir
    tables_dir.mkdir(parents=True, exist_ok=True)
    figs_dir.mkdir(parents=True, exist_ok=True)

    bench = json.loads((res_dir / "classification_benchmark.json").read_text(encoding="utf-8"))
    mo = json.loads((res_dir / "multi_org_simulation.json").read_text(encoding="utf-8"))
    runs_raw = json.loads((res_dir / "rq3_runs.json").read_text(encoding="utf-8"))
    runs: list[dict[str, Any]] = runs_raw["runs"]

    by_policy: dict[str, list[dict[str, Any]]] = {p: [] for p in POLICIES}
    for r in runs:
        by_policy[str(r["policy"])].append(r)
    for p in POLICIES:
        by_policy[p].sort(key=lambda r: int(r["seed"]))

    policy_summary: dict[str, Any] = {}
    arrays_co2: dict[str, np.ndarray] = {}
    arrays_fdr: dict[str, np.ndarray] = {}
    arrays_cfpr: dict[str, np.ndarray] = {}

    for p in POLICIES:
        rows = by_policy[p]
        dedup_mb = np.array([r["bytes_deduplicated"] / 1e6 for r in rows], dtype=np.float64)
        deleted_mb = np.array([r["bytes_deleted"] / 1e6 for r in rows], dtype=np.float64)
        freed_mb = dedup_mb + deleted_mb
        cold_mb = np.array([r["bytes_cold_migrated"] / 1e6 for r in rows], dtype=np.float64)
        fdr_pct = np.array([r["white_fdr_count_pct"] for r in rows], dtype=np.float64)
        cfpr_pct = np.array([r.get("white_cold_fpr_count_pct", 0.0) for r in rows], dtype=np.float64)
        salv_del = np.array([r["false_deletions_salvageable_count"] for r in rows], dtype=np.float64)
        net_co2 = np.array([r["net_carbon"]["net_co2_saved_kg_yr"] for r in rows], dtype=np.float64)
        cold_res = np.array([r["net_carbon"]["cold_residual_co2_kg_yr"] for r in rows], dtype=np.float64)
        ft_net = np.array(
            [
                r["four_tier_carbon"]["net_co2_saved_kg_yr"]
                if "four_tier_carbon" in r
                else r["net_carbon"]["net_co2_saved_kg_yr"]
                for r in rows
            ],
            dtype=np.float64,
        )
        violations = int(sum(1 for r in rows if r.get("safety_violation", False)))
        rapl_j = [float(r["host_intel_rapl_joules"]) for r in rows if "host_intel_rapl_joules" in r]
        breakevens = [
            r["net_carbon"]["breakeven_corpus_tb"]
            for r in rows
            if r["net_carbon"]["breakeven_corpus_tb"] is not None
        ]

        arrays_co2[p] = net_co2
        arrays_fdr[p] = fdr_pct
        arrays_cfpr[p] = cfpr_pct
        policy_summary[p] = {
            "n_runs": len(rows),
            "dedup_mb_mean": round(float(dedup_mb.mean()), 4),
            "dedup_mb_std": round(float(dedup_mb.std(ddof=1)) if len(rows) > 1 else 0.0, 4),
            "deleted_mb_mean": round(float(deleted_mb.mean()), 4),
            "deleted_mb_std": round(float(deleted_mb.std(ddof=1)) if len(rows) > 1 else 0.0, 4),
            "freed_mb_mean": round(float(freed_mb.mean()), 4),
            "freed_mb_std": round(float(freed_mb.std(ddof=1)) if len(rows) > 1 else 0.0, 4),
            "cold_mb_mean": round(float(cold_mb.mean()), 4),
            "cold_mb_std": round(float(cold_mb.std(ddof=1)) if len(rows) > 1 else 0.0, 4),
            "white_fdr_pct_mean": round(float(fdr_pct.mean()), 4),
            "white_fdr_pct_std": round(float(fdr_pct.std(ddof=1)) if len(rows) > 1 else 0.0, 4),
            "white_cold_fpr_pct_mean": round(float(cfpr_pct.mean()), 4),
            "white_cold_fpr_pct_std": round(float(cfpr_pct.std(ddof=1)) if len(rows) > 1 else 0.0, 4),
            "salvageable_del_mean": round(float(salv_del.mean()), 4),
            "safety_violation_runs": violations,
            "cold_residual_co2_mean": round(float(cold_res.mean()), 8),
            "net_co2_saved_mean": round(float(net_co2.mean()), 8),
            "net_co2_saved_std": round(float(net_co2.std(ddof=1)) if len(rows) > 1 else 0.0, 8),
            "four_tier_net_co2_saved_mean": round(float(ft_net.mean()), 8),
            "host_intel_rapl_joules_mean": round(float(np.mean(rapl_j)), 4) if rapl_j else None,
            "breakeven_corpus_tb_mean": round(float(np.mean(breakevens)), 6) if breakevens else None,
        }

    wilcoxon_tests = {
        "net_co2_saved_kg_yr": {
            "P4_vs_P3_ttl3_cold_noml": _safe_wilcoxon(arrays_co2["P4_ml_dedup_cold"], arrays_co2["P3_ttl3_cold_noml"]),
            "P4_vs_P2_ttl5_dedup": _safe_wilcoxon(arrays_co2["P4_ml_dedup_cold"], arrays_co2["P2_ttl5_dedup"]),
            "P4_vs_P1_ttl5": _safe_wilcoxon(arrays_co2["P4_ml_dedup_cold"], arrays_co2["P1_ttl5"]),
        },
        "white_fdr_count_pct": {
            "P4_vs_P3_ttl3_cold_noml": _safe_wilcoxon(arrays_fdr["P4_ml_dedup_cold"], arrays_fdr["P3_ttl3_cold_noml"]),
            "P4_vs_P2_ttl5_dedup": _safe_wilcoxon(arrays_fdr["P4_ml_dedup_cold"], arrays_fdr["P2_ttl5_dedup"]),
            "P4_vs_P1_ttl5": _safe_wilcoxon(arrays_fdr["P4_ml_dedup_cold"], arrays_fdr["P1_ttl5"]),
        },
        "white_cold_fpr_count_pct": {
            "P4_vs_P3_ttl3_cold_noml": _safe_wilcoxon(arrays_cfpr["P4_ml_dedup_cold"], arrays_cfpr["P3_ttl3_cold_noml"]),
        },
    }

    corpus_info = None
    hc_path = res_dir / "heldout_corpus_summary.json"
    if hc_path.is_file():
        hc = json.loads(hc_path.read_text(encoding="utf-8"))
        corpus_info = {
            "total_bytes": hc.get("total_bytes"),
            "total_gb_decimal": hc.get("total_gb_decimal"),
            "total_rows": hc.get("audit", {}).get("total_rows"),
            "pdf_fetched_ok": hc.get("pdf_fetched_ok"),
            "pdf_meta_fallbacks": hc.get("pdf_meta_fallbacks"),
            "duplicate_bytes_summary": hc.get("audit", {}).get("duplicate_bytes_summary"),
            "dark_subtypes": hc.get("audit", {}).get("dark_subtypes"),
            "t_split_per_source": hc.get("t_split_per_source"),
        }

    infer_info = None
    inf_path = res_dir / "inference_metrics.json"
    if inf_path.is_file():
        inf = json.loads(inf_path.read_text(encoding="utf-8"))
        infer_info = {
            "n_files": inf.get("n_files"),
            "best_ablation": inf.get("best_ablation"),
            "best_model": inf.get("best_model"),
            "artifact_format": inf.get("artifact_format"),
            "calibration_method": inf.get("calibration_method"),
            "chosen_theta_high": inf.get("chosen_theta_high"),
            "chosen_theta_mid": inf.get("chosen_theta_mid"),
            "heldout_metrics": inf.get("heldout_metrics"),
            "tier_counts": inf.get("tier_counts"),
            "energy": inf.get("energy"),
            "host_intel_rapl": inf.get("host_intel_rapl"),
            "energy_joules_per_1k_files": inf.get("energy_joules_per_1k_files"),
            "latency_ms_per_file": inf.get("latency_ms_per_file"),
            "infer_co2_kg": inf.get("infer_co2_kg"),
        }

    summary = {
        "repro_metadata": build_repro_metadata(cfg),
        "n_paired_seeds": len(cfg.experiment.seeds),
        "corpus": corpus_info,
        "inference": infer_info,
        "model_training": {
            "best_ablation": bench.get("best_ablation"),
            "best_model": bench.get("best_model"),
            "n_train_rows": bench.get("n_train_rows"),
            "codecarbon": bench.get("codecarbon"),
            "theta_selection": bench.get("theta_selection"),
        },
        "policies": policy_summary,
        "wilcoxon_tests": wilcoxon_tests,
    }

    _write_rq2_table(bench, tables_dir / "table_rq2_ablations.tex")
    _write_rq3_table(summary, tables_dir / "table_rq3_policies.tex")
    _write_multiorg_table(mo, tables_dir / "table_multiorg_scaling.tex")

    _plot_ablation_models(bench, figs_dir / "fig_ablation_models.pdf")
    _plot_pareto_fdr(bench, figs_dir / "fig_pareto_fdr_carbon.pdf")
    _plot_policy_comparison(summary, figs_dir / "fig_policy_comparison.pdf")
    _plot_multiorg_heatmap(mo, figs_dir / "fig_multiorg_sensitivity.pdf")

    out_json = res_dir / "final_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Generated 3 LaTeX tables in {tables_dir} and 4 PDF figures in {figs_dir}")
    print(f"Summary saved to {out_json}")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Aggregate RQ3 results & export publication artifacts.")
    parser.add_argument("--config", default="config/experiment.yaml")
    args = parser.parse_args(argv)
    run_analysis(load_config(args.config))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
