# Methodology — Dark Data Laboratory (Publication Refactor v2)

## 1. Datasheet-Calibrated Power & Net Carbon Model

All storage parameters are centralized in `config/experiment.yaml` using **SI decimal units** (`1 TB = 1000 GB`, `1 W/TB = 1e-6 kWh/GB/hr`):

| Tier | Active Power (W/TB) | Idle Enclosure (W/TB) | Replication ($R$) | Embodied (kg CO₂e/TB/yr) |
|---|---:|---:|---:|---:|
| `white` (NVMe/SSD array) | 2.5 | 0.50 | 3 | 2.2 |
| `grey` (Enterprise 16 TB HDD) | 1.2 | 0.30 | 2 | 2.2 |
| `dark` (Enterprise 16 TB HDD) | 1.2 | 0.30 | 2 | 2.2 |
| `cold` (Spun-down archive HDD) | 0.3 | 0.15 | 1 | 2.2 |

Additional terms:
- Backup overhead: `8%` of active replicated storage power.
- Facility overhead: `PUE = 1.58` (sensitivity: `1.15`, `1.35`, `1.58`). Approximates cooling and power-delivery overhead.
- Grid carbon intensity: Bangladesh baseline `0.596 kg CO₂/kWh` (sensitivity: Norway `0.02`, EU avg `0.25`, US avg `0.38`).
- Deprovisioning lag: $\text{realized}(t) = 1 - e^{-t/\tau}$ with $\tau = 7.0\text{ days}$.
- Embodied carbon: amortized over a 5-year drive lifecycle, representing deferred capacity expansion on growing estates.

For a lifecycle policy moving dark storage from baseline $V_{\text{dark},0}$ to remaining hot dark $V_{\text{dark},1}$ and cold archive $V_{\text{cold}}$:

$$\text{CO}_2^{\text{op}} = \text{PUE} \cdot \left[\sum_t V_t R_t \left(\varepsilon_t (1 + f_{\text{bak}}) + \varepsilon^{\text{idle}}_t\right) \cdot 10^{-6}\right] \cdot 8760 \cdot C_{\text{grid}}$$

$$\text{CO}_2^{\text{emb}} = \sum_t \left(\frac{V_t}{1000}\right) R_t \cdot e_{\text{drive}}$$

$$\text{Net CO}_2\text{ Saved} = \underbrace{\left(\text{CO}_2^{\text{dark},0} - \text{CO}_2^{\text{dark},1}\right)}_{\text{gross}} - \text{CO}_2^{\text{cold}}(R_c=1) - C_{\text{train}} - \frac{J_{\text{infer}} + J_{\text{mig}}}{3.6 \times 10^6}\cdot \text{PUE}\cdot C_{\text{grid}}$$

At `PUE = 1.58`, `C = 0.596`:
- **1 TB `dark` (`R_d = 2`):** `26.3312` operational + `4.4000` embodied = **`30.7312 kg CO₂/yr`** (fixing the ~350×–1,000× unit error of the legacy `0.00065 kWh/GB/hr` formula).
- **1 TB `cold` (`R_c = 1`):** `3.9101` operational + `2.2000` embodied = **`6.1101 kg CO₂/yr`**.

## 2. Production Datasets & Leakage-Free Temporal Split

Three public production corpora replace synthetic content:
1. **Enron Email Dataset** (`wcukierski/enron-email-dataset`): authentic RFC-822 corporate emails (`1999–2002`). Folder semantics assign `white` (`inbox`/`sent`), `grey` (`all_documents`/archive), and `dark` (`deleted_items`/`rot_duplicate`).
2. **Zanbil Web Server Access Logs** (`eliasdabbas/web-server-access-logs`): authentic Nginx logs (`Jan 2019`). Features and `last_access_ts` come strictly from the first 70% history window (`< T_hist`); labels come strictly from the final 30% future window (`>= T_hist`).
3. **arXiv Multi-Version Papers** (`Cornell-University/arxiv` metadata + Google Cloud public PDF mirror `https://storage.googleapis.com/arxiv-dataset/arxiv/arxiv/pdf`): superseded versions (`v1`, `v2` when newer exist) are labeled `dark` (`rot_superseded`) across all years, preserving timestamp overlap with `white` and `grey`.

Because Enron (1999–2002), Zanbil (2019), and arXiv (2007–2026) span distinct eras, `split_temporal_manifest()` enforces **per-source** chronological cutoffs `T_split[s]` at the 70th percentile so every source satisfies `max(train_ts[s]) <= min(test_ts[s])` while preserving all 3 sources and all 7 extensions (`.csv`, `.eml`, `.json`, `.log`, `.pdf`, `.tex`, `.txt`) in both splits.

### SHAP Leak Audit (v3 → v4)

Inspecting Tree SHAP importances after Kaggle kernel **v3** revealed two subtle text-serializer leaks:
- Enron raw `.eml` headers contained `X-Folder:` / `X-Origin:` strings (`tfidf:folders sent`, `tfidf:documents origin`).
- arXiv metadata stubs contained literal `"version": "v1"` / `"v2"` markers (`tfidf:version v1`, `tfidf:v2`).

Stripping those fields in `dataset_split.py` (enforced by `tests/test_leakage.py`) dropped the inflated `km_plus_metadata / lightgbm` CV score (`F1 = 0.8389`) and revealed the honest leak-free result in **v4**: `4 KB text alone` hovers near `0.525–0.533` Macro F1, while `metadata_only / random_forest` wins cleanly (`F1 = 0.7478 ± 0.0327`, `Dark PR-AUC = 0.8869 ± 0.0391`) with 600× fewer features (`5` vs `3005`).

## 3. Fair Five-Policy RQ3 Design & Statistical Testing

Each policy runs independently on a clean LVM-thin snapshot rollback of `CT211` (`pct rollback 211 pre_rq3_clean`), with `CT214` cold storage cleared and host page caches dropped (`sync && echo 3 > /proc/sys/vm/drop_caches`) before every run:

- **`P1_ttl5`**: delete `age > 5 yr`.
- **`P2_ttl5_dedup`**: cross-directory byte-verified dedup (retaining `white`/newest copy), then delete survivors `age > 5 yr`.
- **`P3_ttl3_cold_noml`**: cross-directory dedup, delete `age > 5 yr`, migrate `3 yr < age <= 5 yr` to cold (`R_c = 1`).
- **`P4_ml_dedup_cold`**: cross-directory dedup, delete ML high-confidence ROT (`prob_dark >= 0.80`), migrate uncertain ROT (`0.60 <= prob_dark < 0.80`) and aged non-ROT (`age > 3 yr`) to cold (`R_c = 1`).
- **`P5_oracle`**: delete true ROT (`rot_duplicate`, `rot_superseded`, `rot_deleted`, `rot_obsolete`), migrate `cold_salvageable` to cold (`R_c = 1`), zero false deletions.

Six paired seeds (`[7, 19, 42, 73, 101, 137]`) draw identical stratified 80% slices across `P1`–`P5` within each seed so two-sided paired Wilcoxon signed-rank tests (`scipy.stats.wilcoxon`) can achieve $p < 0.05$ (minimum attainable two-sided $p = 2/2^6 = 0.03125$).

## 4. Key Limitations

1. **Testbed scale:** The materialized `CT211` held-out slice (`9,001` files, `0.6139 GB`, `399` real GCS PDFs) validates mechanics and overhead scaling; larger enterprise projections (`10 TB–1 PB`) are modeled via `multi_org_simulation.py`.
2. **Temporal distribution shift:** In Enron, `rot_deleted` occurs disproportionately after `T_split_enron` (`3` train vs `1,129` test), causing the frozen `metadata_only / random_forest` model to act conservatively on out-of-time data (`FDR_white = 0.04%`, `recall @ 0.80 = 1.92%`, routing most aged files safely to `R_c = 1` cold storage rather than deleting them).
3. **Cooling approximated via PUE:** Facility cooling is approximated via scalar PUE multipliers (`1.15`, `1.35`, `1.58`), not chiller telemetry.
4. **Host-bracketed RAPL:** Unprivileged `CT213` cannot read `0400 root:root` RAPL sysfs directly; host-side `package-0` RAPL brackets include ambient host activity and are reported alongside container-internal `cpu_tdp_fallback`.
