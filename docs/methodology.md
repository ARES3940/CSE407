# Methodology — Dark Data Laboratory (Publication Refactor v2.1)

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

For a lifecycle policy moving dark storage from baseline $V_{\text{dark},0}$ to remaining hot dark $V_{\text{dark},1}$ and cold archive $V_{\text{cold}}^{\text{all}}$ (**all** migrated bytes: white + grey + dark):

$$\text{CO}_2^{\text{op}} = \text{PUE} \cdot \left[\sum_t V_t R_t \left(\varepsilon_t (1 + f_{\text{bak}}) + \varepsilon^{\text{idle}}_t\right) \cdot 10^{-6}\right] \cdot 8760 \cdot C_{\text{grid}}$$

$$\text{CO}_2^{\text{emb}} = \sum_t \left(\frac{V_t}{1000}\right) R_t \cdot e_{\text{drive}}$$

$$\text{Net CO}_2\text{ Saved} = \underbrace{\left(\text{CO}_2^{\text{dark},0} - \text{CO}_2^{\text{dark},1}\right)}_{\text{gross}} - \text{CO}_2^{\text{cold}}(V_{\text{cold}}^{\text{all}}, R_c=1) - C_{\text{train}} - \frac{J_{\text{infer}} + J_{\text{mig}}}{3.6 \times 10^6}\cdot \text{PUE}\cdot C_{\text{grid}}$$

`power_model.py` additionally computes conservation-exact 4-tier (`white`, `grey`, `dark`, `cold`) carbon accounting via `FourTierCarbonResult` / `compute_four_tier_net_carbon()`, flagging `safety_violation = True` whenever `white_fdr` or `salvageable_fdr` exceeds its configured cap (`1.0%`) and nulling `safety_constrained_net_co2_saved_kg_yr`.

At `PUE = 1.58`, `C = 0.596`:
- **1 TB `dark` (`R_d = 2`):** `26.3312` operational + `4.4000` embodied = **`30.7312 kg CO₂/yr`**.
- **1 TB `cold` (`R_c = 1`):** `3.9101` operational + `2.2000` embodied = **`6.1101 kg CO₂/yr`**.

## 2. Production Datasets & Leakage-Free Temporal Split

Three public production corpora (`414,395` total records: `290,075` train, `124,320` held-out test) replace synthetic content:
1. **Enron Email Dataset** (`wcukierski/enron-email-dataset`): authentic RFC-822 corporate emails (`1999–2002`). Folder semantics assign `white` (`inbox`/`sent`), `grey` (`all_documents`/archive), and `dark` (`deleted_items`/`rot_duplicate`). Cross-mailbox duplicates are preserved unconditionally (`15,829` exact on-disk duplicate files / `47.46 MB` in the held-out slice).
2. **Zanbil Web Server Access Logs** (`eliasdabbas/web-server-access-logs`): authentic Nginx logs (`Jan 2019`). Features and `last_access_ts` come strictly from the first 70% history window (`< T_hist`); labels come strictly from the final 30% future window (`>= T_hist`).
3. **arXiv Multi-Version Papers** (`Cornell-University/arxiv` metadata + Google Cloud public PDF mirror `https://storage.googleapis.com/arxiv-dataset/arxiv/arxiv/pdf`): superseded versions (`v1`, `v2` when newer exist) are labeled `dark` (`rot_superseded`) across all years. `CT211` streams **`4,878` real GCS PDFs** (`0` fallbacks) to materialize **`10.0109 GB`** total.

Because Enron (`1999–2002`), Zanbil (`2019`), and arXiv (`2007–2026`) span distinct eras, `split_temporal_manifest()` enforces **per-source** chronological cutoffs `T_split[s]` (`enron: 989416800.0`, `zanbil: 1548156976.3`, `arxiv: 1543710418.3`) and records **per-source** reference epochs `ref_ts_per_source` (`enron: 1040459085.0`, `zanbil: 1548228449.0`, `arxiv: 1797428762.0`). All 7 extensions (`.csv`, `.eml`, `.json`, `.log`, `.pdf`, `.tex`, `.txt`) overlap across all 3 classes in both splits.

### Feature Pipeline, Calibration & SHAP Audit (v2.1 / Kaggle v5)

- Text serializers strip Enron `X-Folder`/`X-Origin`/`X-FileName`/`X-From`/`X-To`/`X-cc`/`X-bcc` headers and arXiv `version`/`v1`/`v2`/`created` tags (enforced by `tests/test_leakage.py`).
- Inside each expanding chronological fold (zero test leakage), `km_train.py` fits `TfidfVectorizer(max_features=3000, ngram_range=(1, 2), sublinear_tf=True)` → `TruncatedSVD(n_components=32)` → L2 `Normalizer()` and metadata `StandardScaler()`, giving **`37` balanced dense features** (`32` SVD + `5` standardized metadata).
- Regularized `LGBMClassifier` (`min_child_samples=50`, `colsample_bytree=0.8`, `subsample=0.8`, `reg_lambda=1.0`, `num_leaves=31`) with `km_plus_metadata` won cleanly (`Dark PR-AUC = 0.8157 ± 0.0138`, `Macro F1 = 0.6728 ± 0.0105`, vs `metadata_only` `0.7538 ± 0.0219`). Top Tree SHAP features include `history_access_count` (`0.614`), `days_since_last_access` (`0.273`), `log_age_days` (`0.231`), `svd_21` (`0.104`), and `log_size_kb` (`0.091`).
- True logit-space per-class Platt calibration is fit strictly out-of-fold (`oof_chronological_split`: folds 0–2, `6,749` rows) and evaluated on chronologically later folds 3–4 (`4,502` rows; Brier `0.418284 → 0.416724`). Pareto selection picks `chosen_theta_high = 0.70` (`White FDR ≤ 1.0%`, `Salvageable FDR ≤ 1.0%`) and `chosen_theta_mid = 0.60` (`White Cold-FPR ≤ 5.0%`).

## 3. Fair Five-Policy RQ3 Design & Statistical Testing

Each policy runs independently on a clean LVM-thin snapshot rollback of `CT211` (`pct rollback 211 pre_rq3_clean`), with `CT214` cold storage cleared and host page caches dropped (`sync && echo 3 > /proc/sys/vm/drop_caches`) before every run. TTL cutoffs use **per-source** `ref_ts_per_source`, and `_keeper_priority()` ranks duplicate keepers strictly on observable metadata `(history_access_count, last_access_ts, created_ts, file_id)` (never `ground_truth_label`):

- **`P1_ttl5`**: delete `mtime < ref_ts[src] - 5 yr`.
- **`P2_ttl5_dedup`**: cross-directory byte-verified dedup (sweeping colliding size buckets in `rel_path` order for HDD locality), then delete survivors `age > 5 yr`.
- **`P3_ttl3_cold_noml`**: cross-directory dedup, delete `age > 5 yr`, migrate `3 yr < age <= 5 yr` to cold (`R_c = 1`).
- **`P4_ml_dedup_cold`**: cross-directory dedup, delete ML high-confidence ROT (`prob_dark >= 0.70`), migrate uncertain ROT (`0.60 <= prob_dark < 0.70`) and aged non-ROT (`age > 3 yr`) to cold (`R_c = 1`). Loads `chosen_theta_high` / `chosen_theta_mid` from `models/artifact_meta.json`.
- **`P5_oracle`**: delete true ROT (`rot_duplicate`, `rot_superseded`, `rot_deleted`, `rot_obsolete`), migrate `cold_salvageable` to cold (`R_c = 1`), zero false deletions.

Six paired seeds (`[7, 19, 42, 73, 101, 137]`) draw identical stratified 80% slices (`99,456` files / `~8.0 GB`) across `P1`–`P5` within each seed so two-sided paired Wilcoxon signed-rank tests (`scipy.stats.wilcoxon`) can achieve $p < 0.05$ (minimum attainable two-sided $p = 2/2^6 = 0.03125$).

## 4. Key Limitations

1. **Testbed scale & duplicate share:** The materialized `CT211` held-out slice (`124,320` files, `10.0109 GB`, `4,878` real GCS PDFs) yields `47.46 MB` (`0.47%`) exact byte-for-byte duplicates because arXiv PDFs dominate byte volume while Enron emails supply most authentic cross-mailbox duplicates. Larger enterprise projections (`10 TB–1 PB`) are modeled via `multi_org_simulation.py`.
2. **Temporal distribution shift & fallback cold-FPR:** In Enron, `rot_deleted` occurs disproportionately after `T_split_enron`, lowering held-out `Dark Recall@0.70` (`12.84%` vs `35.92%` CV) while preserving `0.48%` White FDR (`0.44%` mean across RQ3 slices). `P4`'s `7.92%` White Cold-FPR combines `2.84%` from `θ_mid = 0.60` with `P4`'s `mtime < ttl_cold_cutoff` 3-year fallback; all cold-migrated bytes honestly pay `R_c = 1`.
3. **PDF 2 MB extraction cap:** `km_infer.py` reads at most `2 MB` per PDF (`max_pdf_bytes`); larger truncated PDFs safely produce empty text without crashing.
4. **Cooling approximated via PUE:** Facility cooling is approximated via scalar PUE multipliers (`1.15`, `1.35`, `1.58`), not chiller telemetry.
5. **Host-bracketed RAPL & consumer HDD:** Unprivileged `CT213` cannot read `0400 root:root` RAPL sysfs directly; host-side `package-0` RAPL brackets include ambient host activity alongside container-internal `cpu_tdp_fallback`, and `gtax` runs on a 5400 RPM HDD (`ST1000LM024`).
