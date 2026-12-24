# Dark Data Laboratory (CSE407) — Publication Refactor v2.1

A reproducible **Hybrid Cloud-Train / On-Prem-Infer** systems and green-computing research artifact quantifying the storage-related carbon impact of dark data and evaluating five fair, data-loss-aware lifecycle policies (`P1`–`P5`) across three real production datasets (**Enron Email**, **Zanbil Nginx Access Logs**, and **arXiv multi-version papers**).

## Key Findings (Verified Run — v2.1)

- **Physics calibration (SI decimal `1 TB = 1000 GB`):** At `PUE = 1.58`, `C = 0.596 kg CO₂/kWh`, 1 TB of 2×-replicated enterprise HDD dark storage emits **30.73 kg CO₂/yr** (`26.33` operational incl. idle + 8% backup + `4.40` amortized embodied), while cold archive storage (`R_c = 1`) emits **6.11 kg CO₂/yr**.
- **Dense KM text + metadata pipeline (Kaggle v5, commit `312ffb6`):** Compressing 4 KB leak-stripped TF-IDF (`sublinear_tf=True`, `max_features=3000`) via `TruncatedSVD(32)` + L2 `Normalizer` and combining with 5 standardized metadata features (`37` dense features total) eliminates sparse-feature starvation and slashes chronological fold variance. **`km_plus_metadata / lightgbm (onnx)`** won cleanly across 5 expanding chronological folds (`n_train = 15,000`):
  - **`km_plus_metadata / lightgbm`:** Acc **`0.6737 ± 0.0106`**, Macro F1 **`0.6728 ± 0.0105`**, Dark PR-AUC **`0.8157 ± 0.0138`** (vs `metadata_only / lightgbm`: `0.6126 ± 0.0207` / `0.6102 ± 0.0217` / `0.7538 ± 0.0219`).
  - **`km_plus_metadata / random_forest`:** Acc **`0.6746 ± 0.0090`**, Macro F1 **`0.6741 ± 0.0101`**, Dark PR-AUC **`0.8058 ± 0.0107`** (up from `0.7301 ± 0.0318` metadata-only).
  - Pure ONNX export (`model.onnx`, `1.7 MB`) verified with `max |p_native - p_onnx| = 1.788e-07`, plus SHA-256-verified `vectorizer_vocab.json`, `svd_params.json`, `scaler_params.json`, and `calibration_params.json`.
- **Out-of-fold logit-Platt calibration & held-out `CT213` inference (`124,320` files / `10.0109 GB`, `4,878` real GCS PDFs):**
  - Validation Pareto selection (`oof_chronological_split`: `6,749` fit / `4,502` sweep, Brier `0.418284 → 0.416724`) chose **`θ_high = 0.70`** (val: `35.92%` dark recall, `0.61%` white FDR, `0.00%` salvageable FDR) and **`θ_mid = 0.60`** (val: `44.14%` dark recall, `3.19%` white cold-FPR).
  - Strictly future held-out test slice on `CT213` (`ts >= T_split`, zero retraining): Acc **`0.4766`**, Macro F1 **`0.4748`**, Dark PR-AUC **`0.5988`**, **`FDR@0.70 (white) = 0.48%`**, **`FDR@0.70 (salvageable) = 0.00%`**, **`Cold-FPR@0.60 (white) = 2.84%`**, **`Dark Recall@0.70 = 12.84%`** (6.7× higher than v2.0's `1.92%`).
- **Carbon overhead & break-even:**
  - Kaggle cloud training (**CodeCarbon**, `TWN / taipei city`): **`0.003972 kg CO₂`** (`0.006272 kWh`, `143.47 s`).
  - On-prem `CT213` inference (`124,320` files, `6.56 ms/file`, `peak_rss = 494.4 MB`): **`6,480.65 J`** real host Intel RAPL `package-0` (`52.13 J/1k files`, preferred in RQ3 accounting) and **`8,884.80 J`** container `cpu_tdp_fallback` (`71.47 J/1k files`, `0.002324 kg CO₂`).
  - Mean break-even corpus scale for `P4`: **`811.0 MB` (`0.000811 TB`)**.
- **RQ3 fair policy benchmark (`6 paired seeds × 5 policies = 30` Proxmox LVM-thin snapshot-isolated runs on `CT211`–`CT214`, `10.0109 GB` / `124,320` held-out files, `80%` paired slices per seed, per-source TTL clocks, observable-only dedup, full `R_c = 1` on ALL cold-migrated bytes):**

| Policy | Dedup (MB) | Deleted (MB) | Cold (MB) | White FDR (%) | White Cold-FPR (%) | Salv. Del | Net CO₂ Saved (kg/yr) | Violations |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `P1: TTL-5yr` | 0.0 ± 0.0 | 7,305.9 ± 78.9 | 0.0 ± 0.0 | 4.95 ± 0.05% | 0.00 ± 0.00% | 0.0 | 0.09785 ± 0.00221 | 6/6 |
| `P2: TTL-5yr+Dedup` | 34.1 ± 0.7 | 7,303.3 ± 78.8 | 0.0 ± 0.0 | 4.95 ± 0.05% | 0.00 ± 0.00% | 0.0 | 0.09835 ± 0.00222 | 6/6 |
| `P3: TTL-3yr+Cold` | 34.1 ± 0.7 | 7,303.3 ± 78.8 | 406.5 ± 23.6 | 4.95 ± 0.05% | 0.86 ± 0.01% | 0.0 | 0.09587 ± 0.00228 | 6/6 |
| **`P4: ML-KM+Cold`** | **34.1 ± 0.7** | **896.3 ± 14.6** | **6,817.6 ± 82.3** | **0.44 ± 0.02%** | **7.92 ± 0.05%** | **0.0** | **0.05108 ± 0.00191** | **0/6** |
| `P5: Oracle` | 0.0 ± 0.0 | 3,278.5 ± 72.5 | 0.5 ± 0.0 | 0.00 ± 0.00% | 0.00 ± 0.00% | 0.0 | 0.10075 ± 0.00223 | 0/6 |

Two-sided paired Wilcoxon (`n = 6`, min attainable `p = 0.03125`):
- **White FDR (`P4` vs `P3`/`P2`/`P1`):** **`p = 0.03125`**, cutting live-data loss from **`4.95% → 0.44%`** by count (**11.2× safer**, **`0/6` vs `6/6` safety violations**) and **`77.59% → 0.01%` by bytes** (because large multi-year arXiv PDFs expire under TTL-5yr!).
- **Net CO₂ Saved (`P4` vs `P3`/`P2`/`P1`):** `p = 0.03125` (`-0.04479` vs `P3`) — TTL policies appear higher *only* by committing `6/6` safety violations on live `white` data. `P4` retains **`50.7%`** of Oracle savings honestly after paying full `R_c = 1` residual on all **`6,817.6 MB`** cold-migrated (`1,772.8` white + `2,757.0` grey + `2,287.9` dark MB; `0.04166 kg CO₂/yr`), Kaggle `C_train`, and Proxmox Intel RAPL `C_infer` + migration energy.
- **White Cold-FPR (`P4` vs `P3`):** `p = 0.03125` (`7.92%` vs `0.86%` by count; `91.91%` vs `14.25%` by bytes because aged >3 yr arXiv PDFs hit `P4`'s conservative `mtime < ttl_cold_cutoff` fallback, while `2.84%` count comes from `θ_mid = 0.60`).
- **Exact on-disk corpus duplicates:** `15,829` files / `47.46 MB` (`0.47%` of the `10.0109 GB` corpus; `43.78 MB` / `0.44%` cross-class), producing a distinct **`34.1 ± 0.7 MB`** dedup yield in `P2`/`P3`/`P4` (zero oracle leakage).

- **Enterprise scaling (`100 TB`, `PUE=1.58`, `C=0.596`, regulatory holds routed to `R_c=1`):** Net savings span **`1,372.4 kg CO₂/yr`** (Healthcare, 35% hold) to **`2,060.4 kg CO₂/yr`** (Telecommunications, 28% hold), across 4 grids (`Norway 0.02`, `EU 0.25`, `US 0.38`, `Bangladesh 0.596`) and 3 PUE values (`1.15`, `1.35`, `1.58`).

## Repository Structure

- `config/experiment.yaml` — single source of truth (CT211–CT214 IPs/ports, `forbidden_vmids: [201]`, 6 seeds, SI power params, 8 org profiles)
- `config/prometheus.yml` — Prometheus scrape target (`CT212` → `192.168.0.211:8000`)
- `kaggle/` — CLI-reproducible Kaggle kernel (`kernel-metadata.json`, `train_kaggle.py`)
- `models/artifact_meta.json` — committed provenance (SHA-256 of `model.onnx` + 4 JSON companions, library versions, `T_split`, `ref_ts_per_source`, Pareto sweep, CodeCarbon $C_{\text{train}}$; model weights are gitignored)
- `src/dark_data_lab/` — installable package (`config`, `power_model`, `energy_meter`, `features`, `dataset_split`, `ingest_corpus`, `km_train`, `km_infer`, `rq3_experiment`, `multi_org_simulation`, `metrics_exporter`, `results_analysis`)
- `scripts/` — `pull_kaggle_artifact.sh`, `download_test_sources.sh`, `provision_lxc.sh`, `run_pipeline.sh`
- `tests/` — `test_power_model.py`, `test_leakage.py`, `test_rq3.py` (`23` unit & regression tests)
- `results/final_summary.json`, `results/tables/*.tex` & `results/figures/*.pdf` — automated publication outputs
- `docs/` — [architecture.md](docs/architecture.md), [methodology.md](docs/methodology.md)

## Reproduction

```bash
# 1. Install package & run unit/regression tests
uv venv .venv && uv pip install --python .venv/bin/python -e ".[dev]"
.venv/bin/pytest -v

# 2. Cloud training on Kaggle (CLI-reproducible, zero MCP required)
kaggle kernels push -p kaggle/
bash scripts/pull_kaggle_artifact.sh --config config/experiment.yaml

# 3. Download raw sources & run snapshot-isolated Proxmox pipeline (CT211-CT214)
bash scripts/provision_lxc.sh --config config/experiment.yaml
bash scripts/download_test_sources.sh --config config/experiment.yaml
bash scripts/run_pipeline.sh --config config/experiment.yaml --mode full --force-ingest
```

Use `--resume` alongside `--force-ingest` to reuse already-verified cached arXiv PDFs across interruptions. Full details on containers, equations, and temporal split contracts are in [docs/architecture.md](docs/architecture.md) and [docs/methodology.md](docs/methodology.md).

## Limitations

1. **Testbed scale & duplicate ratio:** The materialized `CT211` held-out slice is **`10.0109 GB`** (`124,320` files, `4,878` real GCS PDFs, `0` fallbacks). Authentic Enron cross-mailbox duplicates total **`47.46 MB`** (`0.47%` of the PDF-heavy 10 GB corpus, because arXiv `v1` vs `v_latest` recompiled PDFs are 0% byte-identical). `10 TB–1 PB` enterprise numbers are analytical projections in `multi_org_simulation.py`.
2. **Temporal distribution shift & conservative cold-tiering:** Enron `rot_deleted` occurs disproportionately after `T_split_enron`, lowering held-out `Dark Recall@0.70` (`12.84%`) relative to CV validation (`35.92%`) while preserving `0.48%` White FDR and `0.00%` salvageable FDR. In `P4`, the 3-year `mtime < ttl_cold_cutoff` fallback drives most of the `7.92%` White Cold-FPR (charging full `R_c = 1` residual carbon honestly).
3. **PDF 2 MB extraction cap:** `km_infer.py` caps `pypdf` reads at `2 MB` per PDF (`max_pdf_bytes`); larger/truncated PDFs safely yield empty text rather than crashing inference.
4. **Cooling approximated via PUE:** Facility cooling and power-delivery losses are approximated via scalar PUE multipliers (`1.15`, `1.35`, `1.58`) rather than direct chiller telemetry. Network transport outside the storage fabric is excluded.
5. **RAPL privilege boundary:** Unprivileged `CT213` cannot read `0400 root:root` Intel RAPL sysfs directly; host-side `package-0` RAPL brackets capture real hardware Joules (including ambient host noise) alongside container-internal `cpu_tdp_fallback`.
6. **Hardware I/O host:** Proxmox host `gtax` uses a 5400 RPM HDD (`ST1000LM024`), so wall-clock migration timings and `host_intel_rapl_joules` reflect consumer HDD seek latencies rather than enterprise NVMe arrays.
7. **Licensing:** Enron, Zanbil (`eliasdabbas/web-server-access-logs`), and arXiv metadata/PDFs remain subject to their upstream terms; raw datasets and binaries are never committed to Git.
