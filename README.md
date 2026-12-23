# Dark Data Laboratory (CSE407) — Publication Refactor v2

A reproducible **Hybrid Cloud-Train / On-Prem-Infer** systems and green-computing research artifact quantifying the storage-related carbon impact of dark data and evaluating fair, data-loss-aware lifecycle policies (`P1`–`P5`).

## Key Findings (Verified Run — v2)

- **Physics calibration (fixing ~350–1,000× unit error):** At `PUE = 1.58`, `C = 0.596 kg CO₂/kWh` (SI decimal `1 TB = 1000 GB`), 1 TB of 2×-replicated enterprise HDD dark storage emits **30.73 kg CO₂/yr** (`26.33` operational incl. idle + 8% backup + `4.40` amortized embodied), while cold archive storage (`R_c = 1`) emits **6.11 kg CO₂/yr**.
- **Tree SHAP leak audit (Kaggle v3 → v4):** Auditing the initial Kaggle run caught two subtle text-serializer leaks (`X-Folder`/`X-Origin` headers in Enron `.eml` and `"version": "v1/v2"` tags in arXiv metadata). After stripping both (guarded by `tests/test_leakage.py`), `4 KB text alone` dropped to `0.525–0.533` Macro F1 and **`metadata_only / random_forest`** won cleanly (**Acc `0.7494 ± 0.0268`**, **Macro F1 `0.7478 ± 0.0327`**, **Dark PR-AUC `0.8869 ± 0.0391`**) with 5 features exported as pure **`model.onnx`** (`7.15e-7` parity, SHA-256 verified across Kaggle Python `3.13.18`/`sklearn 1.6.1` → `CT213` Python `3.11.2`/`sklearn 1.9.1`).
- **Carbon overhead & break-even:** Kaggle cloud training (**CodeCarbon**) emitted **`0.000614 kg CO₂`** (`0.004096 kWh`, `471.75 s`, `BEL`). On-prem `CT213` ONNX inference on `9,001` held-out files measured **`2.40 J`** (`cpu_tdp_fallback`, `6.28e-7 kg CO₂`, `0.0095 ms/file`) and **`43.58 J`** host Intel RAPL `package-0` bracket (`1.14e-5 kg CO₂`). Mean break-even corpus scale for `P4` is **`~61 MB` (`0.000061 TB`)**.
- **RQ3 fair policy benchmark (`6 paired seeds × 5 policies = 30` Proxmox LVM-thin snapshot-isolated runs on `CT211`–`CT214`, `0.6139 GB` / `9,001` held-out files):**

| Policy | Freed/Del (MB) | Cold (MB) | White FDR (%) | Salv. Del | Net CO₂ Saved (kg/yr) |
|---|---:|---:|---:|---:|---:|
| `P1: TTL-5yr` | 443.5 ± 24.1 | 0.0 ± 0.0 | 93.71 ± 0.35% | 131.2 | 0.00620 ± 0.00057 |
| `P2: TTL-5yr+Dedup` | 443.5 ± 24.1 | 0.0 ± 0.0 | 93.67 ± 0.33% | 131.2 | 0.00619 ± 0.00056 |
| `P3: TTL-3yr+Cold` | 443.5 ± 24.1 | 12.5 ± 1.4 | 93.67 ± 0.33% | 131.2 | 0.00619 ± 0.00057 |
| **`P4: ML-KM+Cold`** | **0.6 ± 0.0** | **456.1 ± 24.3** | **0.04 ± 0.02%** | **0.0** | **0.00434 ± 0.00045** |
| `P5: Oracle` | 201.5 ± 18.4 | 0.3 ± 0.0 | 0.00 ± 0.00% | 0.0 | 0.00620 ± 0.00056 |

Two-sided paired Wilcoxon (`n = 6`, min attainable `p = 0.03125`):
- **White FDR (`P4` vs `P3`/`P2`/`P1`):** `p = 0.03125`, cutting catastrophic live-data loss from **93.67% → 0.04%** (**~2,119× reduction**) with **0.0** salvageable files deleted.
- **Net CO₂ Saved (`P4` vs `P3`/`P2`/`P1`):** `p = 0.03125` (`-0.00186 kg/yr`) — TTL policies appear to save more raw CO₂ *only* by deleting 93.7% of live `white` files, whereas `P4` retains **70.0%** of Oracle savings while conservatively cold-tiering uncertain/aged files (`R_c = 1`) and paying $C_{\text{train}}$ + $C_{\text{infer}}$.

- **Enterprise scaling (`100 TB`, `PUE=1.58`, `C=0.596`, regulatory holds routed to `R_c=1`):** Net savings span **1,372 kg CO₂/yr** (Healthcare, 35% hold) to **2,060 kg CO₂/yr** (Telecommunications, 28% hold), across 4 grids (`Norway 0.02`, `EU 0.25`, `US 0.38`, `Bangladesh 0.596`) and 3 PUE values (`1.15`, `1.35`, `1.58`).

## Repository Structure

- `config/experiment.yaml` — single source of truth (CT211–CT214 IPs/ports, `forbidden_vmids: [201]`, 6 seeds, SI power params, 8 org profiles)
- `config/prometheus.yml` — Prometheus scrape target (`CT212` → `192.168.0.211:8000`)
- `kaggle/` — CLI-reproducible Kaggle kernel (`kernel-metadata.json`, `train_kaggle.py`)
- `models/artifact_meta.json` — committed provenance (SHA-256, library versions, `T_split`, CodeCarbon $C_{\text{train}}$; `model.onnx` is gitignored)
- `src/dark_data_lab/` — installable package (`config`, `power_model`, `energy_meter`, `features`, `dataset_split`, `ingest_corpus`, `km_train`, `km_infer`, `rq3_experiment`, `multi_org_simulation`, `metrics_exporter`, `results_analysis`)
- `scripts/` — `pull_kaggle_artifact.sh`, `download_test_sources.sh`, `provision_lxc.sh`, `run_pipeline.sh`
- `tests/` — `test_power_model.py`, `test_leakage.py`
- `results/tables/*.tex` & `results/figures/*.pdf` — automated publication tables and vector figures
- `docs/` — [architecture.md](docs/architecture.md), [methodology.md](docs/methodology.md)

## Reproduction

```bash
# 1. Install package & run unit tests
uv venv .venv && uv pip install --python .venv/bin/python -e ".[dev]"
.venv/bin/pytest -v

# 2. Cloud training on Kaggle (CLI-reproducible, zero MCP required)
kaggle kernels push -p kaggle/
bash scripts/pull_kaggle_artifact.sh --config config/experiment.yaml

# 3. Download raw sources & run snapshot-isolated Proxmox pipeline (CT211-CT214)
bash scripts/provision_lxc.sh --config config/experiment.yaml
bash scripts/download_test_sources.sh --config config/experiment.yaml
bash scripts/run_pipeline.sh --config config/experiment.yaml --mode quick
```

Full details on containers, equations, and temporal split contracts are documented in [docs/architecture.md](docs/architecture.md) and [docs/methodology.md](docs/methodology.md).

## Limitations

1. **Testbed scale:** The snapshot-isolated Proxmox evaluation uses a `0.6139 GB` / `9,001`-file held-out slice (`399` real GCS arXiv PDFs); `10 TB–1 PB` enterprise numbers are analytical projections in `multi_org_simulation.py`.
2. **Temporal shift:** Enron `rot_deleted` occurs disproportionately after `T_split_enron` (`3` train vs `1,129` test), driving conservative out-of-time ML recall (`1.92%` at `θ = 0.80`) with near-zero live-data loss (`0.04%` White FDR).
3. **Cooling approximated via PUE:** Facility cooling and power-delivery losses are approximated via scalar PUE multipliers (`1.15`, `1.35`, `1.58`) rather than direct chiller telemetry. Network transport outside the storage fabric is excluded.
4. **RAPL privilege boundary:** Unprivileged `CT213` cannot read `0400 root:root` Intel RAPL sysfs directly; host-side `package-0` RAPL brackets capture real hardware Joules (including ambient host noise) alongside container-internal `cpu_tdp_fallback`.
5. **Licensing:** Enron, Zanbil (`eliasdabbas/web-server-access-logs`), and arXiv metadata/PDFs remain subject to their upstream terms; raw datasets and binaries are never committed to Git.
