# PLAN.md — Dark Data Laboratory Publication Refactor (v2 — Hybrid Cloud-Train / On-Prem-Infer)

## Objective
Upgrade `CSE407` (Dark Data Laboratory) from a synthetic course project to a reproducible, peer-reviewable systems and green-computing research artifact by:
1. Restructuring the repository into an installable Python package with centralized YAML configuration.
2. Fixing the ~1,000× storage-power unit error and ensuring all non-linear power terms enter reported carbon figures.
3. Replacing the `Faker` / legacy corpus with real production datasets (Enron, Zanbil Web Logs, arXiv) split strictly across time (`ts < T_split` for Kaggle training; `ts >= T_split` held-out slice materialized on Proxmox `/mnt/datastore` inside `CT211`).
4. Training and ablating models on Kaggle with **CodeCarbon** ($C_{\text{train}}$), exporting a frozen, version-pinned pipeline artifact, and running lightweight inference + **Intel RAPL** profiling ($C_{\text{infer}}$) on Proxmox `CT213`.
5. Refactoring RQ3 into five fair, Proxmox-snapshot-isolated lifecycle policies (`P1`–`P5`) with statistical significance testing (`n = 6` paired seeds so two-sided Wilcoxon can reach $p < 0.05$) and automated LaTeX/PDF publication outputs.

---

## Agent Execution Protocol & Non-Negotiable Rules

1. **Phase-Gated Execution:** Execute **only one Phase per turn**. Do not start Phase $N+1$ until all Phase $N$ checkboxes and its **Verification Gate** pass cleanly.
2. **Track Progress:** Mark completed items `[x]` in this file as you finish them.
3. **Zero Hardcoding:** No hardcoded IPs, filesystem paths, random seeds, ML thresholds, or carbon constants in Python or Bash scripts. Every script must accept `--config config/experiment.yaml`.
4. **No Committed Blobs:** Never commit raw Kaggle downloads, `/mnt/datastore` files, `.parquet`/`.pkl`/`.onnx` binaries, or large outputs to Git. Commit only lightweight metadata schemas (e.g., `models/artifact_meta.json`).
5. **Reproducibility Without MCP:** Kaggle MCP may be used during development orchestration, but **every Kaggle run must remain 100% reproducible via standard CLI** (`kaggle kernels push` / `kaggle kernels output`) using committed scripts under `kaggle/`.
6. **Zero Train/Test Skew & Zero Leakage:** Kaggle training and `CT213` on-disk inference MUST call the exact same `src/dark_data_lab/features.py` extractor, and every file materialized on Proxmox `/mnt/datastore` must belong strictly to the held-out temporal test slice (`ts >= T_split`).
7. **Reproducibility Metadata:** Every output JSON must record `git_commit`, `timestamp_utc`, `config_hash`, `model_artifact_sha256`, and `seeds`.
8. **Test-First Math & Leakage Guards:** Every formula change in `power_model.py` and every split/feature change in `features.py` / `km_train.py` / `km_infer.py` must pass `pytest`.
9. **Host Safety (Non-Negotiable):** On Proxmox host `gtax`, **CT201 is `banfn-web` (running production container)**. All lab containers use **new unused VMIDs `CT211`–`CT214`** on `local-lvm` (`768 GiB` free, thin-provisioned snapshots). **Never** run `pct snapshot`, `pct rollback`, `pct stop`, or modify `CT201`.

---

## Target Proxmox Topology (`local-lvm`, `vmbr0`, `debian-12` template)

| VMID | Hostname | Proposed IP | RAM Cap | Disk (`local-lvm`) | Role |
|---|---|---|---|---|---|
| `211` | `ddl-storage` | `192.168.0.211/24` | 1536 MB | 60 GB (thin) | `/mnt/datastore` (`ts >= T_split`), `ingest_corpus.py`, `rq3_experiment.py`, `metrics_exporter.py` |
| `212` | `ddl-monitor` | `192.168.0.212/24` | 1024 MB | 16 GB (thin) | Prometheus scraping `CT211` exporter |
| `213` | `ddl-infer` | `192.168.0.213/24` | 3072 MB | 20 GB (thin) | Frozen-artifact `km_infer.py` + `EnergyMeter` (reads `/mnt/datastore` RO) |
| `214` | `ddl-cold` | `192.168.0.214/24` | 512 MB | 40 GB (thin) | `/mnt/cold-archive` (`R_c = 1` cold migration target) |

*(Verify `192.168.0.211`–`214` have no LAN collisions in Phase 0 before provisioning; adjust only in `config/experiment.yaml`.)*

---

## Target Repository Structure

```text
dark-data-lab/
├── PLAN.md                         # This execution plan
├── README.md                       # Updated publication-grade documentation
├── pyproject.toml                  # Installable package (installed identically in Kaggle & CT211/CT213)
├── .gitignore                      # Ignores raw datasets, datastore files, model binaries, caches
├── config/
│   ├── experiment.yaml             # Single source of truth (CT211–CT214 IPs, paths, thresholds, power params)
│   └── prometheus.yml              # Scrape config (CT211 exporter -> CT212 Prometheus)
├── kaggle/
│   ├── kernel-metadata.json        # Standard Kaggle CLI kernel config (no MCP required to reproduce)
│   └── train_kaggle.py             # Standalone Kaggle entrypoint: build split, train, ablate, CodeCarbon, export
├── models/
│   └── artifact_meta.json          # Committed provenance (SHA-256, sklearn/lgbm versions, CodeCarbon CO2, T_split)
├── src/dark_data_lab/
│   ├── __init__.py
│   ├── config.py                   # Typed YAML config loader, schema validator, SHA-256 hash & repro metadata
│   ├── power_model.py              # Datasheet-calibrated W/TB operational + embodied + cloud-train + net carbon
│   ├── energy_meter.py             # Intel RAPL energy reader + LXC CPU-time fallback
│   ├── features.py                 # Shared 4 KB text & metadata feature extractor (Kaggle + CT213 parity)
│   ├── dataset_split.py            # Deterministic temporal split (T_split) & ground-truth labeling rules
│   ├── ingest_corpus.py            # Materializes ONLY held-out test slice (ts >= T_split) onto CT211 /mnt/datastore
│   ├── km_train.py                 # Chronological CV, ablations, threshold Pareto, SHAP, frozen artifact export
│   ├── km_infer.py                 # Lightweight CT213 inference engine loading frozen artifact + RAPL EnergyMeter
│   ├── rq3_experiment.py           # Fair P1–P5 policies + cross-dir dedup + net carbon
│   ├── multi_org_simulation.py     # 10 TB–1 PB scaling, cold-tier holds, 4-grid × 3-PUE sensitivity
│   ├── metrics_exporter.py         # Prometheus exporter (storage tiers + RAPL/I/O telemetry)
│   └── results_analysis.py         # 6-seed aggregation, Wilcoxon tests, LaTeX tables & PDF plots
├── scripts/
│   ├── pull_kaggle_artifact.sh     # Pulls frozen model, benchmark JSON & test_manifest via Kaggle CLI
│   ├── download_test_sources.sh    # Downloads only raw sources needed to materialize held-out test slice on CT211
│   ├── provision_lxc.sh            # Optional idempotent provisioning script for CT211–CT214 on local-lvm
│   └── run_pipeline.sh             # Full Proxmox snapshot-isolated orchestrator (CT211–CT214)
├── tests/
│   ├── test_power_model.py         # Dimensional consistency & physical sanity assertions
│   └── test_leakage.py             # Chronological split, train/test ID disjointness & feature parity assertions
└── results/
    ├── tables/                     # Generated .tex publication tables
    └── figures/                    # Generated .pdf vector publication figures
```

---

## Phase 0: Pre-Flight Setup

- [x] Stash existing uncommitted Kaggle-migration working-tree edits safely: `git stash push -u -m "wip: kaggle migration before publication-v2"`.
- [x] Create and switch to feature branch from `HEAD` (`5d01fa4`): `git checkout -b refactor/publication-v2`.
- [x] Confirm Kaggle CLI credentials (`~/.kaggle/kaggle.json`) are available locally and ignored by `.gitignore`.
- [x] Verify Kaggle MCP server read access (`get_user_profile` / `get_accelerator_quota`), while keeping `kaggle/kernel-metadata.json` as the reproducible CLI path.
- [x] Verify `192.168.0.211`–`214` are unused on `vmbr0`, check `pvesm status` (`local-lvm` free space), and document how host Intel RAPL (`/sys/class/powercap/intel-rapl/intel-rapl:0/energy_uj`, `0400 root:root`) will be exposed safely to `CT213` (privileged/uid-mapped read-only bind or read-only host RAPL helper; fallback `cpu_tdp_fallback` if unavailable).
- [x] Provision new lab containers **`CT211`–`CT214`** on `local-lvm` using `debian-12-standard_12.12-1_amd64.tar.zst` (confirming `CT201` `banfn-web` is untouched), and verify `pct snapshot` / `pct rollback` on `CT211`.
- [x] Create project-local `.venv` on the host (leaving Debian/Proxmox system Python `3.13.5` untouched).

### Phase 0 Verification Gate
```bash
git branch --show-current && git stash list | head -n 3
pct list | grep -E "201|211|212|213|214"
kaggle --version
```
**Pass criteria:** On branch `refactor/publication-v2`; WIP safely stashed; `CT211`–`CT214` running with verified snapshot support; `CT201` (`banfn-web`) untouched; Kaggle CLI + MCP verified.

---

## Phase 1: Package Restructuring, Config Centralization & Power Model Calibration

### 1.1 Repository Layout & Configuration
- [x] Convert repository to `src/dark_data_lab/` layout with `pyproject.toml`:
  - Core runtime deps (`CT211`/`CT213`/host): `numpy`, `pandas`, `pyarrow`, `pyyaml`, `scikit-learn`, `lightgbm`, `pypdf`, `scipy`, `matplotlib`, `prometheus-client`, `psutil`, `onnxruntime`, `pytest`.
  - Optional `[train]` extras (Kaggle): `codecarbon`, `shap`, `skl2onnx`, `onnxmltools`, `kaggle`.
- [x] Note: `scripts/generate_data.py` is already absent at `HEAD` (`5d01fa4`, last present in `9e3b021`); do not resurrect synthetic Faker code. Remove empty `screenshots/`. Keep `docs/` to update in Phase 4.
- [x] Create `config/experiment.yaml` centralizing:
  - Container VMIDs (`211`–`214`), IPs (`192.168.0.211`–`214`), and exporter/Prometheus ports (fixing the legacy `.202` vs `.201` scrape mismatch).
  - Datastore and cold-archive paths (`/mnt/datastore`, `/mnt/cold-archive`, overridable via `DARK_DATA_*` env vars).
  - Temporal split cutoff `T_split` policy and corpus targets (`target_corpus_gb: 25.0`, `quick_corpus_gb: 1.0`).
  - Paired random seeds **`[7, 19, 42, 73, 101, 137]`** (`n = 6`, enabling two-sided Wilcoxon $p < 0.05$; min $p = 0.03125$).
  - ML thresholds (`[0.50, 0.60, 0.70, 0.80, 0.90, 0.95]`, `chosen_theta_high: 0.80`, `chosen_theta_mid: 0.60`) and policy cutoffs (`ttl_delete_years: 5`, `ttl_cold_years: 3`).
  - Calibrated hardware power parameters (see Section 1.2) and Kaggle kernel slug/artifact metadata path.
- [x] Create `config/prometheus.yml` pointing `CT212` Prometheus at `CT211`'s exporter IP/port (`192.168.0.211:<port>`).
- [x] Create `src/dark_data_lab/config.py` to load, type-check, validate, SHA-256 hash `config/experiment.yaml`, and generate `repro_metadata` (`git_commit`, `timestamp_utc`, `config_hash`, `model_artifact_sha256`, `seeds`).
- [x] Update `.gitignore` to exclude raw downloads, `/mnt/datastore`, `data/`, `*.parquet`, `*.pkl`, `*.joblib`, `*.onnx`, `.kaggle/`, `kaggle.json`, `access_token`, and remove the accidental bare `.pdf` line while keeping `models/artifact_meta.json`, `results/tables/*.tex`, and `results/figures/*.pdf` trackable.

### 1.2 Fix `power_model.py` (~1,000× Unit Bug & Non-Linear Terms)
- [x] Replace erroneous constants (`EPSILON = 0.00065 kWh/GB/hr` [650 W/TB] and `P_IDLE_KW = 0.003 kW per 10 GB` [300 W/TB]) with datasheet-calibrated SI decimal values (`1 TB = 1000 GB`, `W/TB * 1e-6 = kWh/GB/hr`):
  - Hot tier (NVMe/SSD array + controller): `2.5 W/TB`, idle `0.5 W/TB`, replication `R_w = 3`
  - Warm/Grey & Dark tier (Enterprise 16 TB HDD array + enclosure): `1.2 W/TB`, idle `0.3 W/TB`, replication `R_g = 2`, `R_d = 2`
  - Cold archive tier (Spun-down archive HDD / cold object tier): `0.3 W/TB`, idle `0.15 W/TB`, replication `R_c = 1`
  - Backup overhead: `8%` of active replicated storage power
  - Amortized embodied hardware carbon: `2.2 kg CO₂e/TB/yr` (5-year drive lifecycle, scaled by replication factor)
  - Deprovisioning lag: `tau = 7.0` days (`1 - exp(-t / tau)`)
- [x] Implement `NetCarbonResult` dataclass computing:
  - `operational_co2_kg_yr` (`PUE × [active + idle + 8% backup] × 8760 × C_carbon`)
  - `embodied_co2_kg_yr` (amortized manufacturing emissions)
  - `cold_residual_co2_kg_yr` (non-zero residual carbon for bytes migrated to `CT214` at `R_c = 1`)
  - `cloud_train_co2_kg` ($C_{\text{train}}$ from Kaggle CodeCarbon recorded in `models/artifact_meta.json`)
  - `infer_and_migration_co2_kg` ($C_{\text{infer}}$ + dedup/migration from measured Joules: `J / 3.6e6 × PUE × C_carbon`)
  - `gross_co2_saved_kg_yr` and `net_co2_saved_kg_yr` (`gross - cold_residual - cloud_train - infer_and_migration`)
  - `lagged_saved_day7_kg_yr` and `lagged_saved_day30_kg_yr`
  - `breakeven_corpus_tb` (storage scale at which annual steady-state net savings exceed one-time `C_train + C_infer/migration` overhead; `None` if saving `<= 0`)
- [x] Ensure `idle`, `backup`, `embodied`, `cold_residual`, `cloud_train`, and `infer_and_migration` terms all enter calculations (no silent collapse).

### 1.3 Upgrade `multi_org_simulation.py` & Fix README Contradiction
- [x] Refactor `src/dark_data_lab/multi_org_simulation.py` to:
  - Evaluate enterprise scales (`10 TB`, `100 TB`, `1 PB`) alongside the `0.025 TB` (25 GB) testbed baseline.
  - Route mandatory-hold regulatory data (HIPAA, SOX, FERPA, NARA, FDA, CALEA, PCI-DSS) to the `R_c = 1` cold archive tier instead of leaving it on dark/warm storage.
  - Run a sensitivity matrix across 4 grid intensities: Norway (`0.02`), EU avg (`0.25`), US avg (`0.38`), Bangladesh (`0.596` kg CO₂/kWh) and 3 PUE values (`1.15`, `1.35`, `1.58`).
  - Write `results/multi_org_simulation.json` with full `repro_metadata`.
- [x] Fix README Limitation #8 so it accurately states facility cooling is approximated via PUE (rather than claiming cooling is excluded).

### 1.4 Unit Tests (`tests/test_power_model.py`)
- [x] Assert 1 TB of 2×-replicated HDD dark storage at `PUE=1.58`, `C=0.596` yields operational + embodied CO₂ strictly within `[10, 45]` kg CO₂/yr (~`30.73 kg CO₂/yr`).
- [x] Assert cold-migrated bytes (`R_c = 1`) produce strictly positive residual CO₂ strictly lower than `R_d = 2` dark storage (~`6.11 kg CO₂/yr` per TB).
- [x] Assert deprovisioning lag factor equals `~0.6321` at `t = tau` and `~0.9502` at `t = 3 * tau`.
- [x] Assert non-zero $C_{\text{train}}$ and non-zero `infer_and_migration` Joules strictly reduce `net_co2_saved_kg_yr`.
- [x] Assert non-zero `idle_w_per_tb`, `backup_overhead_fraction`, and `embodied_co2_kg_per_tb_yr` each strictly increase total CO₂.

### Phase 1 Verification Gate
```bash
source .venv/bin/activate
pip install -e ".[dev]"
pytest -v tests/test_power_model.py
python -m dark_data_lab.multi_org_simulation --config config/experiment.yaml
```
**Pass criteria:** All unit tests pass; 1 TB dark annual CO₂ is ~30.7 kg/yr (in `[10, 45]`); `results/multi_org_simulation.json` contains `10/100/1000 TB` projections, `R_c = 1` holds, 4×3 grid/PUE sensitivity outputs, and `repro_metadata`.

---

## Phase 2: Shared Feature Contract, Temporal Split & Kaggle Cloud Training

### 2.1 Shared Feature Extractor & Temporal Split Contract
- [x] Create `src/dark_data_lab/features.py` (single extractor imported identically by Kaggle training and `CT213` inference):
  - Safe 4 KB text extraction (`.pdf` via `pypdf` with corrupt-PDF/timeout guard; `.eml`, `.log`, `.txt`, `.csv`, `.tex`, `.json` via UTF-8 `errors="ignore"`).
  - Deterministic metadata vector: `log_age_days`, `log_size_kb`, `extension_code`, `history_access_count`, `days_since_last_access`.
- [x] Create `src/dark_data_lab/dataset_split.py`:
  - Deterministic temporal cutoff `T_split` (`ts < T_split` training/CV pool; `ts >= T_split` held-out test slice).
  - Leakage-free labeling rules for:
    1. `wcukierski/enron-email-dataset` (`inbox`/`sent` recent → `white`, historical `all_documents` → `grey`, `deleted_items`/duplicates/broadcast → `dark`).
    2. `eliasdabbas/web-server-access-logs` (Zanbil Nginx logs: `history_access_count` strictly from `< T_hist`, ground truth from future access window).
    3. `Cornell-University/arxiv` (verify public PDF/source mirror availability first, since Kaggle dataset is metadata-only; recent `v_latest` → `white`, older `v_latest` → `grey`, superseded `v1`/`v2` → `dark`).
  - Unified `manifest.parquet` schema: `file_id, rel_path, source_dataset, extension, size_bytes, created_ts, last_access_ts, history_access_count, future_access_count, sha256, is_duplicate, is_superseded, ground_truth_label, dark_subtype`.
- [x] Remove legacy Common Crawl + LogHub scripts (`scripts/build_corpus.py`, `scripts/crawl_index.py`, `scripts/fetch_datasets.py`, `config/corpus_manifest.json` — preserved in git history at `5d01fa4`).

### 2.2 Kaggle Training, CodeCarbon Profiling & Frozen Artifact Export
- [x] Create `src/dark_data_lab/km_train.py`:
  - Expanding-window chronological CV (5 folds strictly inside `ts < T_split`), fitting TF-IDF vectorizers and scalers strictly inside each training fold.
  - 3 feature ablations (`metadata_only`, `km_text_only`, `km_plus_metadata`) × 3 models (`LogisticRegression`, `RandomForestClassifier`, `LGBMClassifier`).
  - Threshold Pareto sweep (`0.50`–`0.95`): Dark Recall vs False Deletion Rate (FDR) on true `white` and `cold_salvageable`.
  - Top-20 Tree SHAP importances for the best tree model.
  - Wrap full training run with **CodeCarbon** (`EmissionsTracker`) to measure $C_{\text{train}}$ (`cloud_train_co2_kg`, energy kWh, region/grid metadata).
  - Export frozen version-pinned artifact (`.onnx` via `skl2onnx`/`onnxmltools` + vectorized pipeline, verifying numerical parity `max|p_native - p_onnx| < 1e-5`; document pinned `joblib` fallback only if an op is unsupported).
  - Write `models/artifact_meta.json` (artifact SHA-256, `sklearn`/`lightgbm`/`onnxruntime` versions, `T_split`, `codecarbon_co2_kg`, `codecarbon_kwh`, `config_hash`, `git_commit`, `seeds`).
- [x] Create `kaggle/kernel-metadata.json` and `kaggle/train_kaggle.py` (100% CLI-reproducible via `kaggle kernels push`, no MCP required).
- [x] Create `scripts/pull_kaggle_artifact.sh` using `kaggle kernels output` to fetch frozen artifact, `classification_benchmark.json`, and `test_manifest.parquet`, verifying SHA-256 against `models/artifact_meta.json`.

### 2.3 Leakage & Parity Unit Tests (`tests/test_leakage.py`)
- [x] Assert forbidden columns (`future_access_count`, `ground_truth_label`, `dark_subtype`, `rel_path` label substrings) are absent from feature matrices.
- [x] Assert `max(train_ts) <= min(test_ts)` on every chronological fold and globally across `T_split`.
- [x] Assert train/test `file_id` and `sha256` (where non-duplicate-eval) sets satisfy strict temporal disjointness.
- [x] Assert TF-IDF vocabulary is fitted strictly on training folds (zero test-exclusive tokens).
- [x] Assert `features.py` outputs identical feature tensors on Kaggle-style in-memory records and `CT213` on-disk file reads (plus ONNX vs native probability parity `< 1e-5`).

### Phase 2 Verification Gate
```bash
pytest -v tests/test_leakage.py
kaggle kernels push -p kaggle/
bash scripts/pull_kaggle_artifact.sh --config config/experiment.yaml
```
**Pass criteria:** All leakage/parity tests pass; Kaggle kernel completes cleanly and `pull_kaggle_artifact.sh` verifies SHA-256 against `models/artifact_meta.json`; `classification_benchmark.json` reports 3×3 Mean ± SD metrics, FDR curve, SHAP top features, and CodeCarbon $C_{\text{train}}$.

---

## Phase 3: Held-Out Test Materialization & On-Prem Frozen-Artifact Inference

### 3.1 Held-Out Corpus Materialization (`CT211`)
- [x] Create `scripts/download_test_sources.sh` reading `config/experiment.yaml` to fetch only raw sources required for the held-out slice (`ts >= T_split`).
- [x] Create `src/dark_data_lab/ingest_corpus.py`:
  - Materializes **strictly** held-out `ts >= T_split` records onto `CT211` `/mnt/datastore` matching `test_manifest.parquet` (refuses to write any `file_id` from the training slice).
  - Preserves authentic timestamps via `os.utime()` so TTL policies act natively.
  - Supports `--dry-run-small 1` (1 GB stratified held-out slice) for quick smoke tests.
  - Verifies overlapping extensions, overlapping timestamps, and organic duplicates across `white`/`grey`/`dark`.

### 3.2 Hardware Energy Instrumentation & `CT213` Inference
- [x] Create `src/dark_data_lab/energy_meter.py`:
  - Primary mode: Intel RAPL microjoules from `/sys/class/powercap/intel-rapl/intel-rapl:0/energy_uj` (handling `max_energy_range_uj` wrap-around).
  - Fallback mode: `measurement_mode: "cpu_tdp_fallback"` via `psutil` process CPU time × configured `cpu_tdp_watts_per_core`.
  - Records `wall_time_s`, `cpu_time_s`, `energy_joules`, `peak_rss_mb`, `measurement_mode`.
- [x] Create `src/dark_data_lab/km_infer.py`:
  - Verifies frozen artifact SHA-256 and runtime package versions against `models/artifact_meta.json`.
  - Loads frozen artifact (zero retraining), extracts features via shared `features.py`, runs batched inference over `/mnt/datastore` (read-only mount on `CT213`) wrapped in `EnergyMeter` ($C_{\text{infer}}$).
  - Writes `results/classification_results.parquet` and `results/inference_metrics.json` (`energy_joules_per_1k_files`, latency ms/file, peak RSS MB, `measurement_mode`, `repro_metadata`).

### Phase 3 Verification Gate
```bash
bash scripts/download_test_sources.sh --config config/experiment.yaml
python -m dark_data_lab.ingest_corpus --config config/experiment.yaml --dry-run-small 1
python -m dark_data_lab.km_infer --config config/experiment.yaml
```
**Pass criteria:** Only `ts >= T_split` files exist on `/mnt/datastore`; overlapping extensions/timestamps verified; `km_infer.py` validates SHA-256, runs with zero retraining, and writes `classification_results.parquet` + `inference_metrics.json` with measured $C_{\text{infer}}$.

---

## Phase 4: Fair RQ3 Benchmarks, Snapshot Isolation, Telemetry & Publication Outputs

### 4.1 Fair Five-Policy RQ3 Engine (`src/dark_data_lab/rq3_experiment.py`)
- [x] Implement five independent policies selectable via `--policy <id> --seed <int>`:
  - `P1_ttl5`: delete `age > 5 yr`.
  - `P2_ttl5_dedup`: cross-directory SHA-256 + byte-verified dedup across all of `/mnt/datastore` (retaining `white`/newest copy), then delete survivors `age > 5 yr`.
  - `P3_ttl3_cold_noml`: cross-directory dedup, delete `age > 5 yr`, migrate `3 yr < age <= 5 yr` to `CT214` `/mnt/cold-archive` (`R_c = 1`).
  - `P4_ml_dedup_cold`: cross-directory dedup, delete ML High-Confidence ROT (`prob_dark >= theta_high`), migrate Uncertain ROT (`theta_mid <= prob_dark < theta_high`) and aged non-ROT (`age > 3 yr`) to `/mnt/cold-archive`.
  - `P5_oracle`: delete true ROT (`rot_duplicate`, `rot_superseded`, `rot_deleted`, `rot_obsolete`), migrate true `cold_salvageable` to `/mnt/cold-archive`, zero false deletions.
- [x] Log per policy & seed: `bytes_deduplicated`, `bytes_deleted`, `bytes_cold_migrated`, `bytes_remaining_hot`, `false_deletions_white_count`, `false_deletions_white_bytes`, `false_deletions_salvageable_count`, `migration_wall_time_s`, `migration_throughput_mb_s`, `dedup_and_migration_joules`, `ml_inference_joules` (for `P4`), `cloud_train_co2_kg` (amortized / attributed from `models/artifact_meta.json`), and complete `NetCarbonResult`.

### 4.2 Proxmox Snapshot Isolation (`CT211`–`CT214`) & Telemetry
- [x] Create `scripts/run_pipeline.sh` supporting `--config config/experiment.yaml --mode quick|full`:
  1. Verify `CT211`–`CT214` health (asserting `CT201` is never referenced or touched).
  2. Materialize held-out slice (`1 GB` quick / `25 GB` full) on `CT211` and snapshot: `pct snapshot 211 pre_rq3_clean`.
  3. Run `km_infer.py` on `CT213` (RO mount of `/mnt/datastore`).
  4. Loop through 6 seeds × policies `P1` → `P5`: `pct rollback 211 pre_rq3_clean`, clear `CT214` `/mnt/cold-archive/*`, flush OS page caches (`sync && echo 3 > /proc/sys/vm/drop_caches` on host), execute `rq3_experiment.py`.
  5. Run `multi_org_simulation.py` and `results_analysis.py`.
- [x] Create `src/dark_data_lab/metrics_exporter.py` exposing tier volumes, active policy phase, migration I/O throughput, and `EnergyMeter` Joules for `CT212` Prometheus scraping.

### 4.3 Statistical Rigor & Automated Paper Artifacts (`src/dark_data_lab/results_analysis.py`)
- [x] Aggregate across all **6 paired seeds** (`[7, 19, 42, 73, 101, 137]`) into Mean ± SD summaries.
- [x] Run two-sided paired Wilcoxon signed-rank tests (`scipy.stats.wilcoxon`) for `P4` vs `P3`, `P4` vs `P2`, and `P4` vs `P1` (handling zero-difference cases cleanly).
- [x] Export LaTeX tables (`results/tables/*.tex`): `table_rq2_ablations.tex`, `table_rq3_policies.tex`, `table_multiorg_scaling.tex`.
- [x] Export vector PDF figures (`results/figures/*.pdf`): `fig_ablation_models.pdf`, `fig_pareto_fdr_carbon.pdf`, `fig_policy_comparison.pdf`, `fig_multiorg_sensitivity.pdf`.
- [x] Rewrite `README.md` and update `docs/architecture.md` and `docs/methodology.md` for Hybrid v2 (equations, Kaggle CLI + Proxmox `CT211`–`CT214` reproduction, limitations, cooling via PUE, arXiv mirror provenance).

### Phase 4 Verification Gate (Final Sign-Off)
```bash
bash scripts/run_pipeline.sh --config config/experiment.yaml --mode quick
bash scripts/run_pipeline.sh --config config/experiment.yaml --mode full
pytest -v
ls -lh results/tables/*.tex results/figures/*.pdf
```

---

## Final Publication Readiness Checklist
- [x] All unit tests (`test_power_model.py`, `test_leakage.py`) pass (1 expected local `skl2onnx` warning when `[train]` extras are not installed locally; ONNX verified on Kaggle).
- [x] Operational + embodied CO₂ values match enterprise HDD/SSD datasheet physics (~30.73 kg CO₂/TB/yr dark, ~6.11 kg CO₂/TB/yr cold at PUE 1.58, C=0.596).
- [x] `P4` (`ML-KM + Dedup + Cold`) demonstrates statistically significant **safety** superiority over fair non-ML control `P3` (`TTL-3yr + Cold`) with two-sided Wilcoxon `p = 0.03125` (`n = 6` seeds; White FDR `93.67% → 0.04%`, `0.0` salvageable deleted). On raw CO₂ (`p = 0.03125`), `P3` is higher *only* by deleting `93.67%` of live `white` data; `P4` retains `70.0%` of Oracle savings honestly after `R_c=1`, `C_train`, and `C_infer`.
- [x] White-file False Deletion Rate (FDR) is explicitly reported and bounded (`0.04% ± 0.02%` << `1%` at `θ = 0.80`).
- [x] Cold-migrated files incur `R_c = 1` residual carbon, and **both** Kaggle CodeCarbon $C_{\text{train}}$ and measured on-prem $C_{\text{infer}}$ + migration energy overhead are subtracted to report true **Net Carbon Saved** and **break-even TB scale** (`~0.000061 TB` / `61 MB`).
- [x] Every table and figure is reproducibly generated from `results_analysis.py` with zero manual copy-paste edits, and `CT201` (`banfn-web`) remains completely untouched.

---

# v2.1 Clean-State Purge & Scientific Bug-Fix Plan (Phases A–E)

> **Execution Host Confirmation:** Verified running directly on Proxmox host **`gtax`** (`Linux gtax 7.0.14-6-pve`, `vmbr0: 192.168.0.136/24`, `wlp3s0: 192.168.0.133/24`) — **NOT** the CachyOS client (`192.168.0.160`). Shutting down `192.168.0.160` will not interrupt `gtax` or `CT211`–`CT214`. Long-running Phase B/C/E jobs execute detached on `gtax` / Kaggle cloud (`setsid`/`nohup` logs persisted on `gtax`).

## Objective (v2.1)
Bring `refactor/publication-v2` to a completely clean, peer-reviewable state by:
1. Purging leftover legacy files (`results/corpus_actual.json`, `results/fetch_manifest.json`, obsolete `requirements.txt`, stale `AGENTS.md`, stale v2.0 outputs, and reviewing `stash@{0}`).
2. Fixing the corpus scale discrepancy (`0.6139 GB` / `9,001` held-out files vs target multi-GB scale) and separating/fixing cross-directory deduplication (`P1 == P2 == 443.5111 MB` total freed).
3. Fixing sparse TF-IDF feature starvation in `km_train.py` (`3,000` sparse TF-IDF + `5` meta → `32` TruncatedSVD + `5` standardized meta), regularizing LightGBM, adding probability calibration (`CalibratedClassifierCV`), and selecting `theta_high` / `theta_mid` dynamically on the validation Pareto curve (`White FDR <= 1.0%`, `Salvageable FDR <= 1.0%`, `White Cold-FPR <= 5.0%`).
4. Fixing three critical bugs in `rq3_experiment.py` (and matching `power_model.py` / `km_infer.py` updates):
   - Per-source TTL reference clocks (`ref_ts_per_source`, removing global `full_df["created_ts"].max()`).
   - Removing oracle `ground_truth_label` leakage from `_keeper_priority()` for non-oracle policies (`P2`, `P3`, `P4`).
   - Full 4-tier (`white`, `grey`, `dark`, `cold`) carbon & false-cold-migration accounting (passing **all** `bytes_cold_migrated`, not just `dark_bytes_cold`, to `compute_net_carbon()`).
5. Re-running the full `CT211`–`CT214` Proxmox pipeline (6 paired seeds × 5 policies), regenerating all LaTeX tables and PDF figures, syncing docs, and committing a clean branch.

## Non-Negotiable Rules (v2.1)
1. **One Phase Per Turn:** Execute only one Phase (`A` → `E`) per turn; stop at each Verification Gate.
2. **Host Safety:** **Never** touch, snapshot, rollback, start, stop, or modify `CT201` (`banfn-web`). Lab work uses `CT211`–`CT214` exclusively.
3. **Zero Hardcoding & Zero Blobs:** All parameters live in `config/experiment.yaml`. Never commit raw datasets, `/mnt/datastore`, `*.parquet`, `*.onnx`, `*.joblib`, `*.pkl`, or `.kaggle/`.
4. **Honest Documentation:** Report the exact materialized `/mnt/datastore` size and metrics in `config/experiment.yaml`, `README.md`, and `docs/`.

---

## Phase A: Repository Audit & Clean-State Purge

### A.1 Inventory & Remove Legacy / Unnecessary Artifacts
- [x] Inspect `git status`, `git stash list` (contents of `stash@{0}`), and full file tree.
- [x] Remove legacy files still verified present in the repo:
  - Legacy Common Crawl / LogHub results: `results/corpus_actual.json`, `results/fetch_manifest.json`.
  - Obsolete flat dependency file: `requirements.txt` (superseded by `pyproject.toml`).
  - Update stale `AGENTS.md` to match Hybrid v2.1 (`CT211`–`CT214`, `experiment.yaml`, calibrated power model, `pytest`, `CT201` guardrail).
  - Confirm no legacy loose scripts remain (`scripts/generate_data.py`, `km_classifier.py`, etc. already removed in `c4ebc00`).
- [x] Purge stale v2.0 intermediate outputs in `results/` (`rq3_runs/`, `rq3_runs.json`, `final_summary.json`, `tables/*.tex`, `figures/*.pdf`, `inference_metrics.json`, `heldout_corpus_summary.json`, `classification_benchmark.json`, `dataset_audit.json`, `split_meta.json`, `classification_results.parquet`, `test_manifest.parquet`, `test_locators.parquet`) before Phase B–E regenerate a synchronized v2.1 set.
- [ ] Inspect `stash@{0}` contents; drop only after confirming nothing needed is trapped inside (24-file stat reported in Phase A output; awaiting confirmation to drop).
- [x] Confirm `.gitignore` ignores `.venv/`, `data/`, `*.parquet`, `*.onnx`, `*.joblib`, `*.pkl`, `.kaggle/`, `__pycache__/`, `*.egg-info/`, `.pytest_cache/`, while tracking `models/artifact_meta.json`, `results/tables/*.tex`, `results/figures/*.pdf`, and `results/final_summary.json`.

### A.2 Diagnostic Readout (Before Fixing Code)
- [x] Print exact per-source file counts, total MB/GB, and duplicate byte counts (`is_duplicate == True`, plus cross-class SHA-256 overlaps) from `CT211:/mnt/datastore/manifest.parquet`.
- [x] Document exact causes of (a) `0.6139 GB` / `9,001` held-out files (`max_enron_records: 9000`, `max_zanbil_segments: 9000`, `max_arxiv_papers: 6000`, `--dry-run-small 1` `max_pdfs=400`) and (b) `P1 == P2 == 443.5111 MB` total freed (`0.60 MB` dedup + `442.91 MB` del, all `> 5 yr` old, plus `results_analysis.py` combining dedup + deleted).

### Phase A Verification Gate
```bash
git status -s
find . -maxdepth 3 -not -path './.git/*' -not -path './.venv/*' -not -path './data/*' | sort
```
**Pass criteria:** Zero legacy files/results remain; `stash@{0}` reviewed; exact diagnostic numbers printed.

---

## Phase B: Fix Corpus Scale & Cross-Directory Deduplication (`dataset_split.py` & `ingest_corpus.py`)

### B.1 Fix Corpus Scale & Duplicate Representation
- [x] Raise artificial sampling caps in `config/experiment.yaml` (`kaggle.train_limits`) and remove low caps in `ingest_corpus.py` so `CT211:/mnt/datastore` materializes a genuine multi-GB real held-out corpus (target set honestly per available `CT211` disk: currently `44G` free with `10.75G` raw cache; optional `pct resize 211 rootfs +40G` on `local-lvm` which has `713 GiB` free if targeting full `25 GB`).
- [x] Preserve authentic cross-mailbox / cross-directory duplicates across `white`/`grey`/`dark` in both train/test handling (no pre-deduplication during ingestion; `is_duplicate` flag retains ground truth).
- [x] Ensure `bytes_deduplicated` is reported separately from `bytes_deleted` in `rq3_experiment.py` and `results_analysis.py` (both count toward total hot-storage freed; RQ3 table now shows Dedup / Deleted / Cold Migrated separately).

### B.2 Preserve Per-Source Evaluation Epochs
- [x] Ensure `dataset_split.py` writes `t_split_per_source` and `ref_ts_per_source` cleanly into split metadata and `models/artifact_meta.json` (already emitted by `km_train.py` into `artifact_meta.json` + `classification_benchmark.json`; read back by `ingest_corpus.py` via `split_meta.json`).
- [x] Confirm `ingest_corpus.py` applies authentic `os.utime()` and stores `source_dataset`, `created_ts`, `last_access_ts` for every materialized file (verified in code; `_assert_held_out_only` enforces `created_ts >= t_split_per_source[src]`).

### Phase B Verification Gate
```bash
.venv/bin/python -m dark_data_lab.ingest_corpus --config config/experiment.yaml --dry-run-small 1
```
**Pass criteria:** Per-source summary prints realistic multi-format counts, overlapping extensions/timestamps across `white`/`grey`/`dark`, and non-zero cross-category duplicate bytes (`> 1%` of corpus).

- [x] **Verified on `CT211` (5m50s, zero OOM):** `124,320` held-out files (`1.0160 GB`: `103,920` Enron, `7,200` Zanbil, `13,200` arXiv incl. `405` real GCS PDFs, `0` fallbacks), all 7 extensions overlapping across `white`/`grey`/`dark`, `has_global_timestamp_overlap: true`, exact on-disk SHA-256 duplicates **`18,364` files / `50.46 MB` (`4.97%` of corpus)**, cross-class **`46.78 MB` (`4.60%`, `10,484` groups)**. `target_corpus_gb` set honestly to `10.0 GB` (fits `CT211`'s `44G` free disk).

---

## Phase C: Fix KM Feature Starvation, Calibration & Threshold Selection (`features.py`, `km_train.py`, `km_infer.py`)

### C.1 Eliminate Sparse-Feature Starvation in KM + Metadata
- [x] Inside each training fold (zero test leakage): fit `TfidfVectorizer(max_features=3000, ngram_range=(1, 2), sublinear_tf=True)` → `TruncatedSVD(n_components=32, random_state=seed)` → `Normalizer()`.
- [x] Combine the 32 dense KM text components with the 5 standardized metadata features (`37` balanced dense features total) for `RandomForestClassifier`, `LGBMClassifier`, and `LogisticRegression`.
- [x] Regularize `LGBMClassifier` (`min_child_samples=50`, `colsample_bytree=0.8`, `subsample=0.8`, `reg_lambda=1.0`, `num_leaves=31`) to stabilize chronological fold variance.
- [x] Export SVD + normalizer + scaler parameters cleanly as JSON (`svd_params.json`, `vectorizer_vocab.json`, `scaler_params.json`, `calibration_params.json` + SHA-256) and update `km_infer.py` for zero-skew parity.
- [x] Keep all 3 ablations (`metadata_only`, `km_text_only`, `km_plus_metadata`) × 3 models across 5 expanding chronological folds.

### C.2 Probability Calibration & Validation-Selected Operating Threshold
- [x] Calibrate predicted probabilities via true logit-space per-class Platt sigmoid scaling strictly out-of-fold (`oof_chronological_split`: folds 0–2 calibrate on `6,749` rows, folds 3–4 sweep Pareto thresholds on `4,502` rows; never touches held-out test data; Brier `0.418284 → 0.416724`).
- [x] Sweep `theta` over `[0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]` on chronological validation predictions:
  - `chosen_theta_high`: **`0.70`** (feasible; `White FDR = 0.61%`, `Salvageable FDR = 0.00%`, `Dark Recall = 35.92%`).
  - `chosen_theta_mid`: **`0.60`** (feasible; `White Cold-FPR = 3.19%`, `Dark Recall = 44.14%`).
- [x] Record both selected thresholds and full validation Pareto curve in `models/artifact_meta.json` and `results/classification_benchmark.json`.

### C.3 Re-Train on Kaggle (CodeCarbon) & Export Verified Frozen Artifact
- [x] Export winning calibrated pipeline to ONNX (`model.onnx`, `1.7 MB`) + SHA-256-verified JSON preprocessing/calibration artifacts, asserting `max|p_native - p_exported| = 1.788e-07 < 1e-5`.
- [x] Stamp exact `git_commit` (`312ffb69951aa8b6d75f5bc756817272a579961f`) into `models/artifact_meta.json` via `git_commit.txt` + `DDL_GIT_COMMIT` and enforce non-`"unknown"` check in `scripts/pull_kaggle_artifact.sh`.
- [x] Update `ahmedtashin/dark-data-lab-src-v2`, run Kaggle kernel **v5** via `kaggle kernels push -p kaggle/`, and pull via `scripts/pull_kaggle_artifact.sh`.

### Phase C Verification Gate
```bash
.venv/bin/pytest -v tests/test_leakage.py
kaggle kernels push -p kaggle/
bash scripts/pull_kaggle_artifact.sh --config config/experiment.yaml
```
**Pass criteria:** `KM + Metadata` no longer collapses in RF and shows controlled variance; calibrated `dark_recall_at_theta_high` rises substantially above `1.92%` with `fdr_white_at_theta_high <= 1.0%`; ONNX/artifact parity `< 1e-5`, `codecarbon.emissions_kg_co2 > 0`, and non-`"unknown"` `git_commit`.

- [x] **Verified on Kaggle v5 (`312ffb6`):** Winner `km_plus_metadata / lightgbm (onnx)` (`acc=0.6737±0.0106`, `f1=0.6728±0.0105`, `pr_auc=0.8157±0.0138`, vs `metadata_only/lightgbm` `0.7538±0.0219`); RF `km_plus_metadata` jumped to `pr_auc=0.8058±0.0107` (vs `0.7301±0.0318`); `theta_high=0.70` (`35.92%` dark recall, `0.61%` white FDR, `0.00%` salvageable FDR); `theta_mid=0.60` (`3.19%` white cold-FPR); ONNX max diff `1.788e-07`; CodeCarbon `0.003972 kg CO₂` (`0.006272 kWh`, `143.47 s`, `TWN`). Note: `km_infer.py` held-out test metrics on `CT213` will be verified in Phase E after Phase D.

---

## Phase D: Fix `rq3_experiment.py` (Per-Source Clock, Zero Dedup Leakage & Full Cold Accounting)

### D.1 Fix Per-Source TTL Reference Clock (CRITICAL)
- [x] Remove global `eff_ref_ts = float(full_df["created_ts"].max())`.
- [x] Load `ref_ts_per_source` from `models/artifact_meta.json` (fallback: `full_df.groupby("source_dataset")["created_ts"].max()`), computing `ttl_del_cutoff[src]` and `ttl_cold_cutoff[src]` **per `source_dataset`** (also loads validation-selected `chosen_theta_high` / `chosen_theta_mid` from `models/artifact_meta.json`).
- [x] Apply per-source cutoffs consistently across `P1_ttl5`, `P2_ttl5_dedup`, `P3_ttl3_cold_noml`, and `P4_ml_dedup_cold`'s `mtime < ttl_cold_cutoff[src]` fallback.

### D.2 Remove Oracle Label Leakage from Deduplication
- [x] In `_keeper_priority()`, **remove `ground_truth_label`** for all non-oracle policies (`P2`, `P3`, `P4`).
- [x] Rank duplicate keepers strictly by observable metadata: `(int(row["history_access_count"]), float(row["last_access_ts"]), float(row["created_ts"]), str(row["file_id"]))`.
- [x] Restrict `ground_truth_label` inspection strictly to `P5_oracle` (post-action evaluation accounting reads ground truth solely for metrics).

### D.3 Fix Cold-Migration Accounting & Track False Cold Migrations
- [x] Track and log: `false_cold_white_count`, `false_cold_white_bytes`, `white_cold_fpr_count_pct`, `white_cold_fpr_bytes_pct`, `false_cold_grey_count`, `false_cold_grey_bytes`, `salvageable_fdr_count_pct`, and `safety_violation`.
- [x] Pass **all** `bytes_cold_migrated / 1e9` (not just `dark_bytes_cold / 1e9`) into `compute_net_carbon()` so misclassified white/grey files moved to `CT214` honestly incur `R_c = 1` residual carbon.
- [x] Extend `power_model.py` (`FourTierCarbonResult` + `compute_four_tier_net_carbon()`) to track baseline and post-policy volumes across **all four tiers** (`white`, `grey`, `dark`, `cold`) and emit `safety_violation` / `safety_constrained_net_co2_saved_kg_yr`.

### D.4 Regression Unit Tests (`tests/test_leakage.py` & `tests/test_rq3.py`)
- [x] Assert `_keeper_priority` is invariant when `ground_truth_label` flips between `"white"` and `"dark"` (non-oracle mode).
- [x] Assert per-source TTL reference clocks prevent recent Enron (`2002`) and Zanbil (`2019`) `white` files from expiring when mixed with `2026` arXiv files.
- [x] Assert moving a `white` file to cold storage increments `false_cold_white_count`, `white_cold_fpr_count_pct`, and `cold_residual_co2_kg_yr`.
- [x] Also assert `P2_ttl5_dedup` deduplicates cross-dir copies without oracle access, `P4` reads `chosen_theta_high`/`chosen_theta_mid` from `artifact_meta.json`, and `compute_four_tier_net_carbon` flags safety violations and matches `compute_net_carbon` identically on `P5_oracle`.

### Phase D Verification Gate
```bash
.venv/bin/pytest -v tests/test_power_model.py tests/test_leakage.py tests/test_rq3.py
```
**Pass criteria:** All unit and regression tests pass with zero warnings on local assertions.

- [x] **Verified (`23 passed, 1 warning`):** All tests across `test_power_model.py` (7), `test_leakage.py` (11), and `test_rq3.py` (5) pass cleanly (only the expected local `skl2onnx` fallback warning in `test_training_pipeline_no_test_vocab_leakage_and_artifact_meta`).

---

## Phase E: Full `CT211`–`CT214` Re-Run, Publication Artifacts & Clean Commit

### E.1 Execute Full Reproducible Experiment (Detached on `gtax`)
- [x] Materialize the full held-out test corpus on `CT211:/mnt/datastore` (`10.0109 GB`, `124,320` files, `4,878` real GCS PDFs, `0` fallbacks, `47.46 MB` exact SHA-256 duplicates) and snapshot `pct snapshot 211 pre_rq3_clean`.
- [x] Run `km_infer.py` on `CT213` (RO copy) with host Intel RAPL bracketing: `acc=0.4766`, `f1=0.4748`, `pr_auc=0.5988`, `dark_recall@0.70=12.84%`, `fdr_white@0.70=0.48%`, `fdr_salvageable=0.00%`, `white_cold_fpr@0.60=2.84%`, host RAPL `6,480.65 J` (`52.13 J/1k files`), `cpu_tdp_fallback` `8,884.80 J` (`71.47 J/1k files`).
- [x] Run `scripts/run_pipeline.sh --config config/experiment.yaml --mode full` detached on `gtax` (exit `0`; `30/30` runs = 6 paired seeds × 5 policies, `pct rollback 211 pre_rq3_clean`, `CT214` cleanup, host cache flush, live `CT212 → CT211:8000` Prometheus scrape OK).
- [x] Re-run `multi_org_simulation.py` and `results_analysis.py`.

### E.2 Verify Updated Publication Tables, Figures & Docs
- [x] Update `results_analysis.py` so `table_rq3_policies.tex` reports: `Dedup (MB)`, `Deleted (MB)`, `Cold (MB)`, `White FDR (%)`, `White Cold-FPR (%)`, `Salv. Del`, `Net CO₂ Saved (kg/yr)`, `Break-Even`, and two-sided Wilcoxon `p`-values (`n = 6`).
- [x] Regenerate all 3 `.tex` tables and 4 `.pdf` figures cleanly from v2.1 outputs (visually inspected `fig_policy_comparison.pdf`, `fig_pareto_fdr_carbon.pdf`, `fig_ablation_models.pdf`, `fig_multiorg_sensitivity.pdf`).
- [x] Sync `README.md`, `AGENTS.md`, `docs/architecture.md`, and `docs/methodology.md` verbatim with `results/final_summary.json`.
- [x] Confirm `CT201` (`banfn-web`) was never referenced or modified.

### Phase E Verification Gate (Final Commit Sign-Off)
```bash
.venv/bin/pytest -v
git status -s
ls -lh results/final_summary.json results/tables/*.tex results/figures/*.pdf
```
**Final sign-off criteria before committing `refactor/publication-v2`:**
- [x] Zero legacy/untracked clutter; no committed `.parquet`, `.onnx`, or raw data blobs (only tracked `results/final_summary.json`, `results/tables/*.tex`, `results/figures/*.pdf`, `models/artifact_meta.json`).
- [x] `P1`–`P3` show realistic, non-strawman `White FDR` (`4.95 ± 0.05%` count / `77.59 ± 1.64%` bytes, `6/6` safety violations) under per-source TTL clocks.
- [x] `P2_ttl5_dedup` shows genuine cross-directory deduplication (`34.1 ± 0.7 MB`) without reading `ground_truth_label`.
- [x] `P4_ml_dedup_cold` achieves `12.84%` held-out ROT recall (6.7× v2.0's `1.92%`; `35.92%` CV validation), keeps `White FDR = 0.44 ± 0.02%` (`0.01%` bytes, `0/6` violations, `p = 0.03125`), honestly reports `White Cold-FPR = 7.92 ± 0.05%` (`91.91%` bytes from 3-yr fallback), and nets `0.05108 ± 0.00191 kg CO₂/yr` (`811.0 MB` break-even) after subtracting `R_c = 1` on all `6,817.6 MB` cold-migrated, Kaggle CodeCarbon `C_train`, and Proxmox Intel RAPL `C_infer` + migration energy.
- [x] Reported corpus scale in `README.md` matches actual materialized `/mnt/datastore` bytes (`10.0109 GB` / `10,010,873,855` bytes) in `final_summary.json`.
