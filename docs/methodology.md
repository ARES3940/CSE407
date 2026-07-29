# Experimental Methodology

This document explains the complete experimental pipeline of the Dark Data Laboratory, covering data generation, classification, carbon monitoring, lifecycle-policy comparison, and results consolidation.

---

## 1. Pipeline Overview

The experiment proceeds through six sequential stages, orchestrated by `scripts/run_pipeline.sh`. Each stage depends on outputs from preceding stages, and the full pipeline is designed to be re-executable from a clean state.

```
Stage 1: Corpus Generation        (generate_data.py, CT201)
Stage 2: Carbon Exporter Launch   (dark_data_exporter.py, CT201 → :8000)
Stage 3: Classification (RQ2)     (km_classifier.py, CT203 → datastore)
Stage 4: RQ3 Experiment            (rq3_experiment.py, CT201)
Stage 5: Results Consolidation     (results_analysis.py, CT201)
          [Interleaved:]           Prometheus scrapes exporter every 15 s
```

The pipeline uses Proxmox snapshots (created in stage 2 of `run_pipeline.sh`) to enable rollback before any destructive operations occur in RQ3.

---

## 2. Stage 1 — Corpus Generation (`generate_data.py`)

### Purpose

Synthesise a 25 GB corpus of files categorised into White (active), Grey (semi-active), and Dark (ROT/inactive) data categories. The corpus is written to `/mnt/datastore/` on CT201.

### Determinism and Seeding

- **Python `random` module** is seeded with `42` at line 6, ensuring deterministic random number generation for file sizes, content, dates, and duplication.
- **`Faker` library** is initialised without an explicit seed (line 5). Synthetic names, emails, and sentences are therefore deterministic for a given `Faker` version but may vary across versions.
- **Directory structure** is recreated deterministically each run (overwriting previous contents).

### Corpus Composition

The corpus is split by target byte size according to fixed ratios:

| Category | Ratio | White | Grey | Dark |
|----------|-------|-------|------|------|
| Share    |       | 20%   | 26%  | 54%  |
| Size (GB)|       | 5.000 | 6.500| 13.502|
| File count|      | 1,332 | 1,874| 2,220|

Each category is populated with files of varying sizes (controlled by `size_mb_range` per category) using a base content block that is replicated and padded to fill the target byte budget.

**Content pools** are pre-built before file generation (lines 29–59):
- CSV base records: 4,000 rows each, with fields `id,name,email,dept,amount,date,status`
- Log base lines: 4,000 lines each, with timestamped severity-prefixed sentences
- Different date ranges are used for different categories to control file age distributions

**Dark-data duplication**: 15% of the dark category's target size consists of exact copies of white CSV files (copied with `shutil.copy2`), ensuring the corpus contains duplicatable content that exercises the deduplication strategy in RQ3 Group C.

### File Age Distribution

Each file's modification time (`mtime`) is set to a random date within a category-specific year range:
- White: 2023–2025 (recent)
- Grey: 2021–2023 (intermediate)
- Dark: 2017–2022 (old)
- Duplicates in dark: 2019–2022

This age distribution is critical for RQ3, where the 5-year cutoff determines which files are eligible for deletion.

---

## 3. Stage 2 — Carbon Exporter (`dark_data_exporter.py`)

### Purpose

Exposes a Prometheus-compatible HTTP metrics endpoint on port 8000, polled by CT202 (Monitoring).

### Metrics Published

| Gauge Name | Labels | Description |
|-----------|--------|-------------|
| `darkdata_storage_bytes` | `category` (white, grey, dark, cold) | Disk usage in bytes per category |
| `darkdata_file_count` | `category` | File count per category |
| `darkdata_cf_penalty_kg_co2` | — | Current CF penalty (kg CO₂/hr) |
| `darkdata_total_gb` | — | Total active storage (white + grey + dark) |
| `darkdata_dark_percentage` | — | Dark data as percentage of active storage |
| `darkdata_cf_annual_kg_co2` | — | Annualised CF penalty (kg CO₂/yr) |

### Collection Interval

The exporter collects storage metrics every 15 seconds via `du -sb` and `os.listdir()` file counting. The Prometheus server on CT202 scrapes this endpoint at its default interval (typically 15 s).

### Carbon Proxy Model

The carbon penalty is computed using a **storage-energy proxy**:

```
CF (kg CO₂/hr) = PUE × ε × V_dark (GB) × C_carbon
```

| Constant | Value | Meaning |
|----------|-------|---------|
| PUE | 1.58 | Facility power usage effectiveness |
| ε | 0.00065 kWh/GB/hr | Per-gigabyte storage energy proxy |
| C_carbon | 0.596 kg CO₂/kWh | Regional carbon intensity of electricity |

This is a **model-based estimate**, not a physical power measurement. See Section 10 of the README for limitations.

---

## 4. Stage 3 — KM Classification (`km_classifier.py`, RQ2)

### Dependencies on Prior Stages

RQ2 requires the corpus generated in Stage 1 to be present at `/mnt/datastore/`. CT203 requires read access to this datastore.

### Feature Engineering

For each file, a feature vector is constructed:

**Text features:**
1. Read up to 4,096 bytes from a random offset within each file (sampling strategy avoids loading large binary files entirely)
2. Apply `TfidfVectorizer(max_features=3000, ngram_range=(1,2), min_df=3)` to produce a sparse TF-IDF matrix

**Metadata features:**
3. `log1p(age_days)` — days since file modification time
4. `log1p(size_kb)` — file size in kilobytes (log-transformed)
5. `ext_code` — integer-encoded file extension (.csv→0, .json→1, .log→2, .bak→3, .tmp→4, other→5)

The TF-IDF matrix and metadata array are combined via `hstack` into a single sparse feature matrix.

### Model and Evaluation

- **Classifier**: `RandomForestClassifier(n_estimators=200, max_depth=12, min_samples_leaf=3, random_state=42, n_jobs=-1)`
- **CV strategy**: `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`
- **Scoring metrics**: accuracy, f1_macro, f1_weighted, precision_macro, recall_macro (both test and train)
- The final model is trained on the full dataset and used to generate per-file predictions and probabilities

### Output Artifacts

| File | Description |
|------|-------------|
| `classification_results.json` | Per-file predictions and probabilities (gitignored, large) |
| `classification_meta.json` | CV metrics, tier counts, confidence thresholds |
| `rot_high_conf.txt` | Filenames of dark files with predicted dark probability ≥ 0.80 |
| `rot_uncertain.txt` | Filenames with probability ∈ [0.60, 0.80) |
| `salvageable_files.txt` | Filenames with probability < 0.60 |
| `rot_files.txt` | Union of high-confidence and uncertain ROT filenames |

### Confidence Tiering

Dark-data files are partitioned into three tiers based on predicted dark probability:

| Tier | Threshold | Meaning |
|------|-----------|---------|
| High-confidence ROT | prob_dark ≥ 0.80 | Likely truly redundant/obsolete |
| Uncertain ROT | 0.60 ≤ prob_dark < 0.80 | Ambiguous — may retain value |
| Salvageable | prob_dark < 0.60 | Likely not ROT; may be white or grey data misclassified as dark |

---

## 5. Stage 4 — RQ3 Lifecycle Policy Experiment (`rq3_experiment.py`)

### Dependencies on Prior Stages

- **Stage 1** (corpus must exist at `/mnt/datastore/dark/`)
- **Stage 3** (`classification_results.json` must exist; used to load the high-confidence ROT set for Group B)

### Carbon Model

Same formula as the exporter (Section 3 of this doc):

```
CF(GB) = PUE × ε × GB × C_carbon
```

All comparison values in RQ3 are derivatives of this model.

### Baseline Monitoring (Phase 0)

Before any intervention, the experiment monitors the dark-data directory for `BASELINE_MIN` minutes (default 5), sampling at `INTERVAL_SEC`-second intervals (default 30). Each sample records: timestamp, dark_gb, file_count, cf_penalty_kg_hr, annual_cf_kg.

### Group A — Time-Based (Dry-Run)

A **simulation only** — no files are deleted. The script counts files whose `mtime` is older than 5 years (CUTOFF_YEARS_A = 5, equivalent to 1,825 days) and computes what would be freed. Group A establishes the upper bound of what a naive time-threshold policy can achieve.

### Group C — Hybrid (Time + Dedup, Real)

1. **C1 — Time deletion**: Files older than 5 years are physically deleted from `/mnt/datastore/dark/`.
2. **C2 — Deduplication**: `fdupes -r -d -N` is run on the surviving corpus. The `-d` flag removes duplicates in-place (first file kept, duplicates deleted). The `-N` flag skips confirmation prompts.
3. **Post-change monitoring**: `POST_MIN * 0.3` minutes (default 4.5 min) of monitoring on the Group C survivors.

### Group B — ML-Driven (Real, on Group C Survivors)

Group B operates on the same corpus that Group C has already modified (time-deleted and deduplicated).

1. **B1 — ML ROT deletion**: Files present in the high-confidence ROT set from `classification_results.json` are deleted. This targets ROT that survived the time-based threshold (files younger than 5 years that are nonetheless ROT).
2. **B2 — Cold migration**: Files older than 3 years (COLD_MIGRATE_YEARS = 3, equivalent to 1,095 days) that remain after B1 are moved to `/mnt/cold-archive/` (CT204) using `shutil.move`. This simulates tiering aged non-ROT data to lower-cost storage.
3. **Post-change monitoring**: Full `POST_MIN` minutes (default 15) of monitoring on the Group B survivors.

### Final Comparison

After all groups complete, a summary table is printed and written to `rq3_summary.json`:
- Baseline dark volume (identical for all groups)
- Remaining volume after reduction
- Storage freed per group
- CF delta and annual CO₂ saving per group
- Percentage improvements (C vs A, B vs A, B vs C)

---

## 6. Stage 5 — Results Consolidation (`results_analysis.py`)

Reads `classification_meta.json` and `rq3_summary.json` from the results directory and prints a formatted summary to stdout, suitable for copy-paste into LaTeX tables.

This stage does not produce file outputs; it is a human-readable summarisation tool.

---

## 7. Stage 6 — Orchestration (`run_pipeline.sh`)

The shell script manages the full execution flow across all four containers:

1. **Container verification** — ensures CT201–CT204 are running
2. **Snapshot creation** — Proxmox snapshots `pre_experiment` on CT201 and CT203 for rollback
3. **Corpus generation** — executes `generate_data.py` on CT201
4. **Exporter launch** — starts `dark_data_exporter.py` on CT201, waits for metrics endpoint to become available
5. **RQ2 classification** — executes `km_classifier.py` on CT203, verifies output artifacts exist on CT201
6. **RQ3 experiment** — executes `rq3_experiment.py` on CT201 with user-provided arguments
7. **Results consolidation** — executes `results_analysis.py` on CT201

### Argument Handling

| Argument | Position | Default | Passed to |
|----------|----------|---------|-----------|
| CORPUS_GB | $1 | 25 | `generate_data.py`, `rq3_experiment.py` |
| BASELINE_MIN | $2 | 5 | `rq3_experiment.py` |
| POSTCHANGE_MIN | $3 | 15 | `rq3_experiment.py` |
| INTERVAL_SEC | — | 30 | `rq3_experiment.py` (hardcoded in script) |

---

## 8. Artifact Dependency Graph

```
generate_data.py
    │
    ├──> white/, grey/, dark/     ──┐
    │                                │
    └──> results/                    │
              │                      │
         dark_data_exporter.py◄──────┤  (reads sizes, publishes metrics)
              │                      │
         km_classifier.py           │  (reads filesystem, produces predictions)
              │                      │
         classification_results.json├────> rq3_experiment.py (loads ROT set)
              │                      │
         rq3_experiment.py          │  (reads corpus, performs deletions/migrations)
              │                      │
         rq3_summary.json           │
         rq3_timeline.csv           │
              │                      │
         results_analysis.py        │  (reads both JSON outputs)
              │                      │
         stdout summary             │
```

---

## 9. Re-Runnability

The experiment is **not idempotent** — Groups B and C modify the corpus on disk through real deletions and migrations. To re-run:

1. Restore from Proxmox snapshots (created automatically by `run_pipeline.sh`)
2. Regenerate the corpus: `bash scripts/run_pipeline.sh 25 5 15`
3. Alternatively, manually delete `/mnt/datastore/white`, `/mnt/datastore/grey`, `/mnt/datastore/dark`, and `/mnt/datastore/results/*` before regeneration

The `cleanup.sh` script referenced in `run_pipeline.sh` (lines 99–101) does not currently exist in the repository and should be created to automate this reset process.
