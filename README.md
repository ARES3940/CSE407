# Dark Data Laboratory — Research Project

A Proxmox-based experimental infrastructure for quantifying the storage-related carbon impact of dark data and evaluating machine-learning-driven lifecycle policies. The experiment is implemented across four LXC containers and uses a 25 GB synthetic corpus to compare time-based, hybrid, and ML-enhanced data management strategies.

---

## 1. Project Overview

Digital storage infrastructure carries a measurable energy and carbon cost. Dark data — information assets that are retained but rarely or never accessed — represents a substantial and often unrecognised contributor to this cost. This project quantifies the potential carbon savings achievable through systematic dark-data reduction and compares the effectiveness of three lifecycle-policy strategies: a time-based threshold, a time-plus-deduplication hybrid, and an ML-driven classification approach.

The experiment is conducted in a controlled Proxmox VE environment using four lightweight virtualised containers (LXC) that replicate the logical separation of storage, monitoring, compute, and archival tiers found in production data centres. A synthetic corpus of 25 GB is generated with categorised white, grey, and dark data to ensure reproducibility and eliminate dependence on proprietary or sensitive real-world data.

---

## 2. Research Questions

| ID | Question |
|----|----------|
| **RQ1** | What is the estimated storage-related carbon impact of an active dark-data corpus, and how does it change after dark-data reduction? |
| **RQ2** | How accurately can a Random Forest classifier with a KM (Keyword-in-Metadata plus Metadata) feature framework classify files into White, Grey, and Dark categories, and what confidence tiers emerge for dark-data files? |
| **RQ3** | How do time-based, hybrid time-plus-deduplication, and ML-enhanced lifecycle policies compare in terms of storage freed and estimated CO₂ savings? |

---

## 3. Architecture

The laboratory is deployed on a Proxmox VE host as four LXC containers (CT201–CT204), interconnected over a private virtual network. The architecture follows a tiered model:

```
┌─────────────────────────────────────────────────────────┐
│                   Proxmox VE Host                       │
│                                                         │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌────────┐ │
│  │  CT201   │  │  CT202   │  │  CT203   │  │ CT204  │ │
│  │ Storage  │  │Monitor   │  │  ML      │  │ Cold   │ │
│  │ & Gen    │  │          │  │  Classify│  │ Archive│ │
│  └────┬─────┘  └────┬─────┘  └────┬─────┘  └───┬────┘ │
│       │              │              │              │      │
│       └──────────────┴──────────────┴──────────────┘      │
│                     Shared Datastore                       │
└─────────────────────────────────────────────────────────┘
```

- **CT201** hosts the primary datastore (`/mnt/datastore`) and serves as the experiment orchestration node, running data generation, the Prometheus exporter, and the RQ3 lifecycle-policy experiment.
- **CT202** runs a monitoring stack (Prometheus + Grafana) that scrapes storage and carbon metrics from the exporter exposed by CT201 at `http://192.168.0.202:8000/metrics`.
- **CT203** performs the machine-learning classification (RQ2) against the corpus stored on CT201.
- **CT204** acts as a cold archive target; ML-identified ROT files may be migrated here as part of the Group B strategy.

The full pipeline is orchestrated by `scripts/run_pipeline.sh`, which manages container startup, snapshot creation, and sequential execution of each experimental stage.

---

## 4. Container Roles

| Container | ID | Role | Key Services | Mount Points |
|-----------|----|------|-------------|--------------|
| **CT201** | 201 | Storage & corpus generation | Data generator, Prometheus exporter, RQ3 experiment, results analysis | `/mnt/datastore`, `/mnt/cold-archive` |
| **CT202** | 202 | Monitoring | Prometheus, Grafana, alerting | Scrapes metrics from CT201 (`:8000/metrics`) |
| **CT203** | 203 | ML classification | Random Forest classifier (RQ2), confidence scoring | `/mnt/datastore` (read-only access to corpus) |
| **CT204** | 204 | Cold archive | Archive storage for long-term retention | `/mnt/cold-archive` (destination for cold migration) |

---

## 5. Dataset Composition

The synthetic corpus totals **25 GB** and is partitioned into three data categories, each reflecting a distinct access pattern and expected lifecycle:

| Category | Size | File Count | File Types | Characteristics |
|----------|------|-----------|------------|-----------------|
| **White** | 5.000 GB | 1,332 | `.csv`, `.log` | Active business records; recent timestamps (2023–2025); regularly accessed |
| **Grey** | 6.500 GB | 1,874 | `.csv`, `.log` | Semi-active records; intermediate timestamps (2021–2023); occasional access |
| **Dark** | 13.502 GB | 2,220 | `.bak`, `.tmp`, `.csv` | Inactive or ROT (Redundant, Obsolete, Trivial); older timestamps (2017–2022); rarely or never accessed |

The dark-data category is further composed of:
- **ROT binary** (40%): `.bak` files with mixed binary and text content, simulating obsolete backups
- **ROT text** (25%): `.tmp` files representing temporary or junk data
- **Salvageable** (20%): `.csv` files that may retain business value despite age
- **Duplicates of white files** (15%): exact copies of white-category CSV files placed into the dark directory, testing deduplication effectiveness

The corpus is generated deterministically (seed `42`) using the `Faker` library for synthetic content, ensuring full reproducibility.

---

## 6. Methodology

### RQ1 — Carbon Impact Estimation

Carbon emissions are estimated using a **storage-energy proxy model** rather than direct physical power measurements. The model is defined as:

```
CF_penalty (kg CO₂/hr) = PUE × ε × V_dark (GB) × C_carbon
```

where:
- **PUE** = 1.58 (Power Usage Effectiveness, facility-level multiplier)
- **ε** = 0.00065 kWh/GB/hr (per-gigabyte storage energy proxy)
- **C_carbon** = 0.596 kg CO₂/kWh (regional carbon intensity of electricity)

The model is applied to baseline and post-reduction dark-data volumes to estimate the change in hourly and annual carbon equivalent. The proxy is a simplification and should not be interpreted as a direct measurement of physical power draw. Details and caveats are discussed in Section 11 (Limitations).

> **Note on the proportionality assumption.** The project's power model previously used a simple proportionality assumption (energy proportional to data volume), which is the same assumption critiqued in Schien et al. (2025) "Global datacentre electricity consumption is not correlated with data demand" (Energy Policy, Vol. 209, 2026) as a flaw in Castro et al. (2024). The updated `power_model.py` partially addresses this by adding idle power per active storage unit and per-category replication factors, though workload-level heterogeneity (e.g., AI inference vs. cold storage vs. video streaming) remains outside the model's scope. Carbon estimates remain indicative of relative savings between strategies rather than absolute accounting.

### RQ2 — Classification Framework

The Random Forest classifier (KM framework) operates on a feature vector constructed from:
- **Text content**: TF-IDF vectorisation of a 4 KB random sample from each file (`max_features=3000`, `ngram_range=(1,2)`)
- **Metadata features**: log-transformed file age (days), log-transformed file size (KB), and file extension code

A 5-fold stratified cross-validation yields the reported accuracy and F1 scores. For dark-data files, a confidence-based tiering system classifies predictions into:
- **High-confidence ROT** (predicted dark probability ≥ 0.80)
- **Uncertain ROT** (0.60 ≤ probability < 0.80)
- **Salvageable** (probability < 0.60) — files predicted as non-dark and potentially recoverable

### RQ3 — Lifecycle Policy Comparison

Three experimental groups are compared on the same dark-data corpus:

| Group | Method | Description |
|-------|--------|-------------|
| **A** | Time-based (dry-run) | Simulates deletion of files older than 5 years; corpus remains untouched |
| **C** | Hybrid (time + dedup) | Deletes files > 5 years old, then runs `fdupes` to remove duplicates from survivors |
| **B** | ML-driven (dedup + ML + cold) | Deletes high-confidence ML-identified ROT files from Group C survivors, then migrates remaining aged files (> 3 years) to cold storage (CT204) |

Each group's storage freed and estimated annual CO₂ saving are reported relative to the same baseline. Group A is a dry-run simulation; Groups B and C execute real deletions and migrations on the surviving corpus.

---

## 7. Extended Power Model

The `scripts/power_model.py` module centralises all carbon calculations and extends the simple proportionality model used in the methodology with three additions:

| Parameter | Symbol | Value | Description |
|-----------|--------|-------|-------------|
| Power Usage Effectiveness | PUE | 1.58 | Facility-level multiplier |
| Storage energy proxy | ε | 0.00065 kWh/GB/hr | Per-gigabyte storage energy |
| Carbon intensity | C | 0.596 kg CO₂/kWh | Bangladesh grid (SREDA) |
| Idle power per unit | P_IDLE | 0.003 kW per 10 GB | Power drawn by an active but idle storage unit |
| Backup overhead | — | 8% of proportional storage power | Infrastructure overhead for backup systems |
| Replication (white) | R_w | 3× | White data replication factor |
| Replication (grey) | R_g | 2× | Grey data replication factor |
| Replication (dark) | R_d | 2× | Dark data replication factor |
| Replication (cold) | R_c | 1× | Cold archive replication factor |
| Deprovisioning lag | τ | 7 days | Time constant for exponential savings accrual |

The total power draw is computed as:

```
P_total = PUE × (P_storage + P_idle + P_backup)
```

where `P_storage` sums per-category replicated storage energy, `P_idle` scales with the number of active 10 GB units, and `P_backup` is 8% of `P_storage`. Power savings from deletion accrue gradually following an exponential model:

```
CF_saved(t) = CF_theoretical × (1 − e^(−t / τ))
```

with τ = 7 days. At day 7, approximately 63% of theoretical savings are realised; at day 30, approximately 95%.

---

## 8. Installation Requirements

### Host System
- **Proxmox VE** (version ≥ 7.0 recommended) with LXC support enabled
- At least **50 GB** of free storage for the datastore and container rootfs
- At least **8 GB RAM** and **4 CPU cores** allocated to the experiment environment
- Network connectivity between containers (default private bridge `vmbr0` or equivalent)

### Software Dependencies

Python packages (installed in each relevant container):

```
numpy>=1.24
pandas>=2.0
scikit-learn>=1.3
prometheus-client>=0.19
faker>=19.0
```

- `scripts/power_model.py` uses only the Python standard library (`math`); no additional packages are required.
- `scripts/multi_org_simulation.py` imports from `power_model.py`; ensure `power_model.py` is present at `/root/` on CT203 before running the multi-org simulation.

System packages (installed at container build time):
- `fdupes` — required for Group C deduplication in RQ3
- `curl` — used by the pipeline script for exporter health checks
- `git` — for repository cloning

### Container Preparation
- CT201: Debian/Ubuntu base; `/mnt/datastore` and `/mnt/cold-archive` directories pre-created
- CT202: Prometheus + Grafana stack pre-configured to scrape `http://192.168.0.202:8000/metrics`
- CT203: Python environment with scikit-learn and dependencies installed; access to `/mnt/datastore` on CT201
- CT204: Minimal storage target for cold migration

---

## 9. Reproduction Instructions

### Prerequisites
1. Deploy the four LXC containers on Proxmox VE (CT201–CT204) as described in Section 4.
2. Clone the repository into each container's `/root/` directory (or a shared mount accessible from CT201 and CT203).
3. Install all Python dependencies from `requirements.txt` in the relevant containers.
4. Ensure `fdupes` is installed on CT201.

### Running the Full Pipeline

```bash
# From CT201, execute the orchestrating script
bash scripts/run_pipeline.sh 25 5 15
```

Arguments (with defaults):

| Argument | Default | Description |
|----------|---------|-------------|
| `CORPUS_GB` | `25` | Target size of the synthetic corpus in GB |
| `BASELINE_MIN` | `5` | Duration (minutes) of baseline monitoring before intervention |
| `POSTCHANGE_MIN` | `15` | Duration (minutes) of post-change monitoring after intervention |

### Pipeline Stages
The orchestrating script executes eight stages in order:

1. **Container verification** — confirms all four containers are running
2. **Snapshot creation** — snapshots CT201 and CT203 for rollback capability
3. **Corpus generation** — runs `generate_data.py` to produce the 25 GB synthetic corpus
4. **Exporter startup** — launches the Prometheus metrics exporter on CT201 (port 8000)
5. **RQ2 classification** — runs `km_classifier.py` on CT203; results are written to `/mnt/datastore/results/`
6. **RQ3 experiment** — executes the three-group lifecycle-policy comparison on CT201
7b. **Multi-org simulation** — runs `multi_org_simulation.py` on CT203; results written to `/mnt/datastore/results/multi_org_simulation.json`
8. **Results consolidation** — runs `results_analysis.py` to produce a summary of all findings

### Individual Scripts

| Script | Purpose | Container |
|--------|---------|-----------|
| `scripts/generate_data.py [GB]` | Generate synthetic corpus | CT201 |
| `scripts/km_classifier.py` | RQ2 Random Forest classification | CT203 |
| `scripts/rq3_experiment.py [baseline] [post] [interval]` | RQ3 lifecycle comparison | CT201 |
| `scripts/results_analysis.py` | Consolidated results display | CT201 |
| `scripts/dark_data_exporter.py` | Prometheus metrics exporter | CT201 |
| `scripts/power_model.py` | Centralised carbon/power calculations | Shared |
| `scripts/multi_org_simulation.py` | Multi-org dark-data carbon simulation | CT203 |
| `scripts/run_pipeline.sh [GB] [baseline] [post]` | Full orchestration | CT201 |

---

## 10. Results

### RQ2 — Classification Performance

| Metric | Value |
|--------|-------|
| 5-fold CV Accuracy | 94.23% |
| 5-fold CV Macro F1 | 93.93% |
| Total files classified | 5,426 |
| Dark files analysed | 2,220 |
| High-confidence ROT (≥ 80%) | 1,508 (67.9%) |
| Uncertain ROT (60–80%) | 469 (21.1%) |
| Salvageable (< 60%) | 243 (10.9%) |
| Salvageable → predicted White | 57 |

### RQ3 — Lifecycle Policy Comparison

| Metric | Group A (Time) | Group C (Hybrid) | Group B (ML-driven) |
|--------|---------------|------------------|---------------------|
| Baseline dark data (GB) | 13.5021 | 13.5021 | 13.5021 |
| Remaining after reduction (GB) | 3.1661 | 3.1029 | 0.1170 |
| Storage freed (GB) | 10.3360 | 10.3992 | 13.3851 |
| Annual CO₂ saving (kg/yr) | 110.8414 | 111.5191 | 143.5398 |
| B vs A improvement | — | — | **29.5%** |

**Notes on the table:**
- Group A is a simulated dry-run; no files are actually deleted.
- Group C frees marginally more than Group A through deduplication of duplicate white copies in the dark corpus (0.0632 GB additional).
- Group B achieves the largest reduction (13.39 GB, 99.1%) by combining deduplication, ML-based ROT identification, and cold archival of aged non-ROT files.
- All carbon values are estimates from the storage-energy proxy model and are not derived from direct physical power measurements.

### Multi-Organisation Simulation

Applying the extended power model to three simulated organisation profiles at a fixed 25 GB total storage each:

| Profile | Dark (GB) | Mandatory Hold (GB) | Removable (GB) | Baseline (kg CO₂/yr) | After ML (kg CO₂/yr) | Saving (kg CO₂/yr) |
|---|---|---|---|---|---|---|
| Org-A Healthcare (HIPAA) | 12.00 | 4.20 | 7.80 | 128.69 | 45.04 | 83.65 |
| Org-B Finance (SOX) | 15.25 | 6.86 | 8.39 | 163.54 | 73.59 | 89.95 |
| Org-C Enterprise (none) | 13.50 | 0.00 | 13.50 | 144.77 | 0.00 | 144.77 |

**Key finding:** Org-B (Finance) has the highest dark-data ratio (61%) and the largest baseline carbon penalty of the three profiles, but its *achievable* saving (89.95 kg/yr) is lower than Org-C's (144.77 kg/yr) because its 45% mandatory-hold fraction under SOX constrains how much dark data can actually be removed regardless of classification confidence. Org-C, with no mandated retention framework, can in principle eliminate its entire dark-data carbon penalty. This shows regulatory context is a first-order constraint on achievable carbon reduction, not a secondary detail — a single blanket reduction target is not appropriate across organisations.

Deprovisioning-lag-adjusted savings (τ=7 days) for each profile:

| Profile | Saved at day 7 (kg/hr) | Saved at day 30 (kg/hr) |
|---|---|---|
| Org-A Healthcare | 0.006036 | 0.009417 |
| Org-B Finance | 0.006491 | 0.010127 |
| Org-C Enterprise | 0.010447 | 0.016299 |

**Notes:**
- Mandatory hold fractions reflect legal/regulatory constraints (HIPAA 6–10 yr hold for Healthcare, SOX 7 yr for Financial Services, none for General Enterprise).
- Post-ML CF for Org C is zero because no mandatory hold exists, so all dark data is removable.
- Deprovisioning-lag-adjusted savings use the exponential model with τ=7 days from `power_model.py`; savings accrue gradually after deletion, reaching ~63% of theoretical maximum by day 7 and ~95% by day 30.
- All values are indicative of relative savings between strategies and are not absolute carbon accounting.

---

## 11. Limitations

1. **Proxy-based carbon model.** The CO₂ estimates are derived from a storage-energy proxy model and do not represent direct physical power measurements. The per-gigabyte energy coefficient (ε) and carbon intensity factor (C_carbon) are assumptions that may not reflect the specific hardware, facility, or grid mix of any particular deployment. Results should be interpreted as indicative of relative savings between strategies, not as absolute carbon accounting.

2. **Synthetic corpus (primary pipeline).** The primary corpus is generated from synthetic content (using the `Faker` library) and does not reflect the characteristics of any real organisation's data. File sizes, formats, access patterns, and duplication structures are generated from simplified distributions. Section 13 describes a parallel validation on real Kaggle-sourced datasets (Enron emails, HDFS logs, retail/vehicle transaction records); that validation has its own limitations, notably source-provenance labelling (Section 13.3).

3. **Single-run evaluation.** The reported results reflect a single experiment run with fixed random seeds (42 for corpus generation, 7 for classification). Different seeds would produce different file distributions and classification outcomes, though the general pattern is expected to hold.

4. **Container isolation constraints.** The ML classifier (CT203) accesses the datastore over a shared mount, but the experiment environment does not replicate the full I/O latency, storage controller behaviour, or network topology of a production system.

5. **RQ3 real-vs-simulated asymmetry.** Group A is a dry-run simulation only, while Groups B and C execute real deletions and migrations. The comparison is meaningful for relative strategy evaluation but should not be extrapolated to absolute savings without independent validation on real infrastructure.

6. **Limited scope of "carbon."** The model accounts for storage energy only and excludes compute, networking, cooling, and end-of-life hardware manufacturing impacts. A full lifecycle assessment would require a more comprehensive model.

7. **fdupes dependency.** Group C's deduplication step depends on the `fdupes` utility being installed and available within CT201. If `fdupes` is absent, the deduplication phase is skipped and Group C effectively degenerates to Group A.

---

## 12. Repository Structure

```
dark-data-lab/
├── .gitignore                  # Ignores generated data, logs, secrets, and large outputs
├── README.md                   # This file
├── requirements.txt            # Python package dependencies
├── config/                     # (Empty) Container configuration directory
├── docs/                       # (Empty) Documentation directory
├── screenshots/                # (Empty) Dashboard screenshots directory
├── results/                        # Experiment outputs (committed selectively)
│   ├── classification_meta.json        # RQ2 CV metrics and confidence-tier counts (synthetic)
│   ├── classification_results.json     # Per-file classification predictions (gitignored)
│   ├── rq3_summary.json                # RQ3 final comparison summary (synthetic)
│   ├── rq3_timeline.csv                # Time-series of storage/CF measurements (synthetic)
│   ├── rot_high_conf.txt               # High-confidence ROT filenames (synthetic)
│   ├── rot_uncertain.txt               # Uncertain ROT filenames (synthetic)
│   ├── salvageable_files.txt           # Salvageable files predicted as non-dark (synthetic)
│   ├── multi_org_simulation.json       # Multi-org dark-data carbon simulation
│   ├── classification_meta_real.json   # RQ2 metrics (real corpus)
│   ├── rq3_summary_real.json           # RQ3 comparison (real corpus)
│   ├── rq3_timeline_real.csv           # RQ3 time-series (real corpus)
│   ├── rot_high_conf_real.txt          # High-confidence ROT filenames (real)
│   ├── rot_uncertain_real.txt          # Uncertain ROT filenames (real)
│   ├── salvageable_files_real.txt      # Salvageable files (real)
│   ├── corpus_scale_decision.json      # Real-corpus scaling rationale
│   └── synthetic_vs_real_comparison.json  # Side-by-side comparison
└── scripts/
    ├── run_pipeline.sh               # Full orchestration script (Section 9)
    ├── generate_data.py              # Synthesises white/grey/dark corpus (RQ1 data)
    ├── km_classifier.py              # Random Forest + confidence tiers (RQ2)
    ├── rq3_experiment.py             # Three-group lifecycle comparison (RQ3)
    ├── results_analysis.py           # Consolidated results display
    ├── dark_data_exporter.py         # Prometheus metrics exporter (CT201 → CT202)
    ├── power_model.py                # Centralised carbon/power calculations (idle, replication, deprovisioning lag)
    ├── multi_org_simulation.py       # Multi-org dark-data carbon simulation (CT203)
    ├── build_real_corpus.py          # Assembles real corpus from Kaggle datasets
    ├── km_classifier_real.py         # Classifier with train/val/test split (real)
    ├── rq3_experiment_real.py        # RQ3 experiment on real corpus
    └── compare_synthetic_vs_real.py  # Side-by-side comparison report
```

---

## 13. Real-Dataset Validation

Alongside the primary synthetic pipeline (Sections 1–12), this repository includes a parallel pipeline that validates the methodology on **real, publicly-available datasets** sourced from Kaggle. The synthetic pipeline's results are **retained as a comparison baseline — not replaced**; both sets of results appear side-by-side below and in the accompanying paper.

### 13.1 Real Datasets Used

| Category | Dataset | Kaggle source | License | Role |
|---|---|---|---|---|
| Dark | Enron Email Dataset | `wcukierski/enron-email-dataset` | copyright-authors | Corporate email archive (~517K individual emails) |
| Grey | LogHub HDFS logs | `omduggineni/loghub-hadoop-distributed-file-system-log-data` | unknown | Hadoop Distributed File System system logs |
| White | Online Retail Transaction Records | `thedevastator/online-retail-transaction-records` | other | UCI-sourced retail transaction records |
| White (fallback) | Vehicle Sales Data | `syedanwarafridi/vehicle-sales-data` | MIT | Independently-sourced vehicle auction records |

The original white source (48 MB UCI retail) was the binding constraint on corpus size. One independent fallback white source (84 MB vehicle sales, distinct domain) was added per the scaling procedure. Even after this addition, white remained scarce relative to grey and dark.

### 13.2 Corpus Scale and Ratio

The real corpus totals **2.90 GB** at an actual ratio of **white 4.4% / grey 51.4% / dark 45.1%**. This is reported honestly and **differs from the synthetic 20/26/54 ratio**. The ratio was **not forced**: structured business records (white) are genuinely scarce among the selected real sources, and compressing grey/dark to fit a 20% white target would have discarded the majority of the real data. The scaling decision and source list are recorded in `results/corpus_scale_decision.json`.

### 13.3 Source-Provenance Labelling (Important Limitation)

File labels (white/grey/dark) are assigned by **which dataset a file originated from**, not by an independent dark-data audit. A file is "dark" because it came from the Enron archive, not because an auditor confirmed it was redundant/obsolete/trivial to a real organisation. This is a standard and necessary simplification for corpus-assembly from public datasets, but it means the classification task is inherently easier on real data than it would be on a true heterogeneous dark-data corpus where white, grey, and dark files coexist in the same directory with no provenance signal. The synthetic pipeline deliberately overlaps distributions to exercise the classifier more rigorously; the real pipeline tests it on naturally-separated sources.

### 13.4 Methodological Differences from the Synthetic Pipeline

| Aspect | Synthetic | Real |
|---|---|---|
| Corpus | 25 GB, 20/26/54 ratio | 2.90 GB, 4.4/51.4/45.1 ratio |
| Labels | Directory-based (Faker) | Source-provenance-based |
| Classifier eval | 5-fold CV only | 5-fold CV **+ held-out test set (15%)** |
| Train/val/test split | None (CV on full set) | 70/15/15 stratified |
| Timestamps | Fabricated (Faker date ranges) | **Real**: Enron `Date:` headers, retail `InvoiceDate`, vehicle `saledate`, HDFS log timestamps |
| mtime source | Fabricated via `os.utime` | Real file modification times preserved from dataset content |

The real pipeline upgrades the evaluation with a proper train/validation/test split and a held-out test set that is never seen during cross-validation or model selection. Because CT203 has only 512 MB RAM, the classifier caps training samples at 3,000 per class (539 white, 2,236 grey, 3,000 dark used) and applies confidence tiers to the full 517K-email dark set in batches. All other methodology (TF-IDF random-offset content read, age/size/extension metadata, RandomForest 200 trees/max_depth=12, confidence thresholds 0.80/0.60, extended power model) is identical to the synthetic pipeline.

### 13.5 Real-Dataset Results

**RQ2 — Classifier Performance**

| Metric | Synthetic | Real |
|---|---|---|
| 5-fold CV accuracy | 94.23% | 100.00% |
| 5-fold CV F1-macro | 93.93% | 100.00% |
| Held-out test accuracy | N/A (CV-only) | 100.00% |
| Held-out test F1-macro | N/A (CV-only) | 100.00% |

*Interpretation:* Accuracy saturates on real data because the three sources (CSV business records, HDFS system logs, Enron emails) are naturally distinct in content, extension, and age. The synthetic corpus, with its deliberately overlapping Faker-generated distributions, is the more demanding classification test. Both are useful: synthetic stress-tests the classifier, real data confirms it separates genuinely different sources.

**RQ2 — Confidence Tiers (dark set)**

| Tier | Synthetic | Real |
|---|---|---|
| High-confidence ROT (≥80%) | 1,508 (67.9%) | 516,196 (99.8%) |
| Uncertain ROT (60–80%) | 469 (21.1%) | 1,155 (0.2%) |
| Salvageable (<60%) | 243 (10.9%) | 47 (0.0%) |

**RQ3 — Lifecycle Policy Comparison**

| Metric | Synthetic (A / C / B) | Real (A / C / B) |
|---|---|---|
| Baseline dark (GB) | 13.5021 / 13.5021 / 13.5021 | 1.3363 / 1.3363 / 1.3363 |
| Storage freed (GB) | 10.336 / 10.399 / 13.385 | 1.311 / 1.311 / 1.311 |
| Annual CO₂ saved (kg/yr) | 110.84 / 111.52 / 143.54 | 14.05 / 14.05 / 14.05 |
| **B vs A improvement** | **+29.5%** | **+0.01%** |

### 13.6 Key Finding

**The value of ML-driven classification is strongly dependent on the age distribution of the dark corpus.** In the synthetic corpus, dark data spans a range of fabricated ages, so the 5-year time cutoff misses younger ROT files that the ML classifier catches (B vs A = +29.5%). In the real Enron corpus, the emails are uniformly ~25 years old, so the 5-year time cutoff alone removes 99.999% of them (517,396 of 517,401 files), leaving almost nothing for the ML classifier to add (B vs A = +0.01%). This is a central result for the paper: **a single blanket preference for ML-driven policies is not justified across all organisational contexts** — the age profile of the dark data determines how much incremental value classification provides over simple time-based deletion.

### 13.7 Real-Pipeline Scripts and Outputs

The real-dataset pipeline adds these files (the original synthetic files are untouched):

- `scripts/build_real_corpus.py` — assembles the real corpus from Kaggle-sourced datasets
- `scripts/km_classifier_real.py` — classifier with train/val/test split and held-out test
- `scripts/rq3_experiment_real.py` — RQ3 experiment operating on the real corpus
- `scripts/compare_synthetic_vs_real.py` — side-by-side comparison report
- `results/corpus_scale_decision.json` — corpus scaling rationale and source list
- `results/classification_meta_real.json` — RQ2 metrics (CV + test)
- `results/rq3_summary_real.json` — RQ3 comparison
- `results/synthetic_vs_real_comparison.json` — full side-by-side for the paper

---

## 14. Citation

If you use this work or reference the methodology, please cite as:

```bibtex
@misc{darkdatalab2026,
  author = {{Dark Data Laboratory}},
  title  = {Dark Data Laboratory — Proxmox-Based Research Infrastructure for
            Evaluating Dark-Data Reduction Strategies and Their Storage-Related
            Carbon Impact},
  year   = {2026},
  url    = {https://github.com/ARES3940/CSE407},
  note   = {Experimental codebase and synthetic dataset. Carbon estimates rely
            on a storage-energy proxy model and are not direct physical
            measurements.}
}
```
