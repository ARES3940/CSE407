# Dark Data Laboratory — Research Project

A Proxmox-based experimental infrastructure for quantifying the storage-related carbon impact of dark data and evaluating machine-learning-driven lifecycle policies. The experiment runs across four LXC containers and uses an **authentic 20 GB corpus** assembled from real archival and production system data to compare time-based, hybrid, and ML-enhanced data management strategies.

---

## 1. Project Overview

Digital storage infrastructure carries a measurable energy and carbon cost. Dark data — information assets that are retained but rarely or never accessed — represents a substantial and often unrecognised contributor to this cost. This project quantifies the potential carbon savings achievable through systematic dark-data reduction and compares the effectiveness of three lifecycle-policy strategies: a time-based threshold, a time-plus-deduplication hybrid, and an ML-driven classification approach.

The experiment is conducted in a controlled Proxmox VE environment using four lightweight virtualised containers (LXC) that replicate the logical separation of storage, monitoring, compute, and archival tiers found in production data centres. The corpus is built from **real datasets with real timestamps** — web captures from the Common Crawl archive and production system logs from LogHub — so that the policies are evaluated against data with authentic age distributions, authentic duplication, and authentic content heterogeneity rather than generated content.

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
│  │ & Corpus │  │          │  │  Classify│  │ Archive│ │
│  └────┬─────┘  └────┬─────┘  └────┬─────┘  └───┬────┘ │
│       │              │              │              │      │
│       └──────────────┴──────────────┴──────────────┘      │
│                     Shared Datastore                       │
└─────────────────────────────────────────────────────────┘
```

- **CT201** hosts the primary datastore (`/mnt/datastore`) and serves as the experiment orchestration node, running corpus fetching and building, the Prometheus exporter, and the RQ3 lifecycle-policy experiment.
- **CT202** runs a monitoring stack (Prometheus + Grafana) that scrapes storage and carbon metrics from the exporter exposed by CT201 at `http://192.168.0.202:8000/metrics`.
- **CT203** performs the machine-learning classification (RQ2) against the corpus stored on CT201.
- **CT204** acts as a cold archive target; ML-identified ROT files may be migrated here as part of the Group B strategy.

The full pipeline is orchestrated by `scripts/run_pipeline.sh`, which manages container startup, snapshot creation, and sequential execution of each experimental stage.

---

## 4. Container Roles

| Container | ID | Role | Key Services | Mount Points |
|-----------|----|------|-------------|--------------|
| **CT201** | 201 | Storage & corpus construction | Dataset fetch, corpus builder, Prometheus exporter, RQ3 experiment, results analysis | `/mnt/datastore`, `/mnt/cold-archive` |
| **CT202** | 202 | Monitoring | Prometheus, Grafana, alerting | Scrapes metrics from CT201 (`:8000/metrics`) |
| **CT203** | 203 | ML classification | Random Forest classifier (RQ2), confidence scoring | `/mnt/datastore` (read access to corpus) |
| **CT204** | 204 | Cold archive | Archive storage for long-term retention | `/mnt/cold-archive` (destination for cold migration) |

Every script is imported flat into the containers: `scripts/*.py` is copied to `/root/` on the relevant container, so `power_model.py` and `lab_config.py` resolve next to the script that imports them.

---

## 5. Dataset Composition — authentic corpus

The corpus totals **20 GB** (lab range: 15–30 GB) and is assembled entirely from **real data with real timestamps**. No content is synthesised.

### 5.1 Source provenance

| Tier | Source | Collection vintage | Target size | Licence | Timestamps |
|------|--------|--------------------|-------------|---------|------------|
| **White** | Common Crawl — URLs re-captured in ≥ 3 crawls and present in the most recent crawl | 2013–2026 | 5 GB | [Common Crawl Terms of Use](https://commoncrawl.org/terms-of-use) | Real capture time |
| **Grey** | Common Crawl — URLs captured intermittently, with long gaps between captures | 2013–2026 | 6 GB | [Common Crawl Terms of Use](https://commoncrawl.org/terms-of-use) | Real capture time |
| **Dark** | Common Crawl — URLs captured exactly once and never re-crawled | 2008–2026 | 7 GB | [Common Crawl Terms of Use](https://commoncrawl.org/terms-of-use) | Real capture time |
| **Dark** (format diversity) | LogHub — raw production system logs (HDFS_v1, Apache, BGL) | 2008–2019 | 2 GB | Free for research and academic work; cite the LogHub ISSRE'23 paper | Real record time |

**Common Crawl** is a free, open-access web archive published by the Common Crawl Foundation on AWS Open Data. Its crawl vintages run from **2008 to 2026**, and every capture in the CDX index carries its own capture timestamp. Data is retrieved with plain HTTP range requests against `data.commoncrawl.org` — no account, token, or Kaggle re-upload is required.

**LogHub** (logpai/loghub) is a collection of 19 real system-log datasets totalling roughly 77 GB, released for research and academic use with md5 checksums on Zenodo (record `8196385`). Selected members: `HDFS_v1` (1.47 GB, 2008-era timestamps), `Apache` (4.90 MB, 263.9-day span), `BGL` (708.76 MB, 214.7-day span).

### 5.2 Tier assignment: archival liveness

Labels are **not** assigned by source dataset and **not** by age band. They are assigned by a single rule combining an index lookup with the corpus's own vintage history:

| Tier | Rule | Rationale |
|------|------|-----------|
| **White** | Captured in the newest crawl vintage | The asset is still live and being refreshed |
| **Grey** | Not live today, but captured in a recent corpus vintage | Dormant — was active within the last few years, now not refreshed |
| **Dark** | Not live today and last captured in an older vintage | Abandoned — the archival definition of dark data |

The liveness lookup asks the Common Crawl CDX index whether each host was captured in the newest vintage. It is answered from the crawl's `cluster.idx`, one ~280 KB range read per host, at a paced 12 requests/second with a per-object concurrency cap of 2 — the Common Crawl index API itself is unusable at this scale (80% of requests fail with 504s at ~8s median latency). Hosts whose index block cannot be read are recorded as *unknown* and excluded, never assumed dead.

This matters for the validity of the experiment. A label derived from *age alone* would be a near-deterministic function of a feature the classifier already receives, and a naive time-threshold policy would be automatically optimal. Liveness is correlated with age but is **not** determined by it, so:

- a live site contributes captures from every vintage it appeared in — old captures sit in the White tier and recent captures sit in the Dark tier, so the classifier cannot shortcut on the file timestamp;
- a naive age policy is wrong in **both** directions — it keeps recently-abandoned assets and deletes old-but-still-live ones.

**Measured on the built corpus**: an age-only policy removes **79.4%** of the dark tier, not 100% — so the ML policy has real work to do — while wrongly deleting **68.6%** of the White tier and **58.5%** of the Grey tier. The pre-check is written to `results/corpus_actual.json` by the builder, before RQ3 runs.

### 5.3 Natural duplication

Real duplication exists in the corpus without being manufactured: the same URL is captured by many crawls, templated pages repeat across sites, and mirrors duplicate content. The Group C deduplication step therefore operates on genuine duplicates, and the salvageable sub-population of the dark tier consists of real records that merely live in an archived location.

### 5.4 Ground-truth caveat

There is no external ground truth for "dark data" in any public dataset. The tier labels here are a **documented operationalisation** — retention status inferred from archival re-capture behaviour — and not a claim about business value. This is stated explicitly in the methodology and the limitations.

---

## 6. Methodology

### RQ1 — Carbon Impact Estimation

Carbon emissions are estimated using a **storage-energy proxy model** rather than direct physical power measurements. The model is defined as:

```
CF_penalty (kg CO₂/hr) = PUE × ε × V_dark (GB) × R_dark × C_carbon
```

where:
- **PUE** = 1.58 (Power Usage Effectiveness, facility-level multiplier)
- **ε** = 0.00065 kWh/GB/hr (per-gigabyte storage energy proxy)
- **R_dark** = 2 (dark-tier replication factor, from `power_model.py`)
- **C_carbon** = 0.596 kg CO₂/kWh (regional carbon intensity of electricity)

The replication factor is part of the model and must not be omitted: the effective dark-data carbon rate is **twice** the naive proportionality estimate. All figures in this repository are produced by `scripts/power_model.py`; the formula above is reproduced here in the form the code actually uses.

The model is applied to baseline and post-reduction dark-data volumes to estimate the change in hourly and annual carbon equivalent. The proxy is a simplification and should not be interpreted as a direct measurement of physical power draw. See Section 11 (Limitations).

> **Note on the proportionality assumption.** The power model uses a proportionality assumption (energy proportional to data volume), which is the same assumption critiqued in Schien et al. (2025) "Global datacentre electricity consumption is not correlated with data demand" (Energy Policy, Vol. 209, 2026) as a flaw in Castro et al. (2024). The extended `power_model.py` partially addresses this by adding idle power per active storage unit and per-category replication factors, though workload-level heterogeneity (e.g., AI inference vs. cold storage vs. video streaming) remains outside the model's scope. Carbon estimates remain indicative of relative savings between strategies rather than absolute accounting.

### RQ2 — Classification Framework

The Random Forest classifier (KM framework) operates on a feature vector constructed from:

- **Text content**: TF-IDF vectorisation of a 4 KB random sample from each file (`max_features=3000`, `ngram_range=(1,2)`, `min_df=3`)
- **Metadata features**: log-transformed file age (days), log-transformed file size (KB), and file extension code

Evaluation uses a **stratified 70/15/15 train/validation/test split**. The 5-fold cross-validated metrics are computed on train+validation only; the held-out test set is scored once by the final model. Per-class sampling is capped (3,000 files) so the feature matrix fits CT203's 512 MB RAM, while confidence tiering is applied to the **full** dark set in batches so tier counts are not limited by the training cap.

For dark-data files, a confidence-based tiering system classifies predictions into:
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

**Groups run in sequence, not in parallel.** Group B's savings are therefore cumulative on top of Group C's and are reported against the original baseline. A separate "B from baseline" arm runs the ML policy against a pristine copy of the corpus, so that the policies can also be compared independently rather than only as a cumulative chain.

---

## 7. Extended Power Model

The `scripts/power_model.py` module centralises all carbon calculations and extends the simple proportionality model with three additions:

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
- At least **60 GB** of free storage for the datastore, the staged source archives, and the container rootfs
- At least **8 GB RAM** and **4 CPU cores** allocated to the experiment environment
- Network connectivity between containers (default private bridge `vmbr0` or equivalent)
- Outbound HTTPS access to `data.commoncrawl.org` and `zenodo.org` from CT201

### Software Dependencies

Python packages (installed in each relevant container):

```
numpy>=1.24
pandas>=2.0
scikit-learn>=1.3
scipy>=1.10
prometheus-client>=0.19
```

- `scripts/power_model.py` uses only the Python standard library (`math`); no additional packages are required.
- `scripts/lab_config.py` uses only the standard library and holds every path, threshold and hyperparameter shared by the pipeline.

System packages (installed at container build time):

- `fdupes` — required for Group C deduplication in RQ3
- `curl` — used by the pipeline script for exporter health checks
- `git` — for repository cloning

### Container Preparation

- **CT201**: Debian/Ubuntu base; `/mnt/datastore` and `/mnt/cold-archive` directories pre-created; `scripts/*.py` copied flat into `/root/`
- **CT202**: Prometheus + Grafana stack pre-configured to scrape `http://192.168.0.202:8000/metrics`
- **CT203**: Python environment with scikit-learn and dependencies installed; access to `/mnt/datastore` on CT201; `scripts/*.py` copied flat into `/root/`
- **CT204**: Minimal storage target for cold migration

---

## 9. Reproduction Instructions

### Prerequisites
1. Deploy the four LXC containers on Proxmox VE (CT201–CT204) as described in Section 4.
2. Clone the repository into each container's `/root/` directory, or copy `scripts/*.py` flat into `/root/` on CT201 and CT203.
3. Install all Python dependencies from `requirements.txt` in the relevant containers.
4. Ensure `fdupes` is installed on CT201.

### Running the Full Pipeline

```bash
# From CT201, execute the orchestrating script
bash scripts/run_pipeline.sh 20 5 15
```

Arguments (with defaults):

| Argument | Default | Description |
|----------|---------|-------------|
| `CORPUS_GB` | `20` | Target size of the authentic corpus in GB |
| `BASELINE_MIN` | `5` | Duration (minutes) of baseline monitoring before intervention |
| `POSTCHANGE_MIN` | `15` | Duration (minutes) of post-change monitoring after intervention |
| `--fresh` | off | Wipe `/mnt/datastore` and `/mnt/cold-archive` before building |

### Pipeline Stages

The orchestrating script executes nine stages in order:

1. **Container verification** — confirms all four containers are running
2. **Snapshot creation** — snapshots CT201 and CT203 for rollback capability
3. **Dataset fetch** — downloads the source archives named in `config/corpus_manifest.json` and verifies their checksums
4. **Corpus build** — applies the liveness rule, extracts the selected captures and writes `/mnt/datastore/{white,grey,dark}`
5. **Exporter startup** — launches the Prometheus metrics exporter on CT201 (port 8000)
6. **RQ2 classification** — runs `km_classifier.py` on CT203; results are written to `/mnt/datastore/results/`
7. **RQ3 experiment** — executes the three-group lifecycle-policy comparison on CT201
8. **Multi-org simulation** — runs `multi_org_simulation.py` on CT203
9. **Results consolidation** — runs `results_analysis.py` to produce a summary of all findings

> **Migration note.** Stages 3 and 4 (`fetch_datasets.py`, `build_corpus.py`) are the next implementation phases and are not yet present; the pipeline stops with an explicit message rather than silently producing an empty corpus. See Section 13.

### Stage 3 — Dataset fetch

```bash
# From CT201
python3 scripts/fetch_datasets.py --dry-run     # show what would be fetched
python3 scripts/fetch_datasets.py --list        # list manifest sources
python3 scripts/fetch_datasets.py                # fetch and verify everything
```

| Flag | Effect |
|------|--------|
| `--manifest PATH` | Use a different manifest (default `config/corpus_manifest.json`) |
| `--staging-dir PATH` | Stage somewhere other than `/mnt/datastore/real-datasets` |
| `--only ID [ID…]` | Fetch only the named source ids |
| `--jobs N` | Concurrent downloads (default 4) |
| `--force` | Re-download even when a verified copy is staged |
| `--verify-only` | Verify staged archives without downloading anything |
| `--dry-run` | Report what is staged and what is missing, then exit |

The stage is **resumable** (partial downloads continue with an HTTP Range request), **idempotent** (a staged archive with a matching digest is skipped) and **verified**. LogHub archives carry publisher md5 digests on Zenodo and are always checked against them. Common Crawl publishes no per-archive digest, so those archives are pinned on first fetch (trust-on-first-use) and re-checked against the pin on every later run. Every digest, URL and byte count is recorded in `results/fetch_manifest.json`, along with the sha256 of the manifest itself.

### Individual Scripts

| Script | Purpose | Container |
|--------|---------|-----------|
| `scripts/fetch_datasets.py` | Download and verify source archives (Phase 1) | CT201 |
| `scripts/build_corpus.py` | Build the authentic corpus from the manifest (Phase 2) | CT201 |
| `scripts/crawl_index.py` | Common Crawl CDX index client used for the liveness probe | Shared |
| `scripts/km_classifier.py` | RQ2 Random Forest classification | CT203 |
| `scripts/rq3_experiment.py` | RQ3 lifecycle comparison | CT201 |
| `scripts/results_analysis.py` | Consolidated results display | CT201 |
| `scripts/dark_data_exporter.py` | Prometheus metrics exporter | CT201 |
| `scripts/power_model.py` | Centralised carbon/power calculations | Shared |
| `scripts/lab_config.py` | Shared paths, thresholds, cutoffs, hyperparameters | Shared |
| `scripts/multi_org_simulation.py` | Multi-org dark-data carbon simulation | CT203 |
| `scripts/run_pipeline.sh [GB] [baseline] [post] [--fresh]` | Full orchestration | CT201 |
| `scripts/cleanup.sh [--full]` | Reset the datastore and cold archive | Proxmox host |

### Stage 4 — Corpus build

```bash
# From CT201
python3 scripts/build_corpus.py 20          # build a 20 GB corpus
python3 scripts/build_corpus.py 20 --max-probe-hosts 40000 --workers 24
```

| Flag | Effect |
|------|--------|
| `--manifest PATH` | Use a different manifest |
| `--staging-dir PATH` | Read the staged archives from somewhere else |
| `--max-probe-hosts N` | Upper bound on hosts probed (bounds the build time) |
| `--workers N` | Concurrent index requests (default 24) |
| `--seed N` | Selection seed (default 42) |
| `--keep-work` | Keep the intermediate per-segment index files |

The builder indexes the staged WARC segments, probes host liveness, assigns tiers, then extracts the selected pages with their real capture timestamps as file mtimes. It stops probing as soon as every tier budget is met, so a large corpus does not require probing every host. Results land in `results/corpus_actual.json` (composition, age histograms, naive-ceiling pre-check) and `results/corpus_files.csv` (the URL and capture time behind every corpus file).

**Runtime characteristics.** The probe is bound by Common Crawl's index rate limit, not by CPU: roughly 12 hosts/second, so a 20 GB corpus needs on the order of 20,000–40,000 hosts probed. Probe results are cached in `results/liveness_cache.json` and flushed every 500 hosts, so an interrupted run resumes rather than restarting.

---

## 10. Results

**Corpus build complete. RQ2/RQ3 figures pending.** The synthetic-corpus results were removed in phase 0. The authentic corpus has now been built from the staged sources, and `results/corpus_actual.json` plus `results/fetch_manifest.json` are committed below. The classifier and lifecycle experiment have not yet been re-run against it, so there are no classification or CO₂ figures to report until that re-run happens.

### Built corpus (phase 2)

| Tier | Files | Bytes | Capture years | Removed by an age-only policy |
|------|-------|-------|---------------|-------------------------------|
| **White** | 31,345 | 4.83 GB | 2013–2026 | 68.59% |
| **Grey** | 29,830 | 5.80 GB | 2013–2026 | 58.52% |
| **Dark** | 51,391 | 8.92 GB | 2005–2026 | 79.41% |
| **Total** | **112,566** | **18.205 GB** | — | — |

The naive ceiling of **79.41%** is the key validity check: a perfect time-threshold policy would remove 79% of the dark tier, leaving 21% for the ML policy to find, and it would wrongly delete 69% of the White tier and 59% of the Grey tier. The time-based baseline is therefore *not* already optimal, which is the precondition for a meaningful RQ3 comparison.

The result artefacts the pipeline produces are:

| File | Contents |
|------|----------|
| `results/corpus_actual.json` | Per-tier file counts, byte sizes, age histograms, and the naive-ceiling pre-check (Phase 2) |
| `results/classification_meta.json` | RQ2 CV metrics, held-out test metrics, confusion matrix, confidence-tier counts |
| `results/classification_results.json` | Per-file predictions and probabilities (gitignored, large) |
| `results/rq3_summary.json` | RQ3 final comparison summary |
| `results/rq3_timeline.csv` | Time series of storage and carbon measurements |
| `results/rot_high_conf.txt` | High-confidence ROT filenames consumed by Group B (gitignored) |
| `results/rot_uncertain.txt` | Uncertain ROT filenames (gitignored) |
| `results/salvageable_files.txt` | Salvageable files predicted as non-dark (gitignored) |
| `results/rot_files.txt` | Union of high-confidence and uncertain ROT (gitignored) |
| `results/multi_org_simulation.json` | Multi-org dark-data carbon simulation across eight industry profiles |

The multi-organisation simulation is independent of the corpus and remains valid as committed: it applies the extended power model to eight sector profiles at a fixed 25 GB of storage each, showing that the mandatory-hold fraction under regulation (HIPAA, SOX, FERPA, NARA, FDA 21 CFR Part 11, CALEA, PCI-DSS) mediates the relationship between dark-data volume and achievable saving — so a single blanket reduction target is not appropriate across organisations.

---

## 11. Limitations

1. **Proxy-based carbon model.** The CO₂ estimates are derived from a storage-energy proxy model and do not represent direct physical power measurements. The per-gigabyte energy coefficient (ε) and carbon intensity factor (C_carbon) are assumptions that may not reflect the specific hardware, facility, or grid mix of any particular deployment. Results should be interpreted as indicative of relative savings between strategies, not as absolute carbon accounting.

2. **Operationalised ground truth.** Tier labels are derived from archival re-capture behaviour, not from business-value annotations. No public dataset carries ground-truth labels for dark data, so "dark" here means "captured and never re-captured", which is a proxy for abandonment rather than a measurement of business value.

3. **Corpus scale.** The authentic corpus is 20 GB, which is small relative to a production data centre. The multi-organisation simulation assumes a fixed 25 GB per organisation and is parameterised separately from the laboratory corpus.

4. **Source homogeneity within the Common Crawl tier.** All Common Crawl captures are web pages, so the corpus is less heterogeneous than a real enterprise estate. The LogHub subset is included specifically to reintroduce format diversity and to make the format-lean measurable.

5. **Single-run evaluation.** The reported results reflect a single experiment run with fixed random seeds (42 for the classifier and corpus selection, 7 for content sampling offsets). Different seeds would produce different corpus selections and classification outcomes, though the general pattern is expected to hold.

6. **Container isolation constraints.** The ML classifier (CT203) accesses the datastore over a shared mount, but the experiment environment does not replicate the full I/O latency, storage controller behaviour, or network topology of a production system.

7. **RQ3 real-vs-simulated asymmetry.** Group A is a dry-run simulation only, while Groups B and C execute real deletions and migrations. The comparison is meaningful for relative strategy evaluation but should not be extrapolated to absolute savings without independent validation on real infrastructure.

8. **Limited scope of "carbon."** The model accounts for storage energy only and excludes compute, networking, cooling, and end-of-life hardware manufacturing impacts. A full lifecycle assessment would require a more comprehensive model.

9. **fdupes dependency.** Group C's deduplication step depends on the `fdupes` utility being installed and available within CT201. If `fdupes` is absent, the deduplication phase is skipped and Group C effectively degenerates to Group A.

10. **Licensing.** Common Crawl content is provided under the Common Crawl Terms of Use, and individual crawled pages remain subject to their original owners' terms. LogHub datasets are released for research and academic use with an attribution condition. Redistribution of derived corpora is not authorised by either source; the corpus is rebuilt locally from source rather than redistributed.

---

## 12. Repository Structure

```
dark-data-lab/
├── .gitignore                  # Ignores generated data, logs, secrets, and large outputs
├── AGENTS.md                   # Agent-facing project notes
├── README.md                   # This file
├── requirements.txt            # Python package dependencies
├── config/
│   └── corpus_manifest.json    # Source archive provenance: URL, licence, checksum, tier rule (Phase 1)
├── docs/
│   ├── architecture.md         # Container topology and data-flow trace
│   └── methodology.md          # Stage-by-stage experimental method
├── screenshots/                # Dashboard screenshots
├── results/                    # Experiment outputs (committed selectively)
│   ├── corpus_actual.json      # Achieved corpus composition (Phase 2)
│   ├── corpus_files.csv        # URL, host and capture time behind every corpus file
│   ├── liveness_cache.json     # Cached host-liveness probe results (resumable)
│   ├── classification_meta.json
│   ├── classification_results.json     # Per-file predictions (gitignored)
│   ├── rot_high_conf.txt                # (gitignored)
│   ├── rot_uncertain.txt                # (gitignored)
│   ├── salvageable_files.txt            # (gitignored)
│   ├── rot_files.txt                    # (gitignored)
│   ├── rq3_summary.json
│   ├── rq3_timeline.csv
│   └── multi_org_simulation.json
└── scripts/
    ├── run_pipeline.sh          # Full orchestration (Section 9)
    ├── cleanup.sh               # Datastore / cold-archive reset
    ├── fetch_datasets.py        # Download and verify source archives (Phase 1)
    ├── build_corpus.py          # Build the authentic corpus (Phase 2)
    ├── lab_config.py            # Shared paths, thresholds, cutoffs, hyperparameters
    ├── km_classifier.py         # Random Forest + confidence tiers (RQ2)
    ├── rq3_experiment.py        # Three-group lifecycle comparison (RQ3)
    ├── results_analysis.py      # Consolidated results display
    ├── dark_data_exporter.py    # Prometheus metrics exporter (CT201 → CT202)
    ├── power_model.py           # Centralised carbon/power calculations
    └── multi_org_simulation.py  # Multi-org dark-data carbon simulation
```

---

## 13. Migration status

The project is mid-migration from a synthetic corpus to an authentic one. The phases below are the migration plan.

| Phase | Scope | Status |
|-------|-------|--------|
| **0** | Remove the synthetic corpus generator and its results; merge the duplicated real/synthetic script pairs into one canonical script each; introduce `lab_config.py` as the single source of paths, thresholds and cutoffs; fix the cold-archive metric so it reports a run-scoped delta | **Complete** |
| **1** | `config/corpus_manifest.json` + `scripts/fetch_datasets.py`: checksum-verified, resumable download of the source archives | **Complete** |
| **2** | `scripts/build_corpus.py` + `scripts/crawl_index.py`: apply the liveness rule, extract captures, write the corpus with real timestamps, emit `corpus_actual.json` with the naive-ceiling pre-check | **Complete** |
| **3** | Classifier ablations: metadata-only and content-only baselines, plus the within-dark ROT-vs-salvageable task that Group B actually consumes | Pending |
| **4** | RQ3: run Group B from a pristine copy so policies are compared independently; per-run cold-archive scoping | Partially complete (run-scoped cold-archive metric landed in Phase 0) |
| **5** | Clean re-run end to end from a blank slate; commit new results; parameterise the multi-org simulation to the authentic corpus size | Pending |
| **6** | Documentation refresh once fresh results exist | Partially complete (this README) |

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
  note   = {Experimental codebase using an authentic corpus assembled from the
            Common Crawl archive and LogHub production system logs. Carbon
            estimates rely on a storage-energy proxy model and are not direct
            physical measurements.}
}
```

### Source citations

- **Common Crawl** — Common Crawl Foundation. <https://commoncrawl.org/> (Terms of Use: <https://commoncrawl.org/terms-of-use>)
- **LogHub** — Zhu, J., He, S., He, P., Liu, J., & Lyu, M. R. (2020). *Loghub: A large collection of system log datasets towards automated log analytics.* Proceedings of the 16th ACM SIGKDD International Conference on Knowledge Discovery and Data Mining.
