# Experimental Methodology

This document explains the complete experimental pipeline of the Dark Data Laboratory, covering corpus construction, classification, carbon monitoring, lifecycle-policy comparison, and results consolidation.

> **Migration note.** The corpus is now built from authentic sources rather than generated content. The synthetic corpus generator was removed in migration phase 0; see README §13 for the phase status.

---

## 1. Pipeline Overview

The experiment proceeds through nine sequential stages, orchestrated by `scripts/run_pipeline.sh`. Each stage depends on outputs from preceding stages, and the full pipeline is designed to be re-executable from a clean state.

```
Stage 1: Container verification + snapshots
Stage 2: Dataset fetch           (fetch_datasets.py,  CT201 → /mnt/datastore/real-datasets/)
Stage 3: Corpus build            (build_corpus.py,   CT201 → /mnt/datastore/{white,grey,dark})
Stage 4: Carbon exporter launch  (dark_data_exporter.py, CT201 → :8000)
Stage 5: Classification (RQ2)    (km_classifier.py,  CT203 → datastore)
Stage 6: RQ3 experiment           (rq3_experiment.py, CT201)
Stage 7: Multi-org simulation    (multi_org_simulation.py, CT203)
Stage 8: Results consolidation   (results_analysis.py, CT201)
         [Interleaved:]           Prometheus scrapes exporter every 15 s
```

The pipeline uses Proxmox snapshots (created in stage 1 of `run_pipeline.sh`) to enable rollback before any destructive operations occur in RQ3.

---

## 2. Stage 2 — Dataset Fetch (`fetch_datasets.py`)

### Purpose

Download the source archives named in `config/corpus_manifest.json` into `/mnt/datastore/real-datasets/` and verify each against its recorded checksum before anything is built from it.

### Manifest as the source of truth

Every source is described once, in the manifest:

| Field | Meaning |
|-------|---------|
| `id` | Stable identifier used in filenames and logs |
| `kind` | `commoncrawl` or `zenodo` |
| `collection` | Crawl index id (e.g. `CC-MAIN-2025-43`) for Common Crawl sources |
| `segment_count`, `segment_selection` | How many WARC segments to take, and how to spread them across the crawl |
| `paths_index` | URL of the crawl's `warc.paths.gz` listing every segment |
| `url`, `bytes`, `checksum`, `checksum_kind` | Direct download URL, expected size and publisher digest for Zenodo sources |
| `license`, `license_url`, `citation` | Provenance and attribution obligations |
| `log_dataset`, `log_period` | Which LogHub dataset this is and the period its records cover |

The fetch stage is **resumable** and **idempotent**: an archive already present with a matching digest is skipped, a partial download is continued with an HTTP Range request, and a digest mismatch is a hard error that triggers a re-download rather than a warning. There is no Kaggle dependency and no third-party re-upload — every byte comes from the original publisher, so the original licence and provenance are preserved.

### Integrity model

- **LogHub (Zenodo)** publishes an md5 for every archive. These are always checked against the publisher's value.
- **Common Crawl** publishes no per-archive digest. These archives are verified against a sha256 **pinned on first fetch** (trust-on-first-use), stored as a `<archive>.sha256` sidecar next to the file and re-checked on every later run. The pin is recorded in `results/fetch_manifest.json`.

Common Crawl publishes its segment list per crawl as `warc.paths.gz`; the fetch stage downloads that index once, caches it, and selects a deterministic, evenly spread subset of segments so that a crawl contributes URL diversity rather than one contiguous shard.

### Output

`results/fetch_manifest.json` records the manifest's own sha256, the staging directory, and for every archive: source id, URL, byte count, expected and actual digest, verification method, and status (`downloaded`, `cached`, `digest-mismatch`, `failed`).

---

## 3. Stage 3 — Corpus Build (`build_corpus.py`)

### Purpose

Assemble the ~20 GB corpus at `/mnt/datastore/{white,grey,dark}` from the staged archives, applying the archival-liveness tier rule and preserving the real timestamps.

### Tier assignment by archival liveness

The Common Crawl CDX index records, for every capture, the URL, the capture timestamp and the crawl vintage. The build asks the index whether each host in the corpus was captured in the **newest** crawl vintage, and combines that answer with the corpus vintages the host itself appears in:

| Tier | Rule |
|------|------|
| **White** | Captured in the newest crawl vintage — the site is live today |
| **Grey** | Not live today, but captured in a recent corpus vintage — dormant, was active within the last few years |
| **Dark** | Not live today and last captured in an older vintage — abandoned |

A LogHub subset (raw production system logs) is added to the dark tier so that the corpus is not format-homogeneous, which keeps the classifier honest and makes its reliance on file format measurable.

**Why not age bands.** A label derived from age alone would be a near-deterministic function of a feature the classifier already receives, and a naive time-threshold policy would be automatically optimal. Liveness is correlated with age but is *not* determined by it, so a live site contributes captures from every vintage it appeared in: old captures sit in the White tier and recent captures sit in the Dark tier. The naive-ceiling pre-check quantifies the consequence — on the built corpus an age-only policy removes **79.4%** of the dark tier rather than 100%, leaving real work for the ML policy, and it wrongly deletes 68.6% of the White tier.

### Answering the liveness probe

The Common Crawl index API (`index.commoncrawl.org`) is unusable at this scale: measured on this project it returned 504s for 80% of requests with a median latency of ~8s, because it scans the whole crawl index server-side per query.

The build instead reads each crawl's **`cluster.idx`**, which maps SURT prefix ranges to byte ranges inside the crawl's ~890 gzip members of CDX files. Looking a host up therefore costs **one HTTP range request of ~280 KB** instead of a full index scan.

Three properties make this reliable:

- **Pacing.** Requests are limited to 12/s across the pool; S3 throttles bursts with `SlowDown` (503) and `AccessDenied` (403), both of which are per-client and sticky for minutes.
- **Per-object concurrency is capped at 2.** S3 rate-limits concurrent range requests *per object*, and several index blocks live in the same cdx file. Measured: 8 concurrent requests against one object produced 19 refusals in 24 attempts; 2 concurrent produced none.
- **Unreadable blocks are never guessed.** If a block cannot be read after retries, the hosts in it are recorded as *unknown* and excluded from the corpus, rather than being assumed absent (which would silently mislabel live sites as abandoned).

Probe results are cached per host in `results/liveness_cache.json` and flushed every 500 hosts, so an interrupted or throttled run resumes where it left off instead of repeating work.

### Timestamps

Every written file receives the **real** timestamp of the record it came from — the Common Crawl capture time for web pages, and the log's own embedded timestamp for LogHub files. Nothing is back-dated artificially.

LogHub files whose format has no recognised timestamp fall back to the archive member's mtime (the LogHub publication date), which is also real. `results/corpus_actual.json` reports how many chunks used that fallback.

### Determinism

Selection is seeded (`RANDOM_STATE = 42`), so the same manifest and the same source archives yield the same corpus.

### Output

`results/corpus_actual.json` records the achieved composition: per-tier file counts, byte sizes, and an age histogram. It also carries the **naive-ceiling pre-check** — the fraction of the dark tier that a perfect age-only policy would remove — which proves before RQ3 runs that the time-based baseline is not already optimal, and therefore that any Group B advantage is not an artefact of the corpus construction.

`results/corpus_files.csv` maps every corpus file back to the URL, host, capture timestamp and size it came from.

---

## 4. Stage 4 — Carbon Exporter (`dark_data_exporter.py`)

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

The carbon penalty is computed using the **storage-energy proxy** from `power_model.py`:

```
CF (kg CO₂/hr) = PUE × ε × V_dark (GB) × R_dark × C_carbon
```

| Constant | Value | Meaning |
|----------|-------|---------|
| PUE | 1.58 | Facility power usage effectiveness |
| ε | 0.00065 kWh/GB/hr | Per-gigabyte storage energy proxy |
| R_dark | 2 | Dark-tier replication factor |
| C_carbon | 0.596 kg CO₂/kWh | Regional carbon intensity of electricity |

The replication factor is applied by the code and must be included in any hand calculation. This is a **model-based estimate**, not a physical power measurement. See Section 11 of the README for limitations.

---

## 5. Stage 5 — KM Classification (`km_classifier.py`, RQ2)

### Dependencies on Prior Stages

RQ2 requires the corpus built in Stage 3 to be present at `/mnt/datastore/`. CT203 requires read access to this datastore.

### Feature Engineering

For each file, a feature vector is constructed:

**Text features:**
1. Read up to 4,096 bytes from a random offset within each file (sampling strategy avoids loading large binary files entirely)
2. Apply `TfidfVectorizer(max_features=3000, ngram_range=(1,2), min_df=3)` to produce a sparse TF-IDF matrix

**Metadata features:**
3. `log1p(age_days)` — days since file modification time
4. `log1p(size_kb)` — file size in kilobytes (log-transformed)
5. `ext_code` — integer-encoded file extension, from the shared table in `lab_config.py`

The TF-IDF matrix and metadata array are combined via `hstack` into a single sparse feature matrix.

### Model and Evaluation

- **Classifier**: `RandomForestClassifier(n_estimators=200, max_depth=12, min_samples_leaf=3, random_state=42, n_jobs=-1)`
- **Split**: stratified 70 / 15 / 15 train / validation / test
- **CV strategy**: `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`, computed on train+validation only
- **Held-out test**: scored once by the final model, giving a figure independent of the cross-validation folds
- **Scoring metrics**: accuracy, f1_macro, f1_weighted, precision_macro, recall_macro (both test and train)
- **RAM guard**: at most 3,000 files per class are sampled for training, so the feature matrix fits CT203's 512 MB

### Confidence Tiering

Dark-data files are partitioned into three tiers based on predicted dark probability. Tiering runs over the **full** dark set in batches of 5,000, so the tier counts are not limited by the per-class training cap.

| Tier | Threshold | Meaning |
|------|-----------|---------|
| High-confidence ROT | prob_dark ≥ 0.80 | Likely truly redundant/obsolete |
| Uncertain ROT | 0.60 ≤ prob_dark < 0.80 | Ambiguous — may retain value |
| Salvageable | prob_dark < 0.60 | Likely not ROT; may be white or grey data misclassified as dark |

### Output Artifacts

| File | Description |
|------|-------------|
| `classification_results.json` | Per-file predictions and probabilities (gitignored, large) |
| `classification_meta.json` | CV metrics, held-out test metrics, confusion matrix, tier counts, thresholds |
| `rot_high_conf.txt` | Filenames of dark files with predicted dark probability ≥ 0.80 |
| `rot_uncertain.txt` | Filenames with probability ∈ [0.60, 0.80) |
| `salvageable_files.txt` | Filenames with probability < 0.60 |
| `rot_files.txt` | Union of high-confidence and uncertain ROT filenames |

---

## 6. Stage 6 — RQ3 Lifecycle Policy Experiment (`rq3_experiment.py`)

### Dependencies on Prior Stages

- **Stage 3** (corpus must exist at `/mnt/datastore/dark/`)
- **Stage 5** (`rot_high_conf.txt` must exist; it supplies Group B's deletion targets)

### Baseline Monitoring (Phase 0)

Before any intervention, the experiment monitors the dark-data directory for `BASELINE_MIN` minutes (default 5), sampling at `INTERVAL_SEC`-second intervals (default 30). Each sample records: timestamp, dark_gb, file_count, cf_penalty_kg_hr, annual_cf_kg.

### Group A — Time-Based (Dry-Run)

A **simulation only** — no files are deleted. The script counts files whose `mtime` is older than 5 years (`CUTOFF_YEARS_A = 5`, equivalent to 1,825 days) and computes what would be freed. Group A establishes the upper bound of what a naive time-threshold policy can achieve.

### Group C — Hybrid (Time + Dedup, Real)

1. **C1 — Time deletion**: Files older than 5 years are physically deleted from `/mnt/datastore/dark/`.
2. **C2 — Deduplication**: `fdupes -r -d -N` is run on the surviving corpus. The `-d` flag removes duplicates in-place (first file kept, duplicates deleted). The `-N` flag skips confirmation prompts.
3. **Post-change monitoring**: `POST_MIN * 0.3` minutes (default 4.5 min) of monitoring on the Group C survivors.

### Group B — ML-Driven (Real, on Group C Survivors)

Group B operates on the same corpus that Group C has already modified (time-deleted and deduplicated).

1. **B1 — ML ROT deletion**: Files present in the high-confidence ROT set from `rot_high_conf.txt` are deleted. This targets ROT that survived the time-based threshold.
2. **B2 — Cold migration**: Files older than 3 years (`COLD_MIGRATE_YEARS = 3`, equivalent to 1,095 days) that remain after B1 are moved to `/mnt/cold-archive/` (CT204) using `shutil.move`. This simulates tiering aged non-ROT data to lower-cost storage.
3. **Post-change monitoring**: Full `POST_MIN` minutes (default 15) of monitoring on the Group B survivors.

### Sequential execution and comparison semantics

The three groups run **in sequence**, not in parallel. Group A is measured on the untouched corpus; Group C then modifies it; Group B operates on Group C's survivors. Every group's "storage freed" is reported against the **original** baseline, so Group B's figure is cumulative on top of Group C's. The `B vs A` comparison therefore describes a pipeline (A → C → B), not two independent policies applied to the same input.

A separate "B from baseline" arm runs the ML policy against a pristine copy of the corpus, so that the policies can additionally be compared independently of each other.

### Cold-archive accounting

`/mnt/cold-archive` is a persistent path shared across runs. `rq3_summary.json` therefore reports:

- `cold_archive_gb` — bytes moved into the archive **by this run** (the run-scoped delta)
- `cold_archive_total_gb` — the absolute on-disk total (informational)

Reporting the delta prevents a leftover archive from a previous run being mistaken for the current run's result.

### Final Comparison

After all groups complete, a summary table is printed and written to `rq3_summary.json`:

- Baseline dark volume (identical for all groups)
- Remaining volume after reduction
- Storage freed per group
- CF delta and annual CO₂ saving per group
- Percentage improvements (C vs A, B vs A, B vs C)

---

## 7. Stage 8 — Results Consolidation (`results_analysis.py`)

Reads `classification_meta.json` and `rq3_summary.json` from the results directory and prints a formatted summary to stdout, suitable for copy-paste into LaTeX tables.

This stage does not produce file outputs; it is a human-readable summarisation tool.

---

## 8. Stage 1 & 9 — Orchestration (`run_pipeline.sh`)

The shell script manages the full execution flow across all four containers:

1. **Container verification** — ensures CT201–CT204 are running
2. **Snapshot creation** — Proxmox snapshots `pre_experiment` on CT201 and CT203 for rollback
3. **Dataset fetch** — `fetch_datasets.py` on CT201
4. **Corpus build** — `build_corpus.py` on CT201
5. **Exporter launch** — starts `dark_data_exporter.py` on CT201, waits for the metrics endpoint
6. **RQ2 classification** — `km_classifier.py` on CT203, verifies output artifacts on CT201
7. **RQ3 experiment** — `rq3_experiment.py` on CT201
8. **Multi-org simulation** — `multi_org_simulation.py` on CT203
9. **Results consolidation** — `results_analysis.py` on CT201

### Argument Handling

| Argument | Position | Default | Passed to |
|----------|----------|---------|-----------|
| CORPUS_GB | $1 | 20 | `build_corpus.py`, `rq3_experiment.py` |
| BASELINE_MIN | $2 | 5 | `rq3_experiment.py` |
| POSTCHANGE_MIN | $3 | 15 | `rq3_experiment.py` |
| INTERVAL_SEC | — | 30 | `rq3_experiment.py` (hardcoded in script) |
| --fresh | flag | off | Wipes the datastore and cold archive before the build |

---

## 9. Artifact Dependency Graph

```
config/corpus_manifest.json
    │
fetch_datasets.py ──> /mnt/datastore/real-datasets/ (checksum-verified)
    │
build_corpus.py ──> white/, grey/, dark/   (mtime = real capture timestamp)
    │                     │
    │                     ├────> dark_data_exporter.py ──> :8000/metrics ──> Prometheus ──> Grafana
    │                     │
    │                km_classifier.py
    │                     │
    │       classification_results.json + rot_high_conf.txt
    │                     │
    │                rq3_experiment.py  (reads corpus, performs deletions/migrations)
    │                     │
    │       rq3_summary.json + rq3_timeline.csv
    │                     │
    └──────────────> results_analysis.py ──> stdout summary
```

---

## 10. Re-Runnability

The experiment is **not idempotent** — Groups B and C modify the corpus on disk through real deletions and migrations. To re-run:

1. Restore from Proxmox snapshots (created automatically by `run_pipeline.sh`), **or**
2. Run `scripts/cleanup.sh` to wipe the datastore, the staged archives and the cold archive, **or**
3. Start with `run_pipeline.sh 20 5 15 --fresh`, which wipes the datastore and rebuilds the corpus from the manifest

Because the corpus builder recreates the corpus deterministically from the manifest and the staged archives, a fresh run does not depend on a snapshot restore.
