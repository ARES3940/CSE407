# AGENTS.md

## Project Overview

Proxmox-based dark-data laboratory (CSE407) comparing storage-related carbon impact of dark-data reduction strategies using four LXC containers. The corpus is built from **authentic sources** — Common Crawl captures and LogHub production system logs — with real timestamps, assigned to White/Grey/Dark tiers by **archival liveness** (how often a URL was re-captured), not by source or by age band.

The project is mid-migration from a synthetic corpus to an authentic one. See README §13 for phase status.

## Key Files

- `scripts/run_pipeline.sh` — orchestrates the full experiment (9 stages)
- `scripts/cleanup.sh` — resets the datastore, staged archives and cold archive
- `config/corpus_manifest.json` — source provenance: URL, licence, checksum, segment selection
- `scripts/fetch_datasets.py` — checksum-verified resumable download of the source archives
- `scripts/build_corpus.py` — builds the corpus: index WARC segments, probe liveness, assign tiers, extract with real timestamps
- `scripts/crawl_index.py` — Common Crawl CDX index client (cluster.idx + range reads) used by the liveness probe
- `scripts/lab_config.py` — **single source of truth** for paths, tier thresholds, policy cutoffs, hyperparameters
- `scripts/power_model.py` — carbon/power calculations (idle, replication, deprovisioning lag)
- `scripts/km_classifier.py` — RQ2: Random Forest + confidence tiering
- `scripts/rq3_experiment.py` — RQ3: three-group lifecycle comparison (A/B/C)
- `scripts/results_analysis.py` — consolidated results printer
- `scripts/dark_data_exporter.py` — Prometheus metrics server (port 8000)
- `scripts/multi_org_simulation.py` — eight-profile multi-org carbon simulation

Phases 1 and 2 are complete. Phase 3 (classifier ablations) and phases 4-6 (RQ3 arm isolation, the clean re-run, results) remain.

## Key Constants

Defined in `scripts/power_model.py` and `scripts/lab_config.py` — read them there rather than duplicating values.

- Carbon proxy: PUE=1.58, ε=0.00065 kWh/GB/hr, C=0.596 kg CO₂/kWh, dark replication R_dark=2
- **CF = PUE × ε × V_dark × R_dark × C** — the replication factor is applied by the code and must appear in any hand calculation
- Tier thresholds: high-ROT ≥ 0.80, uncertain ≥ 0.60
- Policy cutoffs: 5 yr (Group A/C time-based), 3 yr (Group B cold migration)
- Corpus target: 20 GB (lab range 15–30 GB)

## Results

`results/` currently holds **no experimental results** — the synthetic-corpus results were removed in migration phase 0 and new figures land after the corpus is built and the pipeline re-run. The pipeline will produce `corpus_actual.json`, `classification_meta.json`, `rq3_summary.json`, `rq3_timeline.csv` and `multi_org_simulation.json`. Large files (`classification_results.json`, `rot_*.txt`) are gitignored.

`results/multi_org_simulation.json` is corpus-independent and remains valid.

The authentic corpus was built successfully: 18.205 GB across 112,566 files (White 31,345 / Grey 29,830 / Dark 51,391), with real capture timestamps spanning 2005-2026. The naive-ceiling pre-check reports that an age-only policy removes 79.41% of the dark tier — not 100% — so the RQ3 comparison is not degenerate.

`results/fetch_manifest.json` is produced by the fetch stage and records every archive's digest. `results/corpus_actual.json` and `results/corpus_files.csv` are produced by the corpus build.

## Integrity model

- LogHub archives carry publisher md5 digests on Zenodo — always verified against them.
- Common Crawl publishes no per-archive digest. Those archives are verified against a sha256 **pinned on first fetch** (trust-on-first-use) and stored as a `<archive>.sha256` sidecar. Re-running the fetch stage re-checks the pin; a changed archive fails and is re-downloaded.
- `config/corpus_manifest.json` is the only place a source is declared. Add a source there, not in code.
- The liveness probe is bound by Common Crawl's index rate limit: pace requests at 12/s, cap concurrency per index object at 2, and treat an unreadable block as *unknown* (exclude the host) rather than absent.
- Tier assignment is in `config/corpus_manifest.json` under `liveness`: white = live in the newest vintage, grey = dormant but seen recently, dark = long abandoned. Do not assign tiers by age band — that would make the label a function of a feature the classifier already sees.

## Environment Notes

- Scripts are imported **flat** into containers as `/root/*.py`; `power_model.py` and `lab_config.py` must sit next to the scripts that import them.
- Inside containers the datastore is `/mnt/datastore`; `cleanup.sh` and `run_pipeline.sh` use that path. Do not reintroduce the older `/mnt/shared-datastore` path.
- CT203 has 512 MB RAM: the classifier caps each class at 3,000 files for training and tiers the full dark set in batches of 5,000.
- `fdupes` must be installed on CT201 or Group C degenerates into Group A.

## Reproduction

`bash scripts/run_pipeline.sh 20 5 15` from CT201, or `bash scripts/run_pipeline.sh 20 5 15 --fresh` to wipe and rebuild. Requires Proxmox VE with 4 LXC containers and outbound HTTPS from CT201 to `data.commoncrawl.org` and `zenodo.org`.
