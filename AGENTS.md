# AGENTS.md

## Project Overview

Hybrid Cloud-Train / On-Prem-Infer dark-data laboratory (`CSE407`, v2.1) comparing storage-related carbon impact and data-loss safety of five lifecycle policies (`P1`–`P5`) across three real production datasets: **Enron Email**, **Zanbil Nginx Access Logs**, and **arXiv multi-version papers**.

- **Remote host:** Proxmox VE `gtax` (`192.168.0.136/24` on `vmbr0`, `local-lvm` thin storage).
- **Lab containers:** `CT211` (`ddl-storage`, `192.168.0.211`), `CT212` (`ddl-monitor`, `192.168.0.212`), `CT213` (`ddl-infer`, `192.168.0.213`), `CT214` (`ddl-cold`, `192.168.0.214`).
- **Host safety (non-negotiable):** `CT201` (`banfn-web`) is listed in `proxmox.forbidden_vmids`. Never touch, snapshot, rollback, start, stop, or reference `CT201`.

## Key Files

- `config/experiment.yaml` — single source of truth (IPs, paths, seeds, thresholds, calibrated power params, org profiles)
- `config/prometheus.yml` — `CT212` Prometheus scrape config targeting `CT211:8000`
- `pyproject.toml` — installable `src/dark_data_lab/` package (`[dev]` for pytest, `[train]` for Kaggle extras)
- `kaggle/` — CLI-reproducible Kaggle kernel (`kernel-metadata.json`, `train_kaggle.py`)
- `models/artifact_meta.json` — committed provenance (SHA-256, library versions, `T_split`, `ref_ts_per_source`, CodeCarbon $C_{\text{train}}$; `model.onnx` is gitignored)
- `src/dark_data_lab/` — `config.py`, `power_model.py`, `energy_meter.py`, `features.py`, `dataset_split.py`, `ingest_corpus.py`, `km_train.py`, `km_infer.py`, `rq3_experiment.py`, `multi_org_simulation.py`, `metrics_exporter.py`, `results_analysis.py`
- `scripts/` — `pull_kaggle_artifact.sh`, `download_test_sources.sh`, `provision_lxc.sh`, `run_pipeline.sh`
- `tests/` — `test_power_model.py`, `test_leakage.py` (and `test_rq3.py` added in Phase D)

## Non-Negotiable Rules

- **Zero hardcoding:** Read all IPs, paths, seeds, thresholds, and carbon constants from `config/experiment.yaml`.
- **Zero blobs in Git:** Never commit raw datasets, `/mnt/datastore`, `*.parquet`, `*.onnx`, `*.joblib`, `*.pkl`, or `.kaggle/`.
- **Zero train/test skew:** Both Kaggle `km_train.py` and `CT213` `km_infer.py` call the exact same `features.py` extractor and `dataset_split.py` serializers.
- **Zero oracle leakage:** Non-oracle policies (`P1`–`P4`) must never inspect `ground_truth_label` (only `P5_oracle` may).
- **Per-source epochs:** Always use `ref_ts_per_source` (never one global `max(created_ts)` across multi-era datasets).
- **All carbon terms active:** Report operational (active + idle + 8% backup), embodied, full cold-tier residual (`R_c = 1` on **all** migrated bytes), Kaggle CodeCarbon $C_{\text{train}}$, and on-prem Intel RAPL $C_{\text{infer}}$ + migration Joules.

## Verification

```bash
.venv/bin/pytest -v
```
