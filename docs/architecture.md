# Architecture — Dark Data Laboratory (Hybrid v2.1)

Dark Data Laboratory (CSE407, v2.1) uses a **Hybrid Cloud-Train / On-Prem-Infer** architecture separating compute-intensive model training, SVD fitting, Platt calibration, and ablation experiments on Kaggle from lightweight, hardware-instrumented inference and snapshot-isolated lifecycle-policy benchmarking on Proxmox VE.

```mermaid
flowchart LR
    subgraph Kaggle["Kaggle Cloud (Training & Ablations, ts < T_split)"]
        K1["kaggle/train_kaggle.py\n(CLI-reproducible)"] --> K2["km_train.py + features.py\n5-fold chrono CV, TF-IDF->SVD(32)\nOOF logit-Platt, Tree SHAP, CodeCarbon"]
        K2 --> K3["model.onnx + 4 JSON companions\nartifact_meta.json + test_manifest.parquet"]
    end

    K3 -->|"scripts/pull_kaggle_artifact.sh\n(SHA-256 + git_commit verify)"| ART["models/artifact_meta.json"]

    subgraph Proxmox["Proxmox VE local-lvm (CT211-CT214; CT201 banfn-web untouched)"]
        CT211["CT211 ddl-storage\n192.168.0.211:8000\n/mnt/datastore (10.01 GB, ts >= T_split)\nRQ3 P1-P5 + metrics_exporter"]
        CT212["CT212 ddl-monitor\n192.168.0.212:9090\nPrometheus scraper"]
        CT213["CT213 ddl-infer\n192.168.0.213\nkm_infer.py + model.onnx\nRO datastore copy"]
        CT214["CT214 ddl-cold\n192.168.0.214\n/mnt/cold-archive (R_c = 1)"]

        CT211 -->|"RO datastore sync"| CT213
        CT211 -->|"GET /metrics"| CT212
        CT211 -->|"cold migration"| CT214
        ART --> CT213
        CT213 -->|"classification_results.parquet"| CT211
    end

    RAPL["Host Intel RAPL\npackage-0 energy_uj\n(0400 root:root)"] -.->|"host bracket"| CT213
    RAPL -.->|"host bracket"| CT211
    CT211 --> OUT["results_analysis.py\n3 .tex tables + 4 .pdf figures"]
```

## Proxmox Container Topology (`local-lvm`, `vmbr0`, `debian-12`, unprivileged)

| VMID | Hostname | IP | RAM | Disk (thin) | Role |
|---:|---|---|---:|---:|---|
| `211` | `ddl-storage` | `192.168.0.211` | 1536 MB cfg / 3072 MB live* | 60 GB | Holds `/mnt/datastore` (`10.0109 GB`, `ts >= T_split`), raw Kaggle cache, `rq3_experiment.py`, and `metrics_exporter.py` (port `8000`). Snapshotted via `pre_rq3_clean`. |
| `212` | `ddl-monitor` | `192.168.0.212` | 1024 MB | 16 GB | Prometheus monitoring target (`config/prometheus.yml` scrapes `192.168.0.211:8000`). |
| `213` | `ddl-infer` | `192.168.0.213` | 3072 MB | 20 GB | Frozen-artifact `km_infer.py` (`onnxruntime`, zero retraining, no `lightgbm` needed at runtime). Reads `/mnt/datastore` copy (`10.0109 GB`). |
| `214` | `ddl-cold` | `192.168.0.214` | 512 MB | 40 GB | Cold-archive destination `/mnt/cold-archive` (`R_c = 1`), cleared before each policy run and populated with the final seed's `P4` cold tier (`6.8 GB`) prior to `P5_oracle`'s clean reset. |

*\*`CT211` was bumped live from `1536 MB` to `3072 MB` RAM (`1024 MB` swap) during Phase E prior to fixing the PDF `Future._result` leak (`c351774`); `config/experiment.yaml` was kept unchanged so `config_hash` matches Kaggle v5 `artifact_meta.json` bit-for-bit (`5fa805c0bc1cd...`). After `c351774`, peak `CT211` ingest RAM stayed flat at `~380 MB`.*

Production VMID `201` (`banfn-web`) is explicitly listed in `proxmox.forbidden_vmids` inside `config/experiment.yaml` and rejected by both `config.py` and orchestration scripts.

## Zero-Skew Package & Artifact Contract

- Single installable package (`src/dark_data_lab/`) installed identically on Kaggle (from private dataset `ahmedtashin/dark-data-lab-src-v2` with stamped `git_commit.txt`) and on `CT211`/`CT213` (`/opt/dark-data-lab/.venv`).
- Both training (`km_train.py`) and inference (`km_infer.py`) call the exact same `features.py` functions (`extract_text_from_*`, `transform_tfidf_from_json`, `apply_svd_from_json`, `apply_platt_calibration`) and `dataset_split.py` serializers.
- Model export uses pure **ONNX** (`model.onnx`, `1.7 MB`, `onnx_max_proba_diff = 1.788e-07`) plus pure-JSON companion artifacts (`vectorizer_vocab.json`, `svd_params.json`, `scaler_params.json`, `calibration_params.json`), eliminating cross-version `pickle`/`sklearn` fragility (`sklearn 1.6.1` / Python `3.13.18` on Kaggle → `sklearn 1.9.1` / Python `3.11.2` on `CT213`).
- `models/artifact_meta.json` pins all 5 SHA-256 digests, library versions, `git_commit` (`312ffb6`), `t_split_per_source`, `ref_ts_per_source`, `chosen_theta_high` (`0.70`), `chosen_theta_mid` (`0.60`), full validation Pareto sweep, and CodeCarbon $C_{\text{train}}$.

## Telemetry & Hardware Energy Instrumentation

- **Cloud training ($C_{\text{train}}$):** Measured on Kaggle via CodeCarbon `3.3.3` `EmissionsTracker` (`0.003972 kg CO₂`, `0.006272 kWh`, `143.47 s`, `TWN / taipei city`).
- **On-prem inference & RQ3 ($C_{\text{infer}}$):** `EnergyMeter` prefers direct Intel RAPL (`/sys/class/powercap/intel-rapl/intel-rapl:0/energy_uj`, handling counter wrap-around) and falls back cleanly to `cpu_tdp_fallback` (`psutil` CPU time × `cpu_tdp_watts_per_core`) inside unprivileged LXC. `scripts/run_pipeline.sh` additionally brackets both `CT213` `km_infer.py` and `CT211` `rq3_experiment.py` `pct exec` calls with root host-side Intel RAPL `package-0` readings (`intel_rapl_host_bracket`), preserving `0400 root:root` permissions on sysfs.
- **Prometheus exporter (`CT212` → `CT211:8000`):** Verified live after pipeline completion, exposing exact `ddl_tier_bytes{tier="white|grey|dark|cold"}`, `ddl_migration_throughput_mb_s`, `ddl_energy_joules_last_run`, `ddl_net_co2_saved_kg_yr`, and `ddl_policy_phase_active`.
