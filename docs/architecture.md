# Architecture — Dark Data Laboratory (Hybrid v2)

Dark Data Laboratory (CSE407, v2) uses a **Hybrid Cloud-Train / On-Prem-Infer** architecture separating compute-intensive model training and ablation experiments on Kaggle from lightweight, hardware-instrumented inference and snapshot-isolated lifecycle-policy benchmarking on Proxmox VE.

```mermaid
flowchart LR
    subgraph Kaggle["Kaggle Cloud (Training & Ablations, ts < T_split)"]
        K1["kaggle/train_kaggle.py\n(CLI-reproducible)"] --> K2["km_train.py + features.py\n5-fold chrono CV, 3x3 ablations\nTree SHAP, CodeCarbon C_train"]
        K2 --> K3["model.onnx + artifact_meta.json\nbenchmark.json + test_manifest.parquet"]
    end

    K3 -->|"scripts/pull_kaggle_artifact.sh\n(SHA-256 verify)"| ART["models/artifact_meta.json"]

    subgraph Proxmox["Proxmox VE local-lvm (CT211-CT214; CT201 banfn-web untouched)"]
        CT211["CT211 ddl-storage\n192.168.0.211:8000\n/mnt/datastore (ts >= T_split)\nRQ3 P1-P5 + metrics_exporter"]
        CT212["CT212 ddl-monitor\n192.168.0.212:9090\nPrometheus scraper"]
        CT213["CT213 ddl-infer\n192.168.0.213\nkm_infer.py + model.onnx\nRO datastore copy"]
        CT214["CT214 ddl-cold\n192.168.0.214\n/mnt/cold-archive (R_c = 1)"]

        CT211 -->|"RO snapshot sync"| CT213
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
| `211` | `ddl-storage` | `192.168.0.211` | 1536 MB | 60 GB | Holds `/mnt/datastore` (`ts >= T_split`), raw Kaggle cache, `rq3_experiment.py`, and `metrics_exporter.py` (port `8000`). Snapshotted via `pre_rq3_clean`. |
| `212` | `ddl-monitor` | `192.168.0.212` | 1024 MB | 16 GB | Prometheus monitoring target (`config/prometheus.yml` scrapes `192.168.0.211:8000`). |
| `213` | `ddl-infer` | `192.168.0.213` | 3072 MB | 20 GB | Frozen-artifact `km_infer.py` (`onnxruntime`, zero retraining, no `lightgbm` needed at runtime). Reads `/mnt/datastore` with `chmod -R a-w`. |
| `214` | `ddl-cold` | `192.168.0.214` | 512 MB | 40 GB | Cold-archive destination `/mnt/cold-archive` (`R_c = 1`), cleared before each policy run. |

Production VMID `201` (`banfn-web`) is explicitly listed in `proxmox.forbidden_vmids` inside `config/experiment.yaml` and rejected by both `config.py` and orchestration scripts.

## Zero-Skew Package & Artifact Contract

- Single installable package (`src/dark_data_lab/`) installed identically on Kaggle (from private dataset `ahmedtashin/dark-data-lab-src-v2`) and on `CT211`/`CT213` (`/opt/dark-data-lab/.venv`).
- Both training (`km_train.py`) and inference (`km_infer.py`) call the exact same `features.py` extractor and `dataset_split.py` serializers.
- Model export uses pure **ONNX** (`model.onnx`) with numerical parity check (`onnx_max_proba_diff = 7.15e-7`), eliminating cross-version `pickle`/`sklearn` fragility (`sklearn 1.6.1` / Python `3.13.18` on Kaggle → `sklearn 1.9.1` / Python `3.11.2` on `CT213`).
- `models/artifact_meta.json` pins SHA-256 digests, library versions, `t_split_per_source`, `ref_ts_per_source`, and CodeCarbon $C_{\text{train}}$.

## Telemetry & Hardware Energy Instrumentation

- **Cloud training ($C_{\text{train}}$):** Measured on Kaggle via CodeCarbon `3.3.3` `EmissionsTracker` (`emissions_kg_co2`, `energy_kwh`, `duration_s`, region metadata).
- **On-prem inference & RQ3 ($C_{\text{infer}}$):** `EnergyMeter` prefers direct Intel RAPL (`/sys/class/powercap/intel-rapl/intel-rapl:0/energy_uj`, handling counter wrap-around) and falls back cleanly to `cpu_tdp_fallback` (`psutil` CPU time × `cpu_tdp_watts_per_core`) inside unprivileged LXC. Orchestration scripts additionally bracket `pct exec` invocations with root host-side Intel RAPL `package-0` readings (`intel_rapl_host_bracket`), preserving container isolation and `0400 root:root` permissions on sysfs.
