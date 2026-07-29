# System Architecture — Four-Container Proxmox Laboratory

This document describes the Proxmox VE-based infrastructure used to run the Dark Data Laboratory experiments, including the four LXC containers (CT201–CT204), their roles, network topology, shared storage, and data flow between components.

---

## 1. Host Platform

The laboratory runs on a **Proxmox VE** hypervisor host. Proxmox VE uses Linux containers (LXC) for lightweight virtualisation, providing near-native performance with isolated filesystems, network interfaces, and resource limits per container. The host is assumed to have at least 50 GB of free storage and 8 GB RAM allocated to the experiment environment.

The four containers communicate over a **private virtual bridge** (typically `vmbr0` on Proxmox), isolating experiment traffic from the host's external network while allowing inter-container communication.

---

## 2. Container Topology

```
┌──────────────────────────────────────────────────────────────────┐
│                         Proxmox VE Host                           │
│                                                                     │
│  ┌─────────────────────────────────────────────────────────────┐   │
│  │                     Private network (vmbr0)                   │   │
│  │                                                                 │   │
│  │  ┌──────────┐                                                │   │
│  │  │  CT201   │──┐                                             │   │
│  │  │  Storage  │  │                                             │   │
│  │  │  & Gen    │  │  Shared datastore (/mnt/datastore)          │   │
│  │  └──────────┘  ├─── /mnt/datastore (white/, grey/, dark/)    │   │
│  │                  │  /mnt/datastore/results/                   │   │
│  │  ┌──────────┐  │  /mnt/cold-archive/                          │   │
│  │  │  CT202   │──┤  :8000/metrics (Prometheus endpoint)         │   │
│  │  │  Monitor  │  │                                             │   │
│  │  │  Prometheus│──┤                                             │   │
│  │  │  + Grafana │──┘                                             │   │
│  │  └──────────┘  │  Dashboard: http://192.168.0.202:3000        │   │
│  │                  │                                             │   │
│  │  ┌──────────┐  │                                             │   │
│  │  │  CT203   │──┤  Read access to /mnt/datastore               │   │
│  │  │  ML       │  │  Writes results to /mnt/datastore/results/  │   │
│  │  │  Classify  │  │                                             │   │
│  │  └──────────┘  │  Runs km_classifier.py                       │   │
│  │                  │                                             │   │
│  │  ┌──────────┐  │                                             │   │
│  │  │  CT204   │──┤  /mnt/cold-archive/ (destination)            │   │
│  │  │  Cold     │  │  Receives migrated files from Group B      │   │
│  │  │  Archive   │  │                                             │   │
│  │  └──────────┘  │                                             │   │
│  │                  │                                             │   │
│  └─────────────────────────────────────────────────────────────┘   │
│                                                                     │
│  ┌─────────────────────────────────────────────────────────────┐   │
│  │  External (optional)                                          │   │
│  │  Grafana dashboard: http://192.168.0.202:3000               │   │
│  │  Prometheus exporter: http://<CT201-IP>:8000/metrics        │   │
│  └─────────────────────────────────────────────────────────────┘   │
└──────────────────────────────────────────────────────────────────┘
```

---

## 3. CT201 — Storage & Generation Node

### Role

CT201 serves as the **primary data plane node**. It hosts the experiment datastore, runs the synthetic corpus generator, the Prometheus metrics exporter, and the RQ3 lifecycle-policy experiment. It is the container with the most operational responsibilities.

### Key Paths

| Path | Purpose |
|------|---------|
| `/mnt/datastore` | Root of the experiment datastore |
| `/mnt/datastore/white` | White-data files (active business records) |
| `/mnt/datastore/grey` | Grey-data files (semi-active records) |
| `/mnt/datastore/dark` | Dark-data files (ROT/inactive) |
| `/mnt/datastore/results` | Experiment output files (classification, timeline, summary) |
| `/mnt/cold-archive` | Cold archive target for Group B migrations |

### Scripts Executed on CT201

| Script | Purpose | Run When |
|--------|---------|----------|
| `generate_data.py` | Synthesise 25 GB corpus | Pipeline stage 3 |
| `dark_data_exporter.py` | Prometheus metrics server on `:8000` | Pipeline stage 4 |
| `rq3_experiment.py` | Three-group lifecycle-policy experiment | Pipeline stage 6 |
| `results_analysis.py` | Consolidated results display | Pipeline stage 7 |

---

## 4. CT202 — Monitoring Node

### Role

CT202 runs the **observability stack** (Prometheus + Grafana) that provides real-time visibility into storage metrics and carbon estimates during the experiment.

### How It Works

1. The Prometheus exporter on CT201 exposes metrics at `http://<CT201-IP>:8000/metrics`
2. Prometheus on CT202 scrapes this endpoint at its configured interval (typically every 15 seconds)
3. Grafana on CT202 visualises the scraped metrics through dashboards

### Metrics Scraped

- `darkdata_storage_bytes{category}` — bytes used by each category (white, grey, dark, cold)
- `darkdata_file_count{category}` — file count per category
- `darkdata_cf_penalty_kg_co2` — current carbon penalty (kg CO₂/hr)
- `darkdata_total_gb` — total active storage in GB
- `darkdata_dark_percentage` — dark data as a percentage of active storage
- `darkdata_cf_annual_kg_co2` — annualised carbon penalty

### Dashboard

The Grafana dashboard is accessible at `http://192.168.0.202:3000` (IP is environment-specific; the actual address depends on the Proxmox host's network configuration).

---

## 5. CT203 — ML Classification Node

### Role

CT203 performs the **machine-learning classification** for RQ2. It reads the corpus from the shared datastore on CT201 and produces classification results and confidence-tier files that are written back to the datastore for consumption by the RQ3 experiment on CT201.

### Key Dependencies

- **Read access** to `/mnt/datastore/white/`, `/mnt/datastore/grey/`, `/mnt/datastore/dark/`
- **Write access** to `/mnt/datastore/results/` (shared with CT201)
- Python packages: `numpy`, `pandas`, `scikit-learn`, `scipy`, `faker`

### Single-Script Responsibility

CT203 runs only one script: `km_classifier.py`. The classifier reads the full corpus, extracts TF-IDF and metadata features, performs 5-fold cross-validation, trains a final model, and writes all output artifacts to the shared `results/` directory.

### Output Files Written to CT201's Datastore

| File | Consumer |
|------|----------|
| `classification_results.json` | RQ3 (`rq3_experiment.py`) loads this to identify high-confidence ROT files for Group B |
| `classification_meta.json` | RQ2 results display; `results_analysis.py` |
| `rot_high_conf.txt` | `rq3_experiment.py` loads this for Group B's ML ROT deletion |
| `rot_uncertain.txt` | Reference for uncertain ROT files |
| `salvageable_files.txt` | Reference for rescueable files |
| `rot_files.txt` | Union of high-confidence and uncertain ROT |

---

## 6. CT204 — Cold Archive Node

### Role

CT204 provides **cold storage** for the archival tier used in the Group B strategy of RQ3. Files that survive the MER (Machine-Enhanced Reduction) deletion step but exceed the cold-migration age threshold (3 years) are moved here.

### Interaction Pattern

CT204 is a passive target — it does not run any experiment scripts. The only interaction is:
- `shutil.move()` from CT201's `/mnt/datastore/dark/` to `/mnt/cold-archive/` on CT204 (performed by `rq3_experiment.py`)
- The Prometheus exporter on CT201 tracks the cold archive's size and file count as a separate category (`cold`)

### Storage Considerations

- CT204 requires sufficient capacity to host the migrated files (the full corpus minus files deleted by Groups A, B, and C)
- In the experimental run, the cold archive received approximately 1.22 GB (318 files) from Group B

---

## 7. Shared Datastore Layout

The datastore at `/mnt/datastore` on CT201 is the central data locus for the entire experiment. All containers with access to this datastore share the same filesystem view.

```
/mnt/datastore/
├── white/                    # White-data files (1,332 files, ~5.0 GB)
│   ├── sales_XXXXX.csv
│   └── access_XXXXX.log
├── grey/                     # Grey-data files (1,874 files, ~6.5 GB)
│   ├── app_log_XXXXX.log
│   └── export_XXXXX.csv
├── dark/                     # Dark-data files (2,220 files, ~13.5 GB)
│   ├── old_backup_XXXXX.bak
│   ├── tmp_junk_XXXXX.tmp
│   ├── forgotten_XXXXX.csv
│   └── dup_XXXXX_<white_csv>.csv   # Duplicates of white CSVs
├── results/                  # Experiment output directory
│   ├── classification_results.json  (gitignored, large)
│   ├── classification_meta.json
│   ├── rot_high_conf.txt
│   ├── rot_uncertain.txt
│   ├── salvageable_files.txt
│   ├── rot_files.txt
│   ├── rq3_summary.json
│   └── rq3_timeline.csv
└── /mnt/cold-archive/        # Mounted on CT201, targets CT204
    └── (files migrated by Group B)
```

---

## 8. Network Architecture

### Container Networking

All four containers connect to a single private bridge network (`vmbr0` or equivalent). The network provides:

- **Inter-container DNS/IP resolution**: Containers can reach each other by IP address
- **No external access**: The private network is not routed to the wider internet by default
- **Isolation**: The experiment network is separate from management and external networks

### Key Network Services

| Service | Container | Endpoint | Consumer |
|---------|-----------|----------|----------|
| Prometheus exporter | CT201 | `:8000/metrics` | CT202 (Prometheus) |
| Grafana dashboard | CT202 | `:3000` | Human operator (external, if bridged) |
| Container management | Proxmox host | `:8006` | Administrator (external) |

### Hardcoded Addresses

The pipeline script and exporter reference the address `192.168.0.202` for the Grafana dashboard. This address is deployment-specific and should be updated to match the actual Proxmox host IP in any production or shared deployment.

---

## 9. Data Flow Trace

The following trace follows a single white CSV file through the experiment pipeline:

```
[Generation]
  generate_data.py ──writes──> /mnt/datastore/white/sales_00001.csv
      (Faker generates content, random size 2–8 MB, mtime 2023–2025)

[Monitoring]
  dark_data_exporter.py ──reads──> du -sb /mnt/datastore/white/
      ──publishes──> darkdata_storage_bytes{category="white"} on :8000/metrics
  Prometheus on CT202 ──scrapes──> :8000/metrics every 15 s
      ──stores──> time-series database
  Grafana on CT202 ──queries──> Prometheus ──renders──> dashboard

[Classification (CT203)]
  km_classifier.py ──reads──> /mnt/datastore/white/sales_00001.csv
      (TF-IDF: 4 KB sample + metadata features)
      (Random Forest predicts: white, prob=0.95)
  ──writes──> /mnt/datastore/results/classification_results.json

[Lifecycle (RQ3, CT201)]
  rq3_experiment.py ──reads──> /mnt/datastore/results/classification_results.json
      (loads high_conf_rot set for Group B)
  ──reads──> /mnt/datastore/dark/ (all groups)
      Group A: computes simulated 5-year cutoff (dry-run, no writes)
      Group C: deletes aged files, runs fdupes (real writes on /mnt/datastore/dark/)
      Group B: (operates on Group C survivors)
        ──deletes──> high-confidence ROT files from /mnt/datastore/dark/
        ──moves──> aged non-ROT files to /mnt/cold-archive/ (CT204)
  ──writes──> /mnt/datastore/results/rq3_summary.json
  ──writes──> /mnt/datastore/results/rq3_timeline.csv

[Consolidation]
  results_analysis.py ──reads──> classification_meta.json + rq3_summary.json
      ──prints──> formatted summary to stdout
```

---

## 10. Snapshot and Rollback Strategy

At the beginning of each pipeline run, `run_pipeline.sh` creates Proxmox snapshots of CT201 and CT203:

```bash
pct snapshot $CT_STORAGE pre_experiment --description "Before ${CORPUS_GB}GB run $(date +%Y-%m-%d)"
pct snapshot $CT_ML pre_experiment --description "Before ${CORPUS_GB}GB run $(date +%Y-%m-%d)"
```

These snapshots provide a rollback point before any destructive operations (Group C deletions, Group B deletions, Group B migrations). A cleanup/reset script is referenced in the pipeline output (lines 99–101 of `run_pipeline.sh`) but does not yet exist in the repository. Implementing `cleanup.sh` with `--full` support would automate the reset workflow:

1. Restore CT201 and CT203 from `pre_experiment` snapshots
2. Delete all files from `/mnt/datastore/white/`, `/mnt/datastore/grey/`, `/mnt/datastore/dark/`
3. Delete `/mnt/datastore/results/*`
4. Delete `/mnt/cold-archive/*`
5. Restart containers as needed