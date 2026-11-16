# System Architecture — Four-Container Proxmox Laboratory

This document describes the Proxmox VE-based infrastructure used to run the Dark Data Laboratory experiments, including the four LXC containers (CT201–CT204), their roles, network topology, shared storage, and data flow between components.

> **Migration note.** The corpus is now built from authentic sources (Common Crawl captures and LogHub production system logs) rather than generated content. The synthetic corpus generator was removed in migration phase 0; see README §13 for the phase status.

---

## 1. Host Platform

The laboratory runs on a **Proxmox VE** hypervisor host. Proxmox VE uses Linux containers (LXC) for lightweight virtualisation, providing near-native performance with isolated filesystems, network interfaces, and resource limits per container. The host is assumed to have at least 60 GB of free storage and 8 GB RAM allocated to the experiment environment.

The four containers communicate over a **private virtual bridge** (typically `vmbr0` on Proxmox), isolating experiment traffic from the host's external network while allowing inter-container communication. CT201 additionally needs outbound HTTPS access to `data.commoncrawl.org` and `zenodo.org` to stage the source archives.

---

## 2. Container Topology

```
┌──────────────────────────────────────────────────────────────────┐
│                         Proxmox VE Host                           │
│                                                                     │
│  ┌─────────────────────────────────────────────────────────────┐   │
│  │                     Private network (vmbr0)                   │   │
│  │                                                                     │
│  │  ┌──────────┐                                                │   │
│  │  │  CT201   │──┐                                             │   │
│  │  │  Storage  │  │                                             │   │
│  │  │  & Corpus │  │  Shared datastore (/mnt/datastore)          │   │
│  │  └──────────┘  ├─── /mnt/datastore (white/, grey/, dark/)    │   │
│  │                  │  /mnt/datastore/results/                   │   │
│  │  ┌──────────┐  │  /mnt/datastore/real-datasets/ (staged)     │   │
│  │  │  CT202   │──┤  :8000/metrics (Prometheus endpoint)         │   │
│  │  │ Monitor  │  │                                             │   │
│  │  │ Prometheus│──┤                                             │   │
│  │  │ + Grafana │──┘                                             │   │
│  │  └──────────┘  │                                             │   │
│  │                  │                                             │   │
│  │  ┌──────────┐  │                                             │   │
│  │  │  CT203   │──┤  Read access to /mnt/datastore               │   │
│  │  │  ML       │  │  Writes results to /mnt/datastore/results/  │   │
│  │  │  Classify │  │                                             │   │
│  │  └──────────┘  │                                             │   │
│  │                  │                                             │   │
│  │  ┌──────────┐  │                                             │   │
│  │  │  CT204   │──┤  /mnt/cold-archive/ (destination)            │   │
│  │  │  Cold     │  │  Receives migrated files from Group B      │   │
│  │  │  Archive │  │                                             │   │
│  │  └──────────┘  │                                             │   │
│  │                                                                     │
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

## 3. CT201 — Storage & Corpus Node

### Role

CT201 serves as the **primary data plane node**. It hosts the experiment datastore, stages and builds the authentic corpus, runs the Prometheus metrics exporter, and runs the RQ3 lifecycle-policy experiment. It is the container with the most operational responsibilities.

### Key Paths

| Path | Purpose |
|------|---------|
| `/mnt/datastore` | Root of the experiment datastore |
| `/mnt/datastore/white` | White-data files (live assets) |
| `/mnt/datastore/grey` | Grey-data files (intermittently refreshed assets) |
| `/mnt/datastore/dark` | Dark-data files (abandoned assets) |
| `/mnt/datastore/results` | Experiment output files (classification, timeline, summary) |
| `/mnt/datastore/real-datasets` | Staged source archives, checksum-verified before use |
| `/mnt/cold-archive` | Cold archive target for Group B migrations |

### Scripts Executed on CT201

| Script | Purpose | Run When |
|--------|---------|----------|
| `fetch_datasets.py` | Download and verify the source archives named in `config/corpus_manifest.json` | Pipeline stage 3 |
| `build_corpus.py` | Apply the liveness rule, extract captures, write the corpus | Pipeline stage 4 |
| `dark_data_exporter.py` | Prometheus metrics server on `:8000` | Pipeline stage 5 |
| `rq3_experiment.py` | Three-group lifecycle-policy experiment | Pipeline stage 7 |
| `results_analysis.py` | Consolidated results display | Pipeline stage 9 |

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
- Python packages: `numpy`, `pandas`, `scikit-learn`, `scipy`

### Single-Script Responsibility

CT203 runs only one script: `km_classifier.py`. The classifier reads the full corpus, extracts TF-IDF and metadata features, splits the data into stratified train/validation/test sets, cross-validates on train+validation, trains the final model, scores the held-out test set, and writes all output artifacts to the shared `results/` directory.

### Output Files Written to CT201's Datastore

| File | Consumer |
|------|----------|
| `classification_results.json` | RQ3 (`rq3_experiment.py`) loads this to identify high-confidence ROT files for Group B |
| `classification_meta.json` | RQ2 results display; `results_analysis.py` |
| `rot_high_conf.txt` | `rq3_experiment.py` loads this for Group B's ML ROT deletion |
| `rot_uncertain.txt` | Reference for uncertain ROT files |
| `salvageable_files.txt` | Reference for recoverable files |
| `rot_files.txt` | Union of high-confidence and uncertain ROT |

---

## 6. CT204 — Cold Archive Node

### Role

CT204 provides **cold storage** for the archival tier used in the Group B strategy of RQ3. Files that survive the MER (Machine-Enhanced Reduction) deletion step but exceed the cold-migration age threshold (3 years) are moved here.

### Interaction Pattern

CT204 is a passive target — it does not run any experiment scripts. The only interaction is:
- `shutil.move()` from CT201's `/mnt/datastore/dark/` to `/mnt/cold-archive/` on CT204 (performed by `rq3_experiment.py`)
- The Prometheus exporter on CT201 tracks the cold archive's size and file count as a separate category (`cold`)

Because the archive is a shared, persistent path, `rq3_experiment.py` reports the cold-archive figure as a **run-scoped delta** (bytes migrated by this run) and separately records the absolute on-disk total. A leftover archive from an earlier run can therefore never be mistaken for the current run's result.

### Storage Considerations

CT204 requires sufficient capacity to host the migrated files. `cleanup.sh` clears it on reset.

---

## 7. Shared Datastore Layout

The datastore at `/mnt/datastore` on CT201 is the central data locus for the entire experiment. All containers with access to this datastore share the same filesystem view.

```
/mnt/datastore/
├── white/                    # Live assets — re-captured in ≥3 crawls
├── grey/                     # Semi-active assets — captured intermittently
├── dark/                     # Abandoned assets — captured once, never re-crawled
├── real-datasets/            # Staged, checksum-verified source archives
│   └── (Common Crawl WARC segments, LogHub log archives)
├── results/                  # Experiment output directory
│   ├── corpus_actual.json
│   ├── classification_results.json  (gitignored, large)
│   ├── classification_meta.json
│   ├── rot_high_conf.txt
│   ├── rot_uncertain.txt
│   ├── salvageable_files.txt
│   ├── rot_files.txt
│   ├── rq3_summary.json
│   ├── rq3_timeline.csv
│   └── multi_org_simulation.json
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
- **One exception**: CT201 requires outbound HTTPS to `data.commoncrawl.org` and `zenodo.org` for the dataset fetch stage

### Key Network Services

| Service | Container | Endpoint | Consumer |
|---------|----------|----------|----------|
| Prometheus exporter | CT201 | `:8000/metrics` | CT202 (Prometheus) |
| Grafana dashboard | CT202 | `:3000` | Human operator (external, if bridged) |
| Container management | Proxmox host | `:8006` | Administrator (external) |
| Common Crawl data | CT201 (outbound) | `data.commoncrawl.org` | Dataset fetch stage |
| Zenodo (LogHub) | CT201 (outbound) | `zenodo.org` | Dataset fetch stage |

### Hardcoded Addresses

The pipeline script and exporter reference the address `192.168.0.202` for the Grafana dashboard. This address is deployment-specific and should be updated to match the actual Proxmox host IP in any production or shared deployment.

---

## 9. Data Flow Trace

The following trace follows a single archived web capture through the experiment pipeline:

```
[Fetch]
  fetch_datasets.py ──downloads──> /mnt/datastore/real-datasets/
      (Common Crawl WARC segments, LogHub log archives)
      ──verifies──> checksum against config/corpus_manifest.json

[Build]
  build_corpus.py ──reads──> /mnt/datastore/real-datasets/ + Common Crawl index
      (assigns tier by archival liveness: live / intermittent / abandoned)
      ──writes──> /mnt/datastore/dark/old_00001.html
          (mtime = the real capture timestamp from the crawl index)

[Monitoring]
  dark_data_exporter.py ──reads──> du -sb /mnt/datastore/dark/
      ──publishes──> darkdata_storage_bytes{category="dark"} on :8000/metrics
  Prometheus on CT202 ──scrapes──> :8000/metrics every 15 s
      ──stores──> time-series database
  Grafana on CT202 ──queries──> Prometheus ──renders──> dashboard

[Classification (CT203)]
  km_classifier.py ──reads──> /mnt/datastore/dark/old_00001.html
      (TF-IDF: 4 KB sample + metadata features)
      (Random Forest predicts: dark, prob=0.91)
  ──writes──> /mnt/datastore/results/classification_results.json
  ──writes──> /mnt/datastore/results/rot_high_conf.txt

[Lifecycle (RQ3, CT201)]
  rq3_experiment.py ──reads──> /mnt/datastore/results/rot_high_conf.txt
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

These snapshots provide a rollback point before any destructive operations (Group C deletions, Group B deletions, Group B migrations). `scripts/cleanup.sh` automates the reset workflow:

1. Remove stale `pre_experiment` snapshots from CT201 and CT203
2. Stop the exporter (and, with `--full`, the monitoring stack)
3. Clear `/mnt/datastore/{white,grey,dark,results}`
4. Clear the staged source archives in `/mnt/datastore/real-datasets/`
5. Clear `/mnt/cold-archive`
6. Clear runtime logs (and, with `--full`, the Prometheus TSDB)

Because the corpus builder is idempotent — it wipes and rebuilds from the manifest — a fresh run can also be started with `run_pipeline.sh 20 5 15 --fresh`, without a snapshot restore.
