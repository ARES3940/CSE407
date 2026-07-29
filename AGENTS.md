# AGENTS.md

## Project Overview

Proxmox-based dark-data laboratory (CSE407) comparing storage-related carbon impact of dark-data reduction strategies using four LXC containers.

## Key Files

- `scripts/run_pipeline.sh` — orchestrates the full experiment (7 stages)
- `scripts/generate_data.py` — synthesises 25 GB corpus (seed 42) with white/grey/dark categories
- `scripts/km_classifier.py` — RQ2: Random Forest + confidence tiering (seed 7)
- `scripts/rq3_experiment.py` — RQ3: three-group lifecycle comparison (A/B/C)
- `scripts/results_analysis.py` — consolidated results printer
- `scripts/dark_data_exporter.py` — Prometheus metrics server (port 8000)

## Key Numbers

- Corpus: 25 GB (White 5.0 GB / Grey 6.5 GB / Dark 13.5 GB)
- CV accuracy: 93.90%, CV macro F1: 93.55%
- Carbon proxy: PUE=1.58, ε=0.00065 kWh/GB/hr, C=0.596 kg CO₂/kWh
- Group A CO2: 55.2770 kg/yr | Group C: 55.6548 kg/yr | Group B: 71.7206 kg/yr
- Group B improvement over A: 29.7%

## Results

`results/` contains `classification_meta.json`, `rq3_summary.json`, `rq3_timeline.csv`. Large files (classification_results.json, rot files) are gitignored.

## Reproduction

`bash scripts/run_pipeline.sh 25 5 15` from CT201. Requires Proxmox VE with 4 LXC containers.