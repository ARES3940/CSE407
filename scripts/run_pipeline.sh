#!/usr/bin/env bash
# Proxmox snapshot-isolated RQ3 orchestrator for CT211-CT214 (reads config/experiment.yaml).
# Hard guardrail: refuses to touch any VMID in proxmox.forbidden_vmids (e.g., CT201 banfn-web).
set -euo pipefail

CONFIG_PATH="config/experiment.yaml"
MODE="quick"
SAMPLE_FRACTION="0.80"
FORCE_INGEST="0"
RESUME_INGEST="0"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --config) CONFIG_PATH="$2"; shift 2 ;;
    --mode) MODE="$2"; shift 2 ;;
    --sample-fraction) SAMPLE_FRACTION="$2"; shift 2 ;;
    --force-ingest) FORCE_INGEST="1"; shift ;;
    --resume) RESUME_INGEST="1"; shift ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done

PY=".venv/bin/python"
[[ -x "$PY" ]] || PY="python3"
CLEAN_ENV="env -i PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin HOME=/root TMPDIR=/tmp LC_ALL=C"

read -r CT_STORAGE CT_MONITOR CT_INFER CT_COLD SNAP_NAME DATASTORE COLD_DIR RESULTS_DIR SEEDS_CSV EXPORTER_PORT STORAGE_IP < <("$PY" - "$CONFIG_PATH" <<'PY'
import sys
from dark_data_lab.config import load_config
cfg = load_config(sys.argv[1])
px = cfg.proxmox
for c in px.containers.values():
    if c.vmid in px.forbidden_vmids:
        raise SystemExit(f"FATAL: forbidden VMID {c.vmid}")
s = px.containers["storage"]
m = px.containers["monitor"]
i = px.containers["infer"]
co = px.containers["cold"]
print(
    s.vmid, m.vmid, i.vmid, co.vmid,
    px.snapshot_name,
    cfg.paths.datastore_dir,
    cfg.paths.cold_archive_dir,
    cfg.paths.results_dir,
    ",".join(str(x) for x in cfg.experiment.seeds),
    s.exporter_port or 8000,
    s.ip,
)
PY
)

echo "=================================================================="
echo "  Dark Data Lab v2 — Snapshot-Isolated Pipeline (mode=$MODE)"
echo "  CT_STORAGE=$CT_STORAGE CT_MONITOR=$CT_MONITOR CT_INFER=$CT_INFER CT_COLD=$CT_COLD"
echo "  Seeds: $SEEDS_CSV | Snapshot: $SNAP_NAME | Sample frac: $SAMPLE_FRACTION"
echo "=================================================================="

# 1. Verify lab containers are running and cold archive directory exists.
for ct in "$CT_STORAGE" "$CT_MONITOR" "$CT_INFER" "$CT_COLD"; do
  st=$(pct status "$ct" | awk '{print $2}')
  if [[ "$st" != "running" ]]; then
    echo "Starting CT$ct..."
    pct start "$ct"
    sleep 3
  fi
done
pct exec "$CT_COLD" -- mkdir -p "$COLD_DIR"

# 2. Sync latest code, configs, fresh frozen model bundle, and split manifests to CT211 and CT213.
tar --exclude='.git' --exclude='.venv' --exclude='data' --exclude='__pycache__' --exclude='.pytest_cache' \
  -cf - pyproject.toml LICENSE config src scripts models \
  | tee >(pct exec "$CT_STORAGE" -- tar -C /opt/dark-data-lab -xf -) \
  | pct exec "$CT_INFER" -- tar -C /opt/dark-data-lab -xf - >/dev/null
pct exec "$CT_STORAGE" -- mkdir -p /opt/dark-data-lab/results
pct exec "$CT_INFER" -- mkdir -p /opt/dark-data-lab/results
for f in test_manifest.parquet test_locators.parquet split_meta.json; do
  if [[ -f "$RESULTS_DIR/$f" ]]; then
    cat "$RESULTS_DIR/$f" | pct exec "$CT_STORAGE" -- bash -c "cat > /opt/dark-data-lab/results/$f"
  fi
done

# 3. Verify datastore exists (re-materialize when missing or --force-ingest set).
if [[ "$FORCE_INGEST" == "1" ]] || ! pct exec "$CT_STORAGE" -- test -f "$DATASTORE/manifest.parquet"; then
  rm -f "$RESULTS_DIR/classification_results.parquet" "$RESULTS_DIR/inference_metrics.json"
  if [[ "$MODE" == "full" ]]; then
    echo "Materializing FULL held-out corpus on CT$CT_STORAGE (resume=$RESUME_INGEST)..."
    EXTRA_FLAG=""
    [[ "$RESUME_INGEST" == "1" ]] && EXTRA_FLAG="--no-clean"
    pct exec "$CT_STORAGE" -- $CLEAN_ENV bash -c "cd /opt/dark-data-lab && /opt/dark-data-lab/.venv/bin/python -m dark_data_lab.ingest_corpus --config config/experiment.yaml --raw-dir /opt/dark-data-lab/raw-datasets --datastore $DATASTORE --results-dir /opt/dark-data-lab/results $EXTRA_FLAG"
  else
    echo "Materializing QUICK (1 GB) held-out corpus on CT$CT_STORAGE..."
    pct exec "$CT_STORAGE" -- $CLEAN_ENV bash -c "cd /opt/dark-data-lab && /opt/dark-data-lab/.venv/bin/python -m dark_data_lab.ingest_corpus --config config/experiment.yaml --raw-dir /opt/dark-data-lab/raw-datasets --datastore $DATASTORE --results-dir /opt/dark-data-lab/results --dry-run-small 1"
  fi
  pct exec "$CT_STORAGE" -- cat /opt/dark-data-lab/results/heldout_corpus_summary.json > "$RESULTS_DIR/heldout_corpus_summary.json"
  "$PY" - "$RESULTS_DIR/heldout_corpus_summary.json" "$CONFIG_PATH" <<'PY'
import json, sys
from pathlib import Path
from dark_data_lab.config import build_repro_metadata, load_config
p = Path(sys.argv[1])
cfg = load_config(sys.argv[2])
d = json.loads(p.read_text(encoding="utf-8"))
d["repro_metadata"] = build_repro_metadata(cfg)
p.write_text(json.dumps(d, indent=2), encoding="utf-8")
PY
  echo "Syncing held-out datastore (RO copy) from CT$CT_STORAGE to CT$CT_INFER for frozen inference..."
  pct exec "$CT_INFER" -- bash -c "rm -rf $DATASTORE && mkdir -p $DATASTORE"
  pct exec "$CT_STORAGE" -- tar -C "$DATASTORE" -cf - . | pct exec "$CT_INFER" -- tar -C "$DATASTORE" -xf -
fi

# 4. Run frozen-artifact inference on CT213 with host Intel RAPL bracketing when missing.
RAPL_FILE="/sys/class/powercap/intel-rapl/intel-rapl:0/energy_uj"
MAX_FILE="/sys/class/powercap/intel-rapl/intel-rapl:0/max_energy_range_uj"
if [[ ! -f "$RESULTS_DIR/classification_results.parquet" || ! -f "$RESULTS_DIR/inference_metrics.json" ]]; then
  echo "Running frozen-artifact inference on CT$CT_INFER (with host Intel RAPL bracket)..."
  ISTART_UJ=""
  IMAX_UJ=""
  if [[ -r "$RAPL_FILE" && -r "$MAX_FILE" ]]; then
    ISTART_UJ=$(cat "$RAPL_FILE")
    IMAX_UJ=$(cat "$MAX_FILE")
  fi
  pct exec "$CT_INFER" -- $CLEAN_ENV bash -c "cd /opt/dark-data-lab && /opt/dark-data-lab/.venv/bin/python -m dark_data_lab.km_infer --config config/experiment.yaml --datastore $DATASTORE --models-dir /opt/dark-data-lab/models --results-dir /opt/dark-data-lab/results"
  IEND_UJ=""
  if [[ -n "$ISTART_UJ" && -r "$RAPL_FILE" ]]; then
    IEND_UJ=$(cat "$RAPL_FILE")
  fi
  pct exec "$CT_INFER" -- cat /opt/dark-data-lab/results/classification_results.parquet > "$RESULTS_DIR/classification_results.parquet"
  pct exec "$CT_INFER" -- cat /opt/dark-data-lab/results/inference_metrics.json > "$RESULTS_DIR/inference_metrics.json"
  "$PY" - "$RESULTS_DIR/inference_metrics.json" "$CONFIG_PATH" "$ISTART_UJ" "$IEND_UJ" "$IMAX_UJ" <<'PY'
import json, sys
from pathlib import Path
from dark_data_lab.config import build_repro_metadata, load_config
from dark_data_lab.energy_meter import rapl_delta_joules

p = Path(sys.argv[1])
cfg = load_config(sys.argv[2])
d = json.loads(p.read_text(encoding="utf-8"))
d["repro_metadata"] = build_repro_metadata(cfg, extra={"model_artifact_sha256": d["repro_metadata"].get("model_artifact_sha256")})
if sys.argv[3] and sys.argv[4] and sys.argv[5]:
    rapl_j = rapl_delta_joules(int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]))
    d["host_intel_rapl"] = {
        "energy_joules": round(rapl_j, 6),
        "measurement_mode": "intel_rapl_host_bracket",
        "start_uj": int(sys.argv[3]),
        "end_uj": int(sys.argv[4]),
    }
p.write_text(json.dumps(d, indent=2), encoding="utf-8")
PY
fi
cat "$RESULTS_DIR/classification_results.parquet" | pct exec "$CT_STORAGE" -- bash -c "mkdir -p /opt/dark-data-lab/results && cat > /opt/dark-data-lab/results/classification_results.parquet"
cat "$RESULTS_DIR/inference_metrics.json" | pct exec "$CT_STORAGE" -- bash -c "cat > /opt/dark-data-lab/results/inference_metrics.json"

# 5. Take pristine pre-RQ3 snapshot on CT_STORAGE (refresh if already exists).
if pct listsnapshot "$CT_STORAGE" 2>/dev/null | grep -qE "\b${SNAP_NAME}\b"; then
  echo "Removing stale snapshot $SNAP_NAME on CT$CT_STORAGE..."
  pct delsnapshot "$CT_STORAGE" "$SNAP_NAME"
fi
echo "Taking baseline snapshot $SNAP_NAME on CT$CT_STORAGE..."
pct snapshot "$CT_STORAGE" "$SNAP_NAME" --description "Clean pre-RQ3 baseline ($MODE)"

# 6. Execute 6 seeds x 5 fair policies with snapshot rollback + CT214 clear + page-cache drop.
RUN_DIR="$RESULTS_DIR/rq3_runs"
mkdir -p "$RUN_DIR"
rm -f "$RUN_DIR"/*.json

RAPL_FILE="/sys/class/powercap/intel-rapl/intel-rapl:0/energy_uj"
MAX_FILE="/sys/class/powercap/intel-rapl/intel-rapl:0/max_energy_range_uj"
IFS=',' read -ra SEEDS <<< "$SEEDS_CSV"
POLICIES=("P1_ttl5" "P2_ttl5_dedup" "P3_ttl3_cold_noml" "P4_ml_dedup_cold" "P5_oracle")

for seed in "${SEEDS[@]}"; do
  for policy in "${POLICIES[@]}"; do
    echo ">>> Running $policy | seed=$seed"
    pct rollback "$CT_STORAGE" "$SNAP_NAME"
    pct start "$CT_STORAGE"
    sleep 1
    pct exec "$CT_COLD" -- bash -c "mkdir -p $COLD_DIR && rm -rf $COLD_DIR/*"
    sync
    echo 3 > /proc/sys/vm/drop_caches

    START_UJ=""
    MAX_UJ=""
    if [[ -r "$RAPL_FILE" && -r "$MAX_FILE" ]]; then
      START_UJ=$(cat "$RAPL_FILE")
      MAX_UJ=$(cat "$MAX_FILE")
    fi

    OUT_FILE="/opt/dark-data-lab/results/rq3_${policy}_seed${seed}.json"
    pct exec "$CT_STORAGE" -- $CLEAN_ENV bash -c "cd /opt/dark-data-lab && /opt/dark-data-lab/.venv/bin/python -m dark_data_lab.rq3_experiment --config config/experiment.yaml --policy $policy --seed $seed --sample-fraction $SAMPLE_FRACTION --datastore $DATASTORE --cold-archive $COLD_DIR --results-dir /opt/dark-data-lab/results --state-file /opt/dark-data-lab/results/exporter_state.json --out-json $OUT_FILE"

    END_UJ=""
    if [[ -n "$START_UJ" && -r "$RAPL_FILE" ]]; then
      END_UJ=$(cat "$RAPL_FILE")
    fi

    LOCAL_JSON="$RUN_DIR/rq3_${policy}_seed${seed}.json"
    pct exec "$CT_STORAGE" -- cat "$OUT_FILE" > "$LOCAL_JSON"

    # Stamp host git_commit and real Intel RAPL host bracket if available.
    "$PY" - "$LOCAL_JSON" "$CONFIG_PATH" "$START_UJ" "$END_UJ" "$MAX_UJ" <<'PY'
import json, sys
from pathlib import Path
from dark_data_lab.config import build_repro_metadata, load_config
from dark_data_lab.energy_meter import rapl_delta_joules

p = Path(sys.argv[1])
cfg = load_config(sys.argv[2])
d = json.loads(p.read_text(encoding="utf-8"))
d["repro_metadata"] = build_repro_metadata(cfg)
if sys.argv[3] and sys.argv[4] and sys.argv[5]:
    rapl_j = rapl_delta_joules(int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]))
    d["host_intel_rapl_joules"] = round(rapl_j, 6)
p.write_text(json.dumps(d, indent=2), encoding="utf-8")
PY

    # Sync cold-archive delta to CT214 for the final seed's P4 run (keeps CT214 role empirical).
    if [[ "$policy" == "P4_ml_dedup_cold" && "$seed" == "${SEEDS[${#SEEDS[@]}-1]}" ]]; then
      pct exec "$CT_STORAGE" -- tar -C "$COLD_DIR" -cf - . | pct exec "$CT_COLD" -- tar -C "$COLD_DIR" -xf -
    fi
  done
done

# Restore clean state on CT211 after all destructive runs and verify live exporter scrape from CT212.
pct rollback "$CT_STORAGE" "$SNAP_NAME"
pct start "$CT_STORAGE"
sleep 1
LAST_P4=$(ls -1 "$RUN_DIR"/rq3_P4_ml_dedup_cold_seed*.json | tail -n 1)
"$PY" - "$LAST_P4" <<'PY' | pct exec "$CT_STORAGE" -- bash -c "cat > /opt/dark-data-lab/results/exporter_state.json"
import json, sys
from pathlib import Path
d = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
print(json.dumps({
    "policy": d["policy"],
    "seed": d["seed"],
    "phase": "complete",
    "tier_bytes": {
        "white": d["bytes_remaining_white"],
        "grey": d["bytes_remaining_grey"],
        "dark": d["bytes_remaining_dark"],
        "cold": d["bytes_cold_migrated"],
    },
    "migration_throughput_mb_s": d["migration_throughput_mb_s"],
    "energy_joules": d["dedup_and_migration_joules"],
    "co2_net_saved_kg_yr": d["net_carbon"]["net_co2_saved_kg_yr"],
}))
PY
pct exec "$CT_STORAGE" -- bash -c "if [ -f /tmp/ddl_exporter.pid ]; then kill \$(cat /tmp/ddl_exporter.pid) 2>/dev/null || true; rm -f /tmp/ddl_exporter.pid; fi; setsid /opt/dark-data-lab/.venv/bin/python -m dark_data_lab.metrics_exporter --config /opt/dark-data-lab/config/experiment.yaml --state-file /opt/dark-data-lab/results/exporter_state.json </dev/null >/tmp/ddl_exporter.log 2>&1 & echo \$! > /tmp/ddl_exporter.pid"
sleep 2
echo "Checking Prometheus scrape endpoint from CT$CT_MONITOR -> http://${STORAGE_IP}:${EXPORTER_PORT}/metrics ..."
pct exec "$CT_MONITOR" -- python3 -c "import urllib.request; body=urllib.request.urlopen('http://${STORAGE_IP}:${EXPORTER_PORT}/metrics', timeout=5).read().decode(); lines=[l for l in body.splitlines() if l.startswith('ddl_')]; print('Scrape OK, ddl metrics:'); print('\n'.join(lines[:15]))"

# 7. Consolidate all runs into results/rq3_runs.json.
"$PY" - "$RUN_DIR" "$RESULTS_DIR/rq3_runs.json" "$CONFIG_PATH" <<'PY'
import json, sys
from pathlib import Path
from dark_data_lab.config import build_repro_metadata, load_config

run_dir = Path(sys.argv[1])
out_path = Path(sys.argv[2])
cfg = load_config(sys.argv[3])
runs = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(run_dir.glob("rq3_*.json"))]
payload = {"repro_metadata": build_repro_metadata(cfg), "n_runs": len(runs), "runs": runs}
out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
print(f"Consolidated {len(runs)} runs -> {out_path}")
PY

# 8. Multi-org simulation + publication LaTeX tables & vector PDF figures.
"$PY" -m dark_data_lab.multi_org_simulation --config "$CONFIG_PATH"
"$PY" -m dark_data_lab.results_analysis --config "$CONFIG_PATH"

echo "Pipeline complete!"
