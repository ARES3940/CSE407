#!/bin/bash
set -e

CT_STORAGE=201
CT_MONITOR=202
CT_ML=203
CT_COLD=204

CORPUS_GB=${1:-20}
BASELINE_MIN=${2:-5}
POSTCHANGE_MIN=${3:-15}
INTERVAL_SEC=30

FRESH=false
for arg in "$@"; do
    if [ "$arg" = "--fresh" ]; then FRESH=true; fi
done

echo "=========================================================="
echo "  CSE407 Dark Data Lab — full pipeline"
echo "  Corpus: ${CORPUS_GB} GB | Baseline: ${BASELINE_MIN} min"
echo "  Post-change: ${POSTCHANGE_MIN} min | Sample every ${INTERVAL_SEC}s"
echo "  Started: $(date)"
echo "=========================================================="

echo ""
echo "[1/9] Checking containers..."
for ct in $CT_STORAGE $CT_MONITOR $CT_ML $CT_COLD; do
    status=$(pct status $ct 2>/dev/null | awk '{print $2}')
    if [ "$status" != "running" ]; then
        echo "  Starting CT$ct..."
        pct start $ct && sleep 4
    else
        echo "  CT$ct: running"
    fi
done

echo ""
echo "[2/9] Snapshotting CT$CT_STORAGE and CT$CT_ML..."
for ct in $CT_STORAGE $CT_ML; do
    pct snapshot $ct pre_experiment \
        --description "Before ${CORPUS_GB}GB run $(date +%Y-%m-%d)" 2>/dev/null \
        && echo "  CT$ct: snapshot OK" \
        || echo "  CT$ct: snapshot skipped (may already exist)"
done

if [ "$FRESH" = true ]; then
    echo ""
    echo "[*] Fresh mode — wiping datastore and cold archive before build"
    pct exec $CT_STORAGE -- bash -c 'rm -rf /mnt/datastore/white /mnt/datastore/grey /mnt/datastore/dark /mnt/datastore/results /mnt/cold-archive/* 2>/dev/null; mkdir -p /mnt/datastore/results'
fi

# ---------------------------------------------------------------------------
# Corpus stages. fetch_datasets.py and build_corpus.py land in the next
# migration phases; until then the pipeline stops with a clear message
# rather than silently producing an empty corpus.
# ---------------------------------------------------------------------------
echo ""
echo "[3/9] Fetching authentic source datasets..."
if pct exec $CT_STORAGE -- test -f /root/fetch_datasets.py; then
    pct exec $CT_STORAGE -- python3 /root/fetch_datasets.py
else
    echo "  ERROR: /root/fetch_datasets.py is not present on CT$CT_STORAGE."
    echo "  The corpus fetch stage is not implemented yet (migration phase 1)."
    echo "  Copy scripts/fetch_datasets.py into the container and re-run."
    exit 1
fi

echo ""
echo "[4/9] Building the ${CORPUS_GB} GB corpus on CT$CT_STORAGE..."
if pct exec $CT_STORAGE -- test -f /root/build_corpus.py; then
    pct exec $CT_STORAGE -- python3 /root/build_corpus.py $CORPUS_GB
else
    echo "  ERROR: /root/build_corpus.py is not present on CT$CT_STORAGE."
    echo "  The corpus build stage is not implemented yet (migration phase 2)."
    echo "  Copy scripts/build_corpus.py into the container and re-run."
    exit 1
fi

echo ""
echo "[5/9] Starting carbon exporter on CT$CT_STORAGE (port 8000)..."
pct exec $CT_STORAGE -- pkill -f dark_data_exporter.py 2>/dev/null || true
sleep 1
pct exec $CT_STORAGE -- bash -c 'setsid python3 /root/dark_data_exporter.py > /root/exporter.log 2>&1 < /dev/null &'
echo "  Exporter launched, waiting 10s for startup..."
sleep 10
METRICS=$(pct exec $CT_STORAGE -- curl -s http://localhost:8000/metrics 2>/dev/null | grep -c darkdata_storage || true)
if [ "${METRICS:-0}" -gt 0 ]; then
    echo "  Exporter OK — metrics confirmed on :8000"
else
    echo "  ERROR: exporter is running but metrics are unavailable"
    echo "  ----- exporter.log -----"
    pct exec $CT_STORAGE -- cat /root/exporter.log 2>/dev/null || true
    echo "  ------------------------"
    exit 1
fi

echo ""
echo "[6/9] RQ2 — KM classifier on CT$CT_ML (5-fold CV + held-out test + tiers)..."
pct exec $CT_ML -- python3 /root/km_classifier.py

echo "  Verifying classifier outputs..."
pct exec $CT_STORAGE -- bash -c "
    MISSING=0
    for f in classification_results.json rot_high_conf.txt classification_meta.json; do
        if [ -f /mnt/datastore/results/\$f ]; then
            echo \"  OK: \$f\"
        else
            echo \"  MISSING: \$f\"
            MISSING=1
        fi
    done
    if [ \"\$MISSING\" -eq 1 ]; then
        echo '  ERROR: required classifier outputs missing — aborting'
        exit 1
    fi
"

echo ""
echo "[7/9] RQ3 — Three-group experiment on CT$CT_STORAGE..."
echo "      Groups: A (time-based dry-run) | C (hybrid) | B (ML-driven)"
pct exec $CT_STORAGE -- python3 /root/rq3_experiment.py \
    $BASELINE_MIN $POSTCHANGE_MIN $INTERVAL_SEC

echo ""
echo "[8/9] Multi-organization simulation on CT$CT_ML..."
pct exec $CT_ML -- python3 /root/multi_org_simulation.py

echo ""
echo ""
echo "[9/9] Consolidated results..."
pct exec $CT_STORAGE -- python3 /root/results_analysis.py

echo ""
echo "=========================================================="
echo "  Done: $(date)"
echo "  Dashboard : http://192.168.0.202:3000"
echo "  Results   : /mnt/datastore/results/"
echo ""
echo "  Cleanup   : ./cleanup.sh"
echo "  Full reset: ./cleanup.sh --full"
echo "  Re-run    : ./cleanup.sh && ./run_pipeline.sh $CORPUS_GB $BASELINE_MIN $POSTCHANGE_MIN"
echo "=========================================================="
