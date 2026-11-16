#!/bin/bash
set -e

CT_STORAGE=201
CT_MONITOR=202
CT_ML=203
CT_COLD=204

FULL=false
[[ "${1:-}" == "--full" ]] && FULL=true
SHARED="/mnt/datastore"

echo "=========================================================="
echo "  CSE407 — Cleanup  (mode: $([ "$FULL" = true ] && echo FULL || echo standard))"
echo "  Started: $(date)"
echo "=========================================================="

ct_exec() { local ct=$1; shift; pct exec $ct -- bash -c "$*" 2>/dev/null || true; }
ct_running() { pct status $1 2>/dev/null | grep -q "running"; }

echo ""
echo "[1/6] Removing stale pre_experiment snapshots..."
for ct in $CT_STORAGE $CT_ML; do
    if ct_running $ct; then
        pct snapshot $ct pre_experiment --description "Remove stale snapshot" 2>/dev/null && \
            pct delete $ct pre_experiment 2>/dev/null && \
            echo "  CT$ct: stale pre_experiment snapshot removed" || \
            echo "  CT$ct: no stale pre_experiment snapshot found"
    fi
done

echo ""
echo "[2/6] Stopping background processes..."
if ct_running $CT_STORAGE; then
    ct_exec $CT_STORAGE "pkill -f dark_data_exporter.py && echo '  exporter stopped' || echo '  exporter not running'"
fi
if $FULL; then
    for ct in $CT_STORAGE $CT_MONITOR $CT_ML $CT_COLD; do
        if ct_running $ct; then
            ct_exec $ct "pkill -f node_exporter 2>/dev/null; pkill -f prometheus 2>/dev/null; pkill -f grafana 2>/dev/null" || true
            echo "  CT$ct: monitoring processes killed"
        fi
    done
fi

echo ""
echo "[3/6] Clearing the shared datastore..."
if [ -d "$SHARED" ]; then
    BEFORE=$(du -sh "$SHARED" 2>/dev/null | cut -f1)
    rm -rf "$SHARED"/white "$SHARED"/grey "$SHARED"/dark "$SHARED"/results
    mkdir -p "$SHARED"/results
    echo "  Cleared white/ grey/ dark/ results/  (was ~$BEFORE)"
else
    echo "  WARNING: $SHARED not found — check bind mount config"
fi

echo ""
echo "[4/6] Clearing staged source archives and cold archive..."
if ct_running $CT_STORAGE; then
    ct_exec $CT_STORAGE "rm -rf /mnt/datastore/real-datasets/* 2>/dev/null; echo '  staged source archives cleared'"
fi
if ct_running $CT_COLD; then
    ct_exec $CT_COLD "rm -rf /mnt/cold-archive/* && echo '  CT$CT_COLD cold archive cleared'"
fi

echo ""
echo "[5/6] Clearing logs..."
for ct in $CT_STORAGE $CT_ML; do
    if ct_running $ct; then
        ct_exec $ct "rm -f /root/exporter.log /root/nohup.out"
        echo "  CT$ct: logs cleared"
    fi
done

echo ""
if $FULL; then
    echo "[6/6] Clearing Prometheus TSDB (full mode)..."
    if ct_running $CT_MONITOR; then
        ct_exec $CT_MONITOR "pkill -f prometheus 2>/dev/null || true; rm -rf /root/prometheus-*/data/*"
        echo "  Prometheus TSDB cleared"
    fi
else
    echo "[6/6] Prometheus TSDB preserved (pass --full to also clear metric history)"
fi

echo ""
echo "[verify] Checking datastore is empty..."
[ -d "$SHARED" ] && for d in white grey dark results; do
    count=$(ls "$SHARED/$d" 2>/dev/null | wc -l)
    echo "  $SHARED/$d: $count files"
done

echo ""
echo "=========================================================="
echo "  Cleanup complete: $(date)"
echo ""
echo "  Roll back a container to pre-experiment state:"
echo "    pct stop <id> && pct rollback <id> pre_experiment && pct start <id>"
echo ""
echo "  Start fresh:"
echo "    ./run_pipeline.sh [corpus_gb] [baseline_min] [postchange_min] --fresh"
echo "=========================================================="
