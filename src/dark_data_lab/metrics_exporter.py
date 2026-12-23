"""Prometheus exporter exposing live storage tiers, policy phase, throughput, and energy."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from prometheus_client import Gauge, start_http_server

from dark_data_lab.config import load_config


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Dark Data Lab Prometheus metrics exporter.")
    parser.add_argument("--config", default="config/experiment.yaml")
    parser.add_argument("--state-file", default="/opt/dark-data-lab/results/exporter_state.json")
    parser.add_argument("--bind", default="0.0.0.0")
    parser.add_argument("--interval-sec", type=float, default=2.0)
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    port = int(cfg.proxmox.containers["storage"].exporter_port or 8000)
    state_path = Path(args.state_file)

    tier_bytes = Gauge("ddl_tier_bytes", "Current bytes stored per tier", ["tier"])
    mig_tp = Gauge("ddl_migration_throughput_mb_s", "Latest cold migration throughput (MB/s)")
    energy_j = Gauge("ddl_energy_joules_last_run", "Measured energy (Joules) of latest RQ3 policy run")
    net_saved = Gauge("ddl_net_co2_saved_kg_yr", "Latest net annual CO2 saved (kg/yr)")
    phase_active = Gauge("ddl_policy_phase_active", "Active policy/phase marker", ["policy", "phase"])

    start_http_server(port, addr=args.bind)
    print(f"Dark Data Lab exporter listening on {args.bind}:{port} (state={state_path})", flush=True)

    last_label: tuple[str, str] | None = None
    while True:
        if state_path.is_file():
            try:
                data = json.loads(state_path.read_text(encoding="utf-8"))
                for tier, val in data.get("tier_bytes", {}).items():
                    tier_bytes.labels(tier=tier).set(float(val))
                mig_tp.set(float(data.get("migration_throughput_mb_s", 0.0)))
                energy_j.set(float(data.get("energy_joules", 0.0)))
                net_saved.set(float(data.get("co2_net_saved_kg_yr", 0.0)))
                cur_label = (str(data.get("policy", "none")), str(data.get("phase", "idle")))
                if last_label is not None and last_label != cur_label:
                    phase_active.labels(policy=last_label[0], phase=last_label[1]).set(0.0)
                phase_active.labels(policy=cur_label[0], phase=cur_label[1]).set(1.0)
                last_label = cur_label
            except (OSError, ValueError, TypeError):
                pass
        time.sleep(args.interval_sec)


if __name__ == "__main__":
    raise SystemExit(main())
