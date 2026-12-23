#!/usr/bin/env bash
# Idempotent provisioning script for Dark Data Lab containers (reads config/experiment.yaml).
# Refuses to touch any VMID listed in proxmox.forbidden_vmids (e.g., CT201 banfn-web).
set -euo pipefail

CONFIG_PATH="config/experiment.yaml"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --config) CONFIG_PATH="$2"; shift 2 ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done

PY=".venv/bin/python"
[[ -x "$PY" ]] || PY="python3"

"$PY" - "$CONFIG_PATH" <<'PY'
import subprocess, sys
from dark_data_lab.config import load_config

cfg = load_config(sys.argv[1])
px = cfg.proxmox
for role, c in px.containers.items():
    if c.vmid in px.forbidden_vmids:
        raise SystemExit(f"FATAL: refusing forbidden VMID {c.vmid}")
    st = subprocess.run(["pct", "status", str(c.vmid)], capture_output=True, text=True)
    if st.returncode == 0:
        print(f"[skip] CT{c.vmid} ({c.hostname}) already exists: {st.stdout.strip()}")
        continue
    print(f"[create] CT{c.vmid} ({c.hostname}) at {c.ip}/24 on {px.storage_pool}")
    subprocess.run(
        [
            "pct", "create", str(c.vmid), px.template,
            "--hostname", c.hostname,
            "--storage", px.storage_pool,
            "--rootfs", f"{px.storage_pool}:{c.disk_gb}",
            "--memory", str(c.memory_mb),
            "--swap", str(c.swap_mb),
            "--cores", str(c.cores),
            "--net0", f"name=eth0,bridge={px.bridge},gw={px.gateway},ip={c.ip}/24,type=veth",
            "--nameserver", px.nameserver,
            "--ostype", "debian",
            "--unprivileged", "1",
            "--features", "nesting=1",
            "--onboot", "0",
            "--start", "1",
        ],
        check=True,
    )
PY
