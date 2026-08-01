#!/usr/bin/env python3
from prometheus_client import start_http_server, Gauge
import os, time, subprocess, datetime, sys
sys.path.insert(0, '/root')
from power_model import cf_penalty, annual, PUE, EPSILON, CARBON, p_total

BASE    = "/mnt/datastore"
COLD    = "/mnt/cold-archive"

g_bytes     = Gauge('darkdata_storage_bytes',    'Storage bytes',         ['category'])
g_count     = Gauge('darkdata_file_count',       'File count',            ['category'])
g_cf        = Gauge('darkdata_cf_penalty_kg_co2','CF penalty kg CO2/hr')
g_total     = Gauge('darkdata_total_gb',         'Total active GB')
g_dark_pct  = Gauge('darkdata_dark_percentage',  'Dark % of active')
g_cf_annual = Gauge('darkdata_cf_annual_kg_co2', 'Annual CF kg CO2/yr')

def du_bytes(path):
    if not os.path.exists(path): return 0
    r = subprocess.run(['du','-sb', path], capture_output=True, text=True)
    return int(r.stdout.split()[0]) if r.returncode == 0 else 0

def file_count(path):
    if not os.path.exists(path): return 0
    return sum(1 for f in os.listdir(path) if os.path.isfile(os.path.join(path,f)))

def collect():
    sizes = {}
    for cat in ["white","grey","dark"]:
        p = f"{BASE}/{cat}"
        sizes[cat] = du_bytes(p)
        g_bytes.labels(category=cat).set(sizes[cat])
        g_count.labels(category=cat).set(file_count(p))
    sizes["cold"] = du_bytes(COLD)
    g_bytes.labels(category="cold").set(sizes["cold"])
    g_count.labels(category="cold").set(file_count(COLD))
    dark_gb   = sizes["dark"] / (1024**3)
    active_gb = sum(sizes[c] for c in ["white","grey","dark"]) / (1024**3)
    cf_hr = cf_penalty(dark_gb)
    g_cf.set(cf_hr)
    g_total.set(active_gb)
    g_cf_annual.set(cf_hr * 8760)
    if active_gb > 0:
        g_dark_pct.set(dark_gb / active_gb * 100)
    print(f"[{datetime.datetime.now():%H:%M:%S}] dark={dark_gb:.2f}GB "
          f"total={active_gb:.2f}GB  CF={cf_hr:.6f} kg CO2/hr")

if __name__ == '__main__':
    start_http_server(8000)
    print("Dark data exporter running on :8000")
    while True:
        collect()
        time.sleep(15)
