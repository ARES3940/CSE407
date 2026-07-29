#!/usr/bin/env python3
import os, sys, random, time, datetime, shutil
from faker import Faker

fake = Faker()
random.seed(42)

TARGET_TOTAL_GB = float(sys.argv[1]) if len(sys.argv) > 1 else 25
GB = 1024 ** 3
BASE = "/mnt/datastore"

RATIOS = {"white": 0.20, "grey": 0.26, "dark": 0.54}
TARGET_BYTES = {k: int(TARGET_TOTAL_GB * GB * v) for k, v in RATIOS.items()}

for d in ["white", "grey", "dark"]:
    os.makedirs(f"{BASE}/{d}", exist_ok=True)
os.makedirs(f"{BASE}/results", exist_ok=True)
os.makedirs("/mnt/cold-archive", exist_ok=True)

print("=" * 60)
print(f"  Synthetic corpus — target {TARGET_TOTAL_GB} GB")
print("=" * 60)
for k, v in TARGET_BYTES.items():
    print(f"  {k:6s}: {v/GB:6.3f} GB  ({RATIOS[k]*100:.0f}%)")

t_start = time.time()

print("\nBuilding content pools...")
SENTENCES = [fake.sentence() for _ in range(600)]
NAMES     = [fake.name()     for _ in range(400)]
EMAILS    = [fake.email()    for _ in range(400)]
DEPTS     = [f"Dept_{i}"    for i in range(1, 12)]
STATUSES  = ["active", "inactive", "pending", "archived"]

def rand_date(y0, y1):
    return f"{random.randint(y0,y1)}-{random.randint(1,12):02d}-{random.randint(1,28):02d}"

def build_csv_base(n_rows, y0, y1):
    rows = ["id,name,email,dept,amount,date,status"]
    for i in range(n_rows):
        rows.append(f"{i+1},{random.choice(NAMES)},{random.choice(EMAILS)},"
                    f"{random.choice(DEPTS)},{random.uniform(100,50000):.2f},"
                    f"{rand_date(y0,y1)},{random.choice(STATUSES)}")
    return ("\n".join(rows) + "\n").encode()

def build_log_base(n_lines, y0, y1):
    levels = ["INFO","DEBUG","WARN","ERROR"]
    lines = []
    for _ in range(n_lines):
        dt = f"{rand_date(y0,y1)} {random.randint(0,23):02d}:{random.randint(0,59):02d}:{random.randint(0,59):02d}"
        lines.append(f"[{dt}] {random.choice(levels)} {random.choice(SENTENCES)}")
    return ("\n".join(lines) + "\n").encode()

CSV_BASE_RECENT  = build_csv_base(4000, 2023, 2025)
CSV_BASE_MID     = build_csv_base(4000, 2021, 2023)
CSV_BASE_SALVAGE = build_csv_base(4000, 2021, 2023)
LOG_BASE_RECENT  = build_log_base(4000, 2024, 2025)
LOG_BASE_GREY    = build_log_base(4000, 2021, 2023)
LOG_BASE_DARK    = build_log_base(4000, 2017, 2021)
print("  done.")

def pad_to_size(base_bytes, target_bytes):
    if len(base_bytes) >= target_bytes:
        return base_bytes[:target_bytes]
    return (base_bytes * (target_bytes // len(base_bytes) + 1))[:target_bytes]

def set_mtime(path, y0, y1):
    t = datetime.datetime(random.randint(y0,y1), random.randint(1,12),
                          random.randint(1,28)).timestamp()
    os.utime(path, (t, t))

def fill_to_target(dirpath, target_bytes, size_mb_range, ext, base_bytes,
                   y0, y1, prefix, binary_fraction=0.0, label=""):
    written, i = 0, 0
    t0 = time.time()
    while written < target_bytes:
        size_bytes = int(random.uniform(*size_mb_range) * 1024 * 1024)
        size_bytes = max(1024, min(size_bytes, target_bytes - written))
        fname = f"{dirpath}/{prefix}_{i:05d}{ext}"
        if random.random() < binary_fraction:
            with open(fname, "wb") as f:
                f.write(os.urandom(size_bytes))
        else:
            with open(fname, "wb") as f:
                f.write(pad_to_size(base_bytes, size_bytes))
        set_mtime(fname, y0, y1)
        written += os.path.getsize(fname)
        i += 1
        if i % 25 == 0:
            print(f"    [{label}] {written/GB:5.3f}/{target_bytes/GB:5.3f} GB "
                  f"({i} files, {time.time()-t0:.0f}s)")
    print(f"    [{label}] done: {written/GB:.3f} GB, {i} files")

print("\n-- WHITE --")
fill_to_target(f"{BASE}/white", int(TARGET_BYTES["white"]*0.7), (2,8),  ".csv", CSV_BASE_RECENT, 2023, 2025, "sales",      label="white-csv")
fill_to_target(f"{BASE}/white", int(TARGET_BYTES["white"]*0.3), (1,4),  ".log", LOG_BASE_RECENT, 2024, 2025, "access",     label="white-log")

print("-- GREY --")
fill_to_target(f"{BASE}/grey",  int(TARGET_BYTES["grey"]*0.6),  (2,6),  ".log", LOG_BASE_GREY,   2021, 2023, "app_log",    label="grey-log")
fill_to_target(f"{BASE}/grey",  int(TARGET_BYTES["grey"]*0.4),  (1,5),  ".csv", CSV_BASE_MID,    2021, 2023, "export",     label="grey-csv")

print("-- DARK --")
fill_to_target(f"{BASE}/dark",  int(TARGET_BYTES["dark"]*0.40), (5,40), ".bak", LOG_BASE_DARK,   2017, 2020, "old_backup", binary_fraction=0.5, label="dark-ROT-binary")
fill_to_target(f"{BASE}/dark",  int(TARGET_BYTES["dark"]*0.25), (1,10), ".tmp", LOG_BASE_DARK,   2017, 2021, "tmp_junk",   label="dark-ROT-text")
fill_to_target(f"{BASE}/dark",  int(TARGET_BYTES["dark"]*0.20), (1,5),  ".csv", CSV_BASE_SALVAGE,2021, 2023, "forgotten",  label="dark-salvageable")

print("-- Duplicating WHITE files into DARK --")
dup_target = int(TARGET_BYTES["dark"] * 0.15)
written, i = 0, 0
white_csvs = [f for f in os.listdir(f"{BASE}/white") if f.endswith(".csv")]
while written < dup_target and white_csvs:
    src = random.choice(white_csvs)
    dst = f"{BASE}/dark/dup_{i:05d}_{src}"
    shutil.copy2(f"{BASE}/white/{src}", dst)
    set_mtime(dst, 2019, 2022)
    written += os.path.getsize(dst)
    i += 1
    if i % 25 == 0:
        print(f"    [dark-dupes] {written/GB:.3f}/{dup_target/GB:.3f} GB ({i} files)")
print(f"    [dark-dupes] done: {written/GB:.3f} GB, {i} files")

print("=" * 60)
print("  Final sizes")
print("=" * 60)
total = 0
for cat in ["white", "grey", "dark"]:
    p = f"{BASE}/{cat}"
    files = [f for f in os.listdir(p) if os.path.isfile(f"{p}/{f}")]
    size  = sum(os.path.getsize(f"{p}/{f}") for f in files)
    total += size
    print(f"  {cat:6s}: {len(files):5d} files   {size/GB:6.3f} GB")
print(f"  {'TOTAL':6s}:         {total/GB:6.3f} GB")
print(f"  Elapsed: {(time.time()-t_start)/60:.2f} min")
print("=" * 60)
