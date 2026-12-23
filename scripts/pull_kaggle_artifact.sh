#!/usr/bin/env bash
# Pull frozen Kaggle artifact, benchmark JSON, and held-out test_manifest.parquet
# via standard Kaggle CLI (zero MCP dependency) and verify SHA-256 integrity.
set -euo pipefail

CONFIG_PATH="config/experiment.yaml"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --config)
      CONFIG_PATH="$2"
      shift 2
      ;;
    *)
      echo "Unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

PYTHON_BIN="${PYTHON_BIN:-.venv/bin/python}"
if [[ ! -x "$PYTHON_BIN" ]]; then
  PYTHON_BIN="python3"
fi

read -r KERNEL_SLUG MODELS_DIR RESULTS_DIR DATA_TMP < <("$PYTHON_BIN" - "$CONFIG_PATH" <<'PY'
import sys
from dark_data_lab.config import load_config
cfg = load_config(sys.argv[1])
print(
    cfg.kaggle.kernel_slug,
    cfg.paths.models_dir,
    cfg.paths.results_dir,
    cfg.paths.scratch_dir / "kaggle_output",
)
PY
)

mkdir -p "$DATA_TMP" "$MODELS_DIR" "$RESULTS_DIR"
echo "Pulling Kaggle kernel outputs for ${KERNEL_SLUG} ..."
kaggle kernels output "$KERNEL_SLUG" -p "$DATA_TMP" --force

if [[ ! -f "$DATA_TMP/models/artifact_meta.json" ]]; then
  echo "ERROR: $DATA_TMP/models/artifact_meta.json missing from kernel output!" >&2
  exit 1
fi

rm -f \
  "$MODELS_DIR/model.onnx" \
  "$MODELS_DIR/model.joblib" \
  "$MODELS_DIR/vectorizer_vocab.json" \
  "$MODELS_DIR/svd_params.json" \
  "$MODELS_DIR/scaler_params.json" \
  "$MODELS_DIR/calibration_params.json" \
  "$MODELS_DIR/artifact_meta.json"

cp -f "$DATA_TMP/models/"* "$MODELS_DIR/"
cp -f "$DATA_TMP/results/classification_benchmark.json" "$RESULTS_DIR/"
if [[ -f "$DATA_TMP/results/dataset_audit.json" ]]; then
  cp -f "$DATA_TMP/results/dataset_audit.json" "$RESULTS_DIR/"
fi
cp -f "$DATA_TMP/test_manifest.parquet" "$RESULTS_DIR/"
cp -f "$DATA_TMP/test_locators.parquet" "$RESULTS_DIR/"
cp -f "$DATA_TMP/split_meta.json" "$RESULTS_DIR/"

"$PYTHON_BIN" - "$MODELS_DIR" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

models_dir = Path(sys.argv[1])
meta = json.loads((models_dir / "artifact_meta.json").read_text(encoding="utf-8"))

def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

checks = [(meta["artifact_filename"], meta["model_artifact_sha256"])]
for fn_key, sha_key in (
    ("vectorizer_filename", "vectorizer_sha256"),
    ("svd_filename", "svd_sha256"),
    ("scaler_filename", "scaler_sha256"),
    ("calibration_filename", "calibration_sha256"),
):
    if meta.get(fn_key) and meta.get(sha_key):
        checks.append((meta[fn_key], meta[sha_key]))

for fname, expected in checks:
    fpath = models_dir / fname
    if not fpath.is_file():
        raise SystemExit(f"ERROR: Missing artifact file {fpath}")
    actual = sha256(fpath)
    if actual != expected:
        raise SystemExit(f"ERROR: SHA-256 mismatch for {fname}: expected {expected}, got {actual}")
    print(f"Verified SHA-256 OK: {fname} ({actual[:16]}...)")

git_commit = meta.get("repro_metadata", {}).get("git_commit", "unknown")
print(f"Git commit        : {git_commit}")
if not git_commit or git_commit.lower() == "unknown":
    raise SystemExit("ERROR: artifact_meta.json has unknown git_commit!")
print(f"Winner            : {meta.get('best_ablation')} / {meta.get('best_model')} ({meta.get('artifact_format')})")
print(f"ONNX max diff     : {meta.get('onnx_max_proba_diff')}")
print(f"Selected theta    : high={meta.get('chosen_theta_high')}  mid={meta.get('chosen_theta_mid')}")
print(f"CodeCarbon C_train: {meta.get('codecarbon', {})}")
PY
