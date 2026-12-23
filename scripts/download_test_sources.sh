#!/usr/bin/env bash
# Download only the raw Kaggle source files needed to materialize the held-out
# test slice (ts >= T_split) on CT211 / configured raw_cache_dir.
set -euo pipefail

CONFIG_PATH="config/experiment.yaml"
OUT_DIR=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --config)
      CONFIG_PATH="$2"
      shift 2
      ;;
    --out-dir)
      OUT_DIR="$2"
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

read -r RAW_DIR ENRON_SLUG ZANBIL_SLUG ARXIV_SLUG < <("$PYTHON_BIN" - "$CONFIG_PATH" <<'PY'
import sys
from dark_data_lab.config import load_config
cfg = load_config(sys.argv[1])
print(
    cfg.paths.raw_cache_dir,
    cfg.kaggle.datasets["enron"],
    cfg.kaggle.datasets["zanbil"],
    cfg.kaggle.datasets["arxiv"],
)
PY
)

TARGET_DIR="${OUT_DIR:-$RAW_DIR}"
mkdir -p "$TARGET_DIR/enron" "$TARGET_DIR/zanbil" "$TARGET_DIR/arxiv"

fetch_one() {
  local slug="$1"
  local file="$2"
  local dest="$3"
  if [[ -f "$dest/$file" && -s "$dest/$file" ]]; then
    echo "[skip] $dest/$file already exists ($(du -h "$dest/$file" | cut -f1))"
    return 0
  fi
  echo "[fetch] $slug :: $file -> $dest"
  kaggle datasets download -d "$slug" -f "$file" -p "$dest" --unzip --force
  if [[ -f "$dest/${file}.zip" ]]; then
    unzip -oq "$dest/${file}.zip" -d "$dest"
    rm -f "$dest/${file}.zip"
  fi
  if [[ ! -s "$dest/$file" ]]; then
    echo "ERROR: Expected $dest/$file after download!" >&2
    exit 1
  fi
}

fetch_one "$ENRON_SLUG" "emails.csv" "$TARGET_DIR/enron"
fetch_one "$ZANBIL_SLUG" "access.log" "$TARGET_DIR/zanbil"
fetch_one "$ARXIV_SLUG" "arxiv-metadata-oai-snapshot.json" "$TARGET_DIR/arxiv"

echo "Raw test sources ready under $TARGET_DIR:"
du -sh "$TARGET_DIR/enron/emails.csv" "$TARGET_DIR/zanbil/access.log" "$TARGET_DIR/arxiv/arxiv-metadata-oai-snapshot.json"
