#!/usr/bin/env bash

set -euo pipefail

# ============================================================
# SNAP HIGGS DATASET DOWNLOAD
# ============================================================

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

RAW_DIR="$ROOT_DIR/data/raw"

URL="https://snap.stanford.edu/data/higgs-activity_time.txt.gz"

FILE="$RAW_DIR/higgs-activity_time.txt.gz"

mkdir -p "$RAW_DIR"
mkdir -p "$ROOT_DIR/docs"

echo "Downloading SNAP Higgs dataset..."

wget -c -P "$RAW_DIR" "$URL"

echo "Checking gzip integrity..."

gzip -t "$FILE"

echo "Calculating SHA256 checksum..."

(cd "$RAW_DIR" && sha256sum higgs-activity_time.txt.gz) \
    > "$ROOT_DIR/docs/higgs-data.sha256"

echo "----------------------------------------"
echo "Download completed successfully."
echo "----------------------------------------"

ls -lh "$FILE"

cat "$ROOT_DIR/docs/higgs-data.sha256"