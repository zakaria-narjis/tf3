#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUNTIME_DIR="$ROOT_DIR/.runtime"

mkdir -p \
  "$RUNTIME_DIR/nnUNet_raw" \
  "$RUNTIME_DIR/nnUNet_preprocessed" \
  "$RUNTIME_DIR/nnUNet_results"

export nnUNet_raw="$RUNTIME_DIR/nnUNet_raw"
export nnUNet_preprocessed="$RUNTIME_DIR/nnUNet_preprocessed"
export nnUNet_results="$RUNTIME_DIR/nnUNet_results"
export TOTALSEG_HOME_DIR="$RUNTIME_DIR/totalsegmentator"
export MPLCONFIGDIR="$RUNTIME_DIR/matplotlib"
export PYTHONPATH="$ROOT_DIR${PYTHONPATH:+:$PYTHONPATH}"

cd "$ROOT_DIR"
exec conda run --no-capture-output --name tf3-demo \
  streamlit run streamlit_app.py --server.address 0.0.0.0 --server.port "${TF3_PORT:-8501}"
