#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_NAME="tf3-demo"

cd "$ROOT_DIR"

if conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
  conda env update --name "$ENV_NAME" --file environment.yml --prune
else
  conda env create --file environment.yml
fi

conda run --name "$ENV_NAME" python -m pip install --requirement requirements.txt

conda run --name "$ENV_NAME" python -m pip check
conda run --name "$ENV_NAME" python scripts/download_totalseg_model.py
conda run --name "$ENV_NAME" python scripts/verify_runtime.py --allow-unavailable-cuda

echo "Environment '$ENV_NAME' is ready."
echo "The released ToothFairy3 model is ready. Run: bash scripts/run_demo.sh"
