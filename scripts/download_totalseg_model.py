#!/usr/bin/env python3
from __future__ import annotations

import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from tf3_demo.totalseg import download_totalseg_model


def main() -> int:
    try:
        info = download_totalseg_model()
    except Exception as exc:
        print(f"[failed] {exc}", file=sys.stderr)
        return 1
    print(f"[ok] released ToothFairy3 checkpoint: {info.checkpoint_path}")
    print(f"[ok] labels: {info.labels}; training cases: {info.training_cases}")
    print(f"[ok] SHA-256: {info.checkpoint_sha256}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
