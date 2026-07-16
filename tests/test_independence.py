from __future__ import annotations

import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_runtime_source_is_totalsegmentator_only() -> None:
    source_files = [
        ROOT / "streamlit_app.py",
        ROOT / "requirements.txt",
        ROOT / "environment.yml",
        ROOT / "README.md",
        *sorted((ROOT / "tf3_demo").glob("*.py")),
        *sorted((ROOT / "scripts").glob("*")),
    ]
    forbidden_fragments = (
        "u" + "mamba",
        "mamba" + "2",
        "mamba_" + "ssm",
        "causal-" + "conv",
        "prepare_" + "checkpoint",
    )
    offenders = []
    for path in source_files:
        if not path.is_file():
            continue
        contents = path.read_text(encoding="utf-8", errors="ignore").lower()
        if any(fragment in contents for fragment in forbidden_fragments):
            offenders.append(path.relative_to(ROOT).as_posix())
    assert offenders == []


def test_core_imports_work_from_outside_repository(tmp_path: Path) -> None:
    code = "import tf3_demo.config, tf3_demo.io, tf3_demo.labels, tf3_demo.pipeline, tf3_demo.predictor"
    completed = subprocess.run(
        [sys.executable, "-c", code],
        cwd=tmp_path,
        env={"PYTHONPATH": str(ROOT)},
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
