from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from tf3_demo.render import InteractiveSurface

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "worker") not in sys.path:
    sys.path.insert(0, str(ROOT / "worker"))


class FakeRedis:
    """Minimal in-memory Redis double for unit-testing worker & broker logic."""

    def __init__(self) -> None:
        self.kv: dict[str, str] = {}
        self.lists: dict[str, list[str]] = {}
        self.published: list[tuple[str, str]] = []

    def ping(self) -> bool:
        return True

    def get(self, key: str) -> str | None:
        return self.kv.get(key)

    def set(self, key: str, value: str, ex: int | None = None) -> bool:
        self.kv[key] = value
        return True

    def rpush(self, key: str, value: str) -> int:
        self.lists.setdefault(key, []).append(value)
        return len(self.lists[key])

    def lrange(self, key: str, start: int, end: int) -> list[str]:
        items = self.lists.get(key, [])
        if end == -1:
            return items[start:]
        return items[start : end + 1]

    def expire(self, key: str, seconds: int) -> bool:
        return True

    def publish(self, channel: str, message: str) -> int:
        self.published.append((channel, message))
        return 1


def test_mesh_packer_round_trip(tmp_path: Path) -> None:
    from worker_app.mesh_packer import pack_interactive_surfaces

    points = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float32,
    )
    triangles = np.array([[0, 1, 2], [0, 1, 3]], dtype=np.int32)
    surface = InteractiveSurface(label=1, points=points, triangles=triangles)

    manifest = pack_interactive_surfaces([surface], tmp_path)
    assert manifest["version"] == 1
    assert manifest["total_triangles"] == 2
    assert len(manifest["surfaces"]) == 1

    entry = manifest["surfaces"][0]
    assert entry["label"] == 1
    assert entry["group"] == "Jaws"
    assert entry["vertex_count"] == 4
    assert entry["index_count"] == 6

    raw = (tmp_path / "surfaces.bin").read_bytes()
    assert len(raw) == manifest["total_bytes"]

    unpacked_pts = np.frombuffer(
        raw, dtype="<f4", count=entry["vertex_count"] * 3, offset=entry["vertex_offset"]
    ).reshape(-1, 3)
    unpacked_idx = np.frombuffer(
        raw, dtype="<u4", count=entry["index_count"], offset=entry["index_offset"]
    ).reshape(-1, 3)
    np.testing.assert_allclose(unpacked_pts, points)
    np.testing.assert_array_equal(unpacked_idx, triangles.astype(np.uint32))


def test_worker_executes_dental_job_and_completes_all_phases(tmp_path: Path) -> None:
    sitk = pytest.importorskip("SimpleITK")
    pytest.importorskip("nnunetv2")
    pytest.importorskip("pyvista")

    from worker_app.runner import execute_dental_job

    class FakePredictor:
        def predict_array(self, input_image, properties):
            pred = np.zeros(input_image.shape[1:], dtype=np.uint8)
            pred[3:11, 3:11, 3:11] = 1
            return pred

    # Prepare shared volume directory as the API would
    volume_id = "vol_test_1"
    vol_dir = tmp_path / "volumes" / volume_id
    vol_dir.mkdir(parents=True)

    image = sitk.GetImageFromArray(np.zeros((16, 16, 16), dtype=np.int16))
    image.SetSpacing((0.5, 0.5, 0.5))
    sitk.WriteImage(image, str(vol_dir / "original.nii.gz"), True)
    sitk.WriteImage(image, str(vol_dir / "model_ras.nii.gz"), True)
    (vol_dir / "meta.json").write_text(
        json.dumps(
            {
                "volume_id": volume_id,
                "case_id": "synthetic_case",
                "shape_zyx": [16, 16, 16],
                "metadata": {
                    "source_format": "NIfTI",
                    "size_xyz": [16, 16, 16],
                    "spacing_xyz": [0.5, 0.5, 0.5],
                    "orientation": "RAS",
                    "intensity_min": 0.0,
                    "intensity_max": 0.0,
                    "intensity_p01": 0.0,
                    "intensity_p99": 0.0,
                    "voxel_count": 4096,
                },
                "warnings": [],
            }
        ),
        encoding="utf-8",
    )

    fake_redis = FakeRedis()
    job_id = "job_test_1"
    fake_redis.set(
        f"tf3:job:{job_id}:state",
        json.dumps(
            {
                "job_id": job_id,
                "task_id": "dental",
                "volume_id": volume_id,
                "case_id": "synthetic_case",
                "status": "queued",
                "created_at": "2026-01-01T00:00:00Z",
                "updated_at": "2026-01-01T00:00:00Z",
                "phases": [
                    {"id": "ingestion", "label": "Volume Ingestion", "short_label": "Ingestion", "description": "", "status": "completed", "duration_seconds": None, "detail": None},
                    {"id": "model_loading", "label": "Model Loading", "short_label": "Model", "description": "", "status": "pending", "duration_seconds": None, "detail": None},
                    {"id": "preprocessing", "label": "Preprocessing", "short_label": "Preprocess", "description": "", "status": "pending", "duration_seconds": None, "detail": None},
                    {"id": "inference", "label": "3D Inference", "short_label": "Inference", "description": "", "status": "pending", "duration_seconds": None, "detail": None},
                    {"id": "postprocessing", "label": "Postprocessing", "short_label": "Postprocess", "description": "", "status": "pending", "duration_seconds": None, "detail": None},
                    {"id": "reconstruction", "label": "3D Reconstruction", "short_label": "3D Surfaces", "description": "", "status": "pending", "duration_seconds": None, "detail": None},
                ],
                "labels": [],
                "run_details": None,
                "has_surfaces": False,
                "has_video": False,
                "error": None,
            }
        ),
    )

    execute_dental_job(
        {"job_id": job_id, "task_id": "dental", "volume_id": volume_id, "render_video": False},
        redis_client=fake_redis,
        shared_data_dir=tmp_path,
        predictor=FakePredictor(),
        checkpoint_sha256="deadbeef1234",
    )

    final_state = json.loads(fake_redis.get(f"tf3:job:{job_id}:state") or "{}")
    assert final_state["status"] == "completed", final_state.get("error")
    assert all(p["status"] == "completed" for p in final_state["phases"])
    assert final_state["has_surfaces"] is True
    assert len(final_state["labels"]) == 1
    assert final_state["labels"][0]["name"] == "Lower jawbone"

    job_dir = tmp_path / "jobs" / job_id
    assert (job_dir / "mask.nii.gz").is_file()
    assert (job_dir / "mask_ras.npy").is_file()
    assert (job_dir / "labels.csv").is_file()
    assert (job_dir / "surfaces_manifest.json").is_file()
    assert (job_dir / "surfaces.bin").is_file()
    assert len(fake_redis.lrange(f"tf3:job:{job_id}:logs", 0, -1)) >= 5
