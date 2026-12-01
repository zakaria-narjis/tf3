from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import numpy as np

from tf3_demo.labels import CHALLENGE_LABEL_COLORS, CHALLENGE_LABEL_NAMES
from tf3_demo.render import InteractiveSurface, STRUCTURE_GROUPS, _surface_opacity, structure_group


def pack_interactive_surfaces(
    surfaces: Iterable[InteractiveSurface],
    output_dir: Path,
) -> dict:
    """Serialize decimated 3D surfaces into a compact binary buffer + JSON manifest.

    Binary layout (surfaces.bin):
      For each surface sequentially (all 4-byte aligned):
        - positions: float32[vertex_count * 3] (little-endian)
        - indices:   uint32[triangle_count * 3] (little-endian)
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    bin_path = output_dir / "surfaces.bin"
    manifest_path = output_dir / "surfaces_manifest.json"

    surface_entries: list[dict] = []
    chunks: list[bytes] = []
    byte_offset = 0

    min_bounds = np.array([np.inf, np.inf, np.inf], dtype=np.float64)
    max_bounds = np.array([-np.inf, -np.inf, -np.inf], dtype=np.float64)
    total_triangles = 0

    for surface in surfaces:
        points = np.ascontiguousarray(surface.points, dtype="<f4")
        triangles = np.ascontiguousarray(surface.triangles, dtype="<u4")
        if points.size == 0 or triangles.size == 0:
            continue

        min_bounds = np.minimum(min_bounds, points.min(axis=0))
        max_bounds = np.maximum(max_bounds, points.max(axis=0))

        pos_bytes = points.tobytes()
        pos_offset = byte_offset
        byte_offset += len(pos_bytes)
        chunks.append(pos_bytes)

        idx_bytes = triangles.tobytes()
        idx_offset = byte_offset
        byte_offset += len(idx_bytes)
        chunks.append(idx_bytes)

        label = int(surface.label)
        color = CHALLENGE_LABEL_COLORS.get(label, (255, 255, 255))
        hex_color = f"#{color[0]:02X}{color[1]:02X}{color[2]:02X}"
        tri_count = int(triangles.shape[0])
        total_triangles += tri_count

        surface_entries.append(
            {
                "label": label,
                "name": CHALLENGE_LABEL_NAMES.get(label, f"Label {label}"),
                "group": structure_group(label),
                "color": hex_color,
                "rgb": [int(color[0]), int(color[1]), int(color[2])],
                "default_opacity": float(_surface_opacity(label)),
                "vertex_offset": pos_offset,
                "vertex_count": int(points.shape[0]),
                "index_offset": idx_offset,
                "index_count": tri_count * 3,
                "triangle_count": tri_count,
            }
        )

    if not surface_entries:
        min_bounds = np.zeros(3, dtype=np.float64)
        max_bounds = np.ones(3, dtype=np.float64)

    center = ((min_bounds + max_bounds) / 2.0).tolist()
    extent = (max_bounds - min_bounds).tolist()

    manifest = {
        "version": 1,
        "groups": list(STRUCTURE_GROUPS),
        "default_groups": ["Jaws", "Teeth", "Canals", "Restorations"],
        "total_bytes": byte_offset,
        "total_triangles": total_triangles,
        "bounds": {
            "min": min_bounds.tolist(),
            "max": max_bounds.tolist(),
            "center": center,
            "extent": extent,
        },
        "surfaces": surface_entries,
    }

    with bin_path.open("wb") as handle:
        for chunk in chunks:
            handle.write(chunk)
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    return manifest
