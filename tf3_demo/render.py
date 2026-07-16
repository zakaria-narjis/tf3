from __future__ import annotations

import math
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np

from .config import DemoConfig
from .io import image_array_zyx
from .labels import CHALLENGE_LABEL_COLORS, CHALLENGE_LABEL_NAMES


class RenderingError(RuntimeError):
    pass


@dataclass(frozen=True)
class InteractiveSurface:
    """Browser-friendly triangular surface extracted from one label."""

    label: int
    points: np.ndarray
    triangles: np.ndarray


@dataclass(frozen=True)
class RadiologicalSlice:
    """One MPR plane arranged using conventional clinical screen directions."""

    plane: str
    image: np.ndarray
    crosshair_row: int
    crosshair_column: int
    directions: str


STRUCTURE_GROUPS = (
    "Jaws",
    "Teeth",
    "Canals",
    "Restorations",
    "Pulps",
    "Airways and sinuses",
)


def radiological_mpr_slices(
    array_zyx: np.ndarray,
    z: int,
    y: int,
    x: int,
) -> tuple[RadiologicalSlice, RadiologicalSlice, RadiologicalSlice]:
    """Extract RAS model-space slices in radiological screen convention.

    A RAS array increases I->S, P->A, and L->R along z, y, and x.
    Flipping both displayed axes gives the familiar clinical presentation:
    superior/anterior at the top where applicable and patient-right on the
    screen-left of axial and coronal views.
    """

    array = np.asarray(array_zyx)
    if array.ndim != 3:
        raise ValueError(f"Expected a 3D z-y-x array, got {array.ndim} dimensions")
    nz, ny, nx = array.shape
    if not (0 <= z < nz and 0 <= y < ny and 0 <= x < nx):
        raise IndexError("MPR position is outside the volume")
    return (
        RadiologicalSlice(
            "Axial",
            np.flip(array[z, :, :], axis=(0, 1)),
            ny - 1 - y,
            nx - 1 - x,
            "Top A · Bottom P · Left R · Right L",
        ),
        RadiologicalSlice(
            "Coronal",
            np.flip(array[:, y, :], axis=(0, 1)),
            nz - 1 - z,
            nx - 1 - x,
            "Top S · Bottom I · Left R · Right L",
        ),
        RadiologicalSlice(
            "Sagittal",
            np.flip(array[:, :, x], axis=(0, 1)),
            nz - 1 - z,
            ny - 1 - y,
            "Top S · Bottom I · Left A · Right P",
        ),
    )


def structure_group(label: int) -> str:
    label = int(label)
    if label in (1, 2):
        return "Jaws"
    if label in (3, 4, 51, 52, 53, 103, 104, 105):
        return "Canals"
    if label in (5, 6, 7):
        return "Airways and sinuses"
    if label in (8, 9, 10):
        return "Restorations"
    if label == 50 or 111 <= label <= 148:
        return "Pulps"
    return "Teeth"


def _downsample_for_rendering(
    array_zyx: np.ndarray,
    spacing_xyz: tuple[float, float, float],
    max_dimension: int,
) -> tuple[np.ndarray, tuple[float, float, float]]:
    maximum = max(array_zyx.shape)
    step = max(1, math.ceil(maximum / max_dimension))
    if step == 1:
        return np.asarray(array_zyx), spacing_xyz
    downsampled = np.asarray(array_zyx)[::step, ::step, ::step]
    return downsampled, tuple(value * step for value in spacing_xyz)


def _surface_meshes(mask_image: object, config: DemoConfig):
    try:
        import pyvista as pv
    except ImportError as exc:  # pragma: no cover - dependency diagnostic
        raise RenderingError("PyVista and VTK are required for 3D rendering") from exc

    mask = np.asarray(image_array_zyx(mask_image), dtype=np.uint8)
    mask, spacing = _downsample_for_rendering(
        mask,
        tuple(float(value) for value in mask_image.GetSpacing()),
        config.max_render_dimension,
    )
    labels = [int(value) for value in np.unique(mask) if int(value) != 0]
    if not labels:
        raise RenderingError("The segmentation is empty; no 3D surface can be rendered")

    grid = pv.ImageData()
    grid.dimensions = mask.shape[::-1]
    grid.spacing = spacing
    grid.origin = tuple(float(value) for value in mask_image.GetOrigin())
    direction = np.asarray(mask_image.GetDirection(), dtype=float).reshape(3, 3)
    if hasattr(grid, "direction_matrix"):
        grid.direction_matrix = direction
    meshes: list[tuple[int, object]] = []
    for label in labels:
        binary = np.asarray(mask == label, dtype=np.uint8)
        if int(binary.sum()) < 8:
            continue
        grid.point_data["binary"] = binary.ravel(order="C")
        try:
            surface = grid.contour([0.5], scalars="binary", method="flying_edges")
        except (RuntimeError, ValueError):
            surface = grid.contour([0.5], scalars="binary")
        if surface.n_points == 0 or surface.n_cells == 0:
            continue
        try:
            surface = surface.smooth(
                n_iter=12,
                relaxation_factor=0.08,
                feature_smoothing=False,
                boundary_smoothing=True,
            )
        except (RuntimeError, ValueError):
            pass
        meshes.append((label, surface))
    if not meshes:
        raise RenderingError("No renderable foreground surfaces were extracted")

    total_cells = sum(mesh.n_cells for _, mesh in meshes)
    if total_cells > config.max_render_faces:
        target_ratio = config.max_render_faces / total_cells
        reduction = min(0.95, max(0.0, 1.0 - target_ratio))
        reduced: list[tuple[int, object]] = []
        for label, mesh in meshes:
            try:
                mesh = mesh.decimate_pro(reduction, preserve_topology=True)
            except (RuntimeError, ValueError):
                pass
            reduced.append((label, mesh))
        meshes = reduced
    return meshes


def extract_interactive_surfaces(
    mask_image: object,
    config: DemoConfig | None = None,
) -> list[InteractiveSurface]:
    """Extract a bounded set of triangular meshes for browser rendering."""

    from dataclasses import replace

    config = DemoConfig() if config is None else config
    interactive_config = replace(
        config,
        max_render_dimension=config.max_interactive_dimension,
        max_render_faces=config.max_interactive_faces,
    )
    surfaces: list[InteractiveSurface] = []
    for label, mesh in _surface_meshes(mask_image, interactive_config):
        triangular = mesh.triangulate()
        packed_faces = np.asarray(triangular.faces, dtype=np.int64)
        if packed_faces.size == 0 or packed_faces.size % 4:
            continue
        packed_faces = packed_faces.reshape(-1, 4)
        packed_faces = packed_faces[packed_faces[:, 0] == 3]
        if packed_faces.size == 0:
            continue
        surfaces.append(
            InteractiveSurface(
                label=int(label),
                points=np.asarray(triangular.points, dtype=np.float32),
                triangles=np.asarray(packed_faces[:, 1:4], dtype=np.int32),
            )
        )
    if not surfaces:
        raise RenderingError("No renderable surfaces were extracted for the interactive viewer")
    return surfaces


def _surface_opacity(label: int) -> float:
    if label in (1, 2):
        return 0.34
    if label in (5, 6):
        return 0.26
    if label == 7:
        return 0.20
    return 1.0


def build_interactive_figure(
    surfaces: Iterable[InteractiveSurface],
    *,
    selected_groups: Iterable[str] | None = None,
    focus_label: int | None = None,
):
    """Build a Plotly WebGL figure with one hideable trace per structure."""

    try:
        import plotly.graph_objects as go
    except ImportError as exc:  # pragma: no cover - dependency diagnostic
        raise RenderingError("Plotly is required for the interactive 3D viewer") from exc

    selected = set(STRUCTURE_GROUPS if selected_groups is None else selected_groups)
    figure = go.Figure()
    group_seen: set[str] = set()
    for surface in surfaces:
        label = int(surface.label)
        group = structure_group(label)
        if focus_label is not None and label != int(focus_label):
            continue
        if focus_label is None and group not in selected:
            continue
        points = surface.points
        triangles = surface.triangles
        name = CHALLENGE_LABEL_NAMES.get(label, f"Label {label}")
        color = CHALLENGE_LABEL_COLORS.get(label, (255, 255, 255))
        figure.add_trace(
            go.Mesh3d(
                x=points[:, 0],
                y=points[:, 1],
                z=points[:, 2],
                i=triangles[:, 0],
                j=triangles[:, 1],
                k=triangles[:, 2],
                name=name,
                legendgroup=group,
                legendgrouptitle_text=group if group not in group_seen else None,
                color=f"rgb({color[0]},{color[1]},{color[2]})",
                opacity=1.0 if focus_label is not None else _surface_opacity(label),
                flatshading=False,
                lighting={
                    "ambient": 0.42,
                    "diffuse": 0.74,
                    "specular": 0.20,
                    "roughness": 0.58,
                    "fresnel": 0.08,
                },
                lightposition={"x": -500, "y": -700, "z": 900},
                hovertemplate=f"{name}<br>Label {label}<extra></extra>",
                showscale=False,
            )
        )
        group_seen.add(group)

    if not figure.data:
        raise RenderingError("No structures are selected for the interactive viewer")
    figure.update_layout(
        height=720,
        margin={"l": 0, "r": 0, "t": 12, "b": 0},
        paper_bgcolor="#090D12",
        plot_bgcolor="#090D12",
        font={"color": "#E8EEF3"},
        dragmode="orbit",
        uirevision="tf3-interactive-anatomy-v1",
        scene={
            "bgcolor": "#090D12",
            "aspectmode": "data",
            "camera": {
                "eye": {"x": 0.0, "y": -1.85, "z": 0.55},
                "up": {"x": 0.0, "y": 0.0, "z": 1.0},
            },
            "xaxis": {"visible": False},
            "yaxis": {"visible": False},
            "zaxis": {"visible": False},
        },
        legend={
            "bgcolor": "rgba(10,16,23,0.76)",
            "bordercolor": "rgba(255,255,255,0.12)",
            "borderwidth": 1,
            "groupclick": "toggleitem",
            "itemsizing": "constant",
        },
    )
    return figure


def render_turntable(mask_image: object, config: DemoConfig | None = None) -> bytes:
    config = DemoConfig() if config is None else config
    try:
        import imageio.v2 as imageio
        import pyvista as pv
    except ImportError as exc:  # pragma: no cover - dependency diagnostic
        raise RenderingError("PyVista, VTK, and ImageIO are required for turntable rendering") from exc

    meshes = _surface_meshes(mask_image, config)
    plotter = None
    try:
        plotter = pv.Plotter(
            off_screen=True,
            window_size=(config.render_width, config.render_height),
        )
        plotter.set_background("#090D12")
        plotter.enable_anti_aliasing("ssaa")
        for label, mesh in meshes:
            opacity = 0.38 if label in (1, 2, 5, 6, 7) else 1.0
            color = CHALLENGE_LABEL_COLORS.get(label, (255, 255, 255))
            plotter.add_mesh(
                mesh,
                color=tuple(channel / 255 for channel in color),
                opacity=opacity,
                smooth_shading=True,
                specular=0.22,
                specular_power=18,
                name=CHALLENGE_LABEL_NAMES.get(label, str(label)),
            )
        legend_entries = [
            [CHALLENGE_LABEL_NAMES.get(label, str(label)), CHALLENGE_LABEL_COLORS.get(label, (255, 255, 255))]
            for label, _ in meshes
        ]
        plotter.add_legend(
            labels=legend_entries,
            bcolor="#111820",
            border=False,
            size=(0.24, min(0.75, 0.035 * len(legend_entries) + 0.04)),
            face="circle",
        )
        plotter.add_text(
            "ToothFairy3 · pretrained segmentation",
            position="upper_left",
            font_size=11,
            color="#E8EEF3",
        )
        plotter.show(auto_close=False, interactive=False)

        bounds = np.asarray(plotter.bounds, dtype=float).reshape(3, 2)
        center = bounds.mean(axis=1)
        extent = np.maximum(bounds[:, 1] - bounds[:, 0], 1.0)
        radius = float(np.linalg.norm(extent) * 1.25)

        with tempfile.TemporaryDirectory(prefix="tf3_render_") as directory:
            output = Path(directory) / "turntable.mp4"
            with imageio.get_writer(
                output,
                format="FFMPEG",
                mode="I",
                fps=config.render_fps,
                codec="libx264",
                pixelformat="yuv420p",
                quality=7,
                macro_block_size=16,
                ffmpeg_log_level="error",
            ) as writer:
                for frame_index in range(config.render_frames):
                    angle = 2 * math.pi * frame_index / config.render_frames
                    plotter.camera.focal_point = tuple(center)
                    plotter.camera.position = (
                        center[0] + radius * math.cos(angle),
                        center[1] + radius * math.sin(angle),
                        center[2] + radius * 0.20,
                    )
                    plotter.camera.up = (0.0, 0.0, 1.0)
                    # Camera property changes do not reliably invalidate the
                    # off-screen image in every VTK backend. Explicitly redraw
                    # before taking the screenshot so frames do not freeze.
                    plotter.reset_camera_clipping_range()
                    plotter.render()
                    frame = plotter.screenshot(return_img=True)
                    writer.append_data(np.asarray(frame)[..., :3])
            video = output.read_bytes()
        plotter.close()
    except Exception as exc:
        try:
            if plotter is not None:
                plotter.close()
        except Exception:
            pass
        if isinstance(exc, RenderingError):
            raise
        raise RenderingError(
            "Headless 3D rendering failed. Run scripts/verify_runtime.py to check VTK and H.264 support."
        ) from exc

    if len(video) < 1024:
        raise RenderingError("The generated turntable video is unexpectedly empty")
    return video


def colorize_segmentation(segmentation: np.ndarray) -> np.ndarray:
    segmentation = np.asarray(segmentation)
    color = np.zeros((*segmentation.shape, 3), dtype=np.uint8)
    for label in np.unique(segmentation):
        value = int(label)
        if value == 0:
            continue
        color[segmentation == value] = CHALLENGE_LABEL_COLORS.get(value, (255, 255, 255))
    return color


def overlay_slice(
    ct_slice: np.ndarray,
    mask_slice: np.ndarray | None,
    opacity: float = 0.55,
    intensity_window: tuple[float, float] | None = None,
) -> np.ndarray:
    ct_slice = np.asarray(ct_slice, dtype=np.float32)
    if intensity_window is None:
        low, high = (float(value) for value in np.percentile(ct_slice, (1, 99)))
    else:
        low, high = (float(value) for value in intensity_window)
    if high <= low:
        high = low + 1.0
    gray = np.clip((ct_slice - low) / (high - low), 0, 1)
    rgb = np.repeat((gray * 255).astype(np.uint8)[..., None], 3, axis=-1)
    if mask_slice is None:
        return rgb
    mask_slice = np.asarray(mask_slice)
    foreground = mask_slice != 0
    if foreground.any():
        colored = colorize_segmentation(mask_slice)
        rgb[foreground] = (
            (1 - opacity) * rgb[foreground] + opacity * colored[foreground]
        ).astype(np.uint8)
    return rgb


def draw_crosshair(image: np.ndarray, row: int, column: int) -> np.ndarray:
    """Draw a subtle two-color linked-position marker on an RGB slice."""

    output = np.asarray(image, dtype=np.uint8).copy()
    if output.ndim != 3 or output.shape[-1] != 3:
        raise ValueError("Crosshairs require an RGB image")
    row = int(np.clip(row, 0, output.shape[0] - 1))
    column = int(np.clip(column, 0, output.shape[1] - 1))
    thickness = max(1, min(output.shape[:2]) // 350)
    row_slice = slice(max(0, row - thickness + 1), min(output.shape[0], row + thickness))
    column_slice = slice(
        max(0, column - thickness + 1), min(output.shape[1], column + thickness)
    )
    output[row_slice, :, :] = (62, 220, 255)
    output[:, column_slice, :] = (255, 205, 76)
    output[row_slice, column_slice, :] = (255, 255, 255)
    return output
