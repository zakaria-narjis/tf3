from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from tf3_demo.config import DemoConfig
from tf3_demo.labels import CHALLENGE_LABEL_COLORS
from tf3_demo.render import (
    build_interactive_figure,
    colorize_segmentation,
    draw_crosshair,
    extract_interactive_surfaces,
    overlay_slice,
    radiological_mpr_slices,
    render_turntable,
    structure_group,
)


def test_radiological_mpr_has_explicit_anatomical_screen_directions() -> None:
    # RAS model-space axes increase I->S, P->A, and L->R in z-y-x order.
    z, y, x = np.indices((3, 4, 5))
    volume = 100 * z + 10 * y + x
    axial, coronal, sagittal = radiological_mpr_slices(volume, z=1, y=2, x=3)

    assert axial.directions == "Top A · Bottom P · Left R · Right L"
    assert (axial.image[0, 0], axial.image[-1, -1]) == (134, 100)
    assert (axial.crosshair_row, axial.crosshair_column) == (1, 1)

    assert coronal.directions == "Top S · Bottom I · Left R · Right L"
    assert (coronal.image[0, 0], coronal.image[-1, -1]) == (224, 20)
    assert (coronal.crosshair_row, coronal.crosshair_column) == (1, 1)

    assert sagittal.directions == "Top S · Bottom I · Left A · Right P"
    assert (sagittal.image[0, 0], sagittal.image[-1, -1]) == (233, 3)
    assert (sagittal.crosshair_row, sagittal.crosshair_column) == (1, 1)


def _synthetic_mask():
    sitk = pytest.importorskip("SimpleITK")
    array = np.zeros((32, 32, 32), dtype=np.uint8)
    array[5:22, 5:22, 5:22] = 1
    array[11:27, 11:27, 17:27] = 11
    image = sitk.GetImageFromArray(array)
    image.SetSpacing((0.4, 0.4, 0.4))
    return image


def test_colorize_uses_stable_label_palette() -> None:
    segmentation = np.array([[0, 1, 11, 50]], dtype=np.uint8)
    first = colorize_segmentation(segmentation)
    second = colorize_segmentation(segmentation)
    np.testing.assert_array_equal(first, second)
    assert tuple(first[0, 2]) == CHALLENGE_LABEL_COLORS[11]


def test_overlay_uses_explicit_window_and_crosshair() -> None:
    ct = np.array([[0.0, 50.0], [100.0, 200.0]], dtype=np.float32)
    rendered = overlay_slice(ct, None, intensity_window=(0.0, 100.0))
    assert tuple(rendered[0, 0]) == (0, 0, 0)
    assert tuple(rendered[1, 0]) == (255, 255, 255)
    marked = draw_crosshair(rendered, row=0, column=1)
    assert tuple(marked[0, 1]) == (255, 255, 255)


def test_structure_groups_cover_dental_anatomy() -> None:
    assert structure_group(1) == "Jaws"
    assert structure_group(11) == "Teeth"
    assert structure_group(3) == "Canals"
    assert structure_group(5) == "Airways and sinuses"
    assert structure_group(10) == "Restorations"
    assert structure_group(111) == "Pulps"


def test_small_turntable_is_decodable() -> None:
    pytest.importorskip("pyvista")
    imageio = pytest.importorskip("imageio.v2")
    config = replace(
        DemoConfig(),
        render_frames=4,
        render_width=128,
        render_height=96,
        max_render_dimension=64,
    )
    video = render_turntable(_synthetic_mask(), config)
    assert len(video) > 1024
    with __import__("tempfile").NamedTemporaryFile(suffix=".mp4") as output:
        output.write(video)
        output.flush()
        reader = imageio.get_reader(output.name)
        frames = [frame for frame in reader]
        reader.close()
    assert len(frames) == 4
    assert frames[0].shape[:2] == (96, 128)
    differences = [
        float(np.mean(np.abs(frame.astype(np.int16) - frames[0].astype(np.int16))))
        for frame in frames[1:]
    ]
    assert max(differences) > 1.0, "Turntable frames are frozen"


def test_interactive_surface_figure_has_hideable_meshes() -> None:
    pytest.importorskip("pyvista")
    pytest.importorskip("plotly")
    config = replace(
        DemoConfig(),
        max_interactive_dimension=64,
        max_interactive_faces=10_000,
    )
    surfaces = extract_interactive_surfaces(_synthetic_mask(), config)
    figure = build_interactive_figure(surfaces, selected_groups=("Jaws", "Teeth"))
    assert {trace.type for trace in figure.data} == {"mesh3d"}
    assert {trace.name for trace in figure.data} == {"Lower jawbone", "Tooth FDI 11"}
    assert figure.layout.scene.aspectmode == "data"


@pytest.mark.integration
def test_acceptance_turntable_has_72_hd_frames() -> None:
    pytest.importorskip("pyvista")
    imageio = pytest.importorskip("imageio.v2")
    video = render_turntable(_synthetic_mask(), DemoConfig())
    with __import__("tempfile").NamedTemporaryFile(suffix=".mp4") as output:
        output.write(video)
        output.flush()
        reader = imageio.get_reader(output.name)
        frames = [frame for frame in reader]
        reader.close()
    assert len(frames) == 72
    assert frames[0].shape[:2] == (720, 1280)
