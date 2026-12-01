from __future__ import annotations

import hashlib

import numpy as np
import streamlit as st

from tf3_demo.config import DemoConfig
from tf3_demo.io import (
    VolumeInputError,
    image_array_zyx,
    load_nifti_volume,
    load_uploaded_volume,
    output_filenames,
)
from tf3_demo.pipeline import (
    friendly_error_message,
    get_cached_predictor,
    label_legend_csv,
    segment_loaded_volume,
)
from tf3_demo.predictor import CheckpointError, RuntimePrerequisiteError
from tf3_demo.render import (
    STRUCTURE_GROUPS,
    RenderingError,
    build_interactive_figure,
    draw_crosshair,
    extract_interactive_surfaces,
    overlay_slice,
    radiological_mpr_slices,
    structure_group,
)


st.set_page_config(
    page_title="ToothFairy3 CBCT Segmentation",
    page_icon="🦷",
    layout="wide",
)

config = DemoConfig()
config.ensure_runtime_dirs()

BUILT_IN_SAMPLES = (
    (
        "F-009 · broad anatomy",
        "ToothFairy3F_009_0000.nii.gz",
    ),
    (
        "F-020 · crowns and implant",
        "ToothFairy3F_020_0000.nii.gz",
    ),
    (
        "F-004 · bridge and wisdom teeth",
        "ToothFairy3F_004_0000.nii.gz",
    ),
)

st.markdown(
    """
    <style>
    .block-container {padding-top: 2rem; padding-bottom: 3rem;}
    [data-testid="stMetric"] {
        background: rgba(22, 31, 42, 0.55);
        border: 1px solid rgba(128, 154, 179, 0.18);
        border-radius: 0.75rem;
        padding: 0.75rem 1rem;
    }
    [data-testid="stImage"] img {border-radius: 0.55rem;}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner=False)
def cached_model():
    return get_cached_predictor(config)


def upload_digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sample_digest(path) -> str:
    stat = path.stat()
    identity = f"{path.resolve()}:{stat.st_size}:{stat.st_mtime_ns}"
    return hashlib.sha256(identity.encode()).hexdigest()


def show_slice_explorer(volume, result, opacity: float, key_prefix: str) -> None:
    # Model space is canonical RAS. The extraction helper then arranges each
    # plane explicitly in radiological screen convention.
    ct = np.asarray(image_array_zyx(volume.model_image))
    mask = np.asarray(image_array_zyx(result.mask_ras_image)) if result is not None else None

    window_columns = st.columns([1.2, 1, 1, 1])
    preset = window_columns[0].selectbox(
        "Intensity window",
        ("Auto (whole volume)", "Dental bone", "Soft tissue", "Custom"),
        key=f"{key_prefix}_window_preset",
        help="Windowing changes only the display brightness, never the model input.",
    )
    auto_window = (volume.metadata.intensity_p01, volume.metadata.intensity_p99)
    if preset == "Dental bone":
        intensity_window = (-500.0, 3000.0)
    elif preset == "Soft tissue":
        intensity_window = (-160.0, 240.0)
    elif preset == "Custom":
        default_center = float(sum(auto_window) / 2)
        default_width = max(1.0, float(auto_window[1] - auto_window[0]))
        center = window_columns[1].number_input(
            "Window center",
            value=default_center,
            key=f"{key_prefix}_window_center",
        )
        width = window_columns[2].number_input(
            "Window width",
            min_value=1.0,
            value=default_width,
            key=f"{key_prefix}_window_width",
        )
        intensity_window = (float(center - width / 2), float(center + width / 2))
    else:
        intensity_window = auto_window
    show_crosshair = window_columns[3].toggle(
        "Linked crosshair",
        value=True,
        key=f"{key_prefix}_crosshair",
    )

    position_columns = st.columns(3)
    z = position_columns[0].slider(
        "Axial position (I → S)",
        0,
        ct.shape[0] - 1,
        ct.shape[0] // 2,
        key=f"{key_prefix}_z",
    )
    y = position_columns[1].slider(
        "Coronal position (P → A)",
        0,
        ct.shape[1] - 1,
        ct.shape[1] // 2,
        key=f"{key_prefix}_y",
    )
    x = position_columns[2].slider(
        "Sagittal position (L → R)",
        0,
        ct.shape[2] - 1,
        ct.shape[2] // 2,
        key=f"{key_prefix}_x",
    )
    columns = st.columns(3)
    ct_slices = radiological_mpr_slices(ct, z, y, x)
    mask_slices = None if mask is None else radiological_mpr_slices(mask, z, y, x)
    for index, (column, plane) in enumerate(zip(columns, ct_slices)):
        column.markdown(f"**{plane.plane}**")
        segmentation = None if mask_slices is None else mask_slices[index].image
        rendered = overlay_slice(plane.image, segmentation, opacity, intensity_window)
        if show_crosshair:
            rendered = draw_crosshair(rendered, plane.crosshair_row, plane.crosshair_column)
        column.image(
            rendered,
            width="stretch",
        )
        column.caption(plane.directions)
    st.caption(
        "Radiological multiplanar reconstruction from the temporary RAS model-space copy · "
        "cyan and yellow lines mark the same voxel position in all three planes."
    )


def interactive_surfaces(result, digest: str):
    if st.session_state.get("interactive_surface_digest") != digest:
        with st.spinner("Building decimated anatomy surfaces for the browser…"):
            st.session_state["interactive_surfaces"] = extract_interactive_surfaces(
                result.mask_ras_image,
                config,
            )
            st.session_state["interactive_surface_digest"] = digest
    return st.session_state["interactive_surfaces"]


def show_interactive_viewer(result, digest: str) -> None:
    surfaces = interactive_surfaces(result, digest)
    available_groups = [
        group
        for group in STRUCTURE_GROUPS
        if any(structure_group(surface.label) == group for surface in surfaces)
    ]
    default_groups = [
        group
        for group in ("Jaws", "Teeth", "Canals", "Restorations")
        if group in available_groups
    ]
    surface_labels = {int(surface.label) for surface in surfaces}
    control_columns = st.columns([1.2, 2.2])
    focus_options = [
        None,
        *[item.value for item in result.labels if item.value in surface_labels],
    ]
    label_names = {item.value: item.name for item in result.labels}
    focus_label = control_columns[0].selectbox(
        "Focus structure",
        focus_options,
        format_func=lambda value: "All selected structures" if value is None else label_names[value],
        key=f"{digest}_focus_structure",
        help="Choose one structure to isolate it. Return to All to use the group controls and legend.",
    )
    selected_groups = control_columns[1].multiselect(
        "Structure groups",
        available_groups,
        default=default_groups,
        disabled=focus_label is not None,
        key=f"{digest}_structure_groups",
    )
    if focus_label is None and not selected_groups:
        st.info("Select at least one structure group to display the 3D anatomy.")
        return
    figure = build_interactive_figure(
        surfaces,
        selected_groups=selected_groups,
        focus_label=focus_label,
    )
    st.plotly_chart(
        figure,
        width="stretch",
        config={
            "displaylogo": False,
            "scrollZoom": True,
            "responsive": True,
        },
    )
    st.caption(
        "Drag to rotate · scroll to zoom · right-drag to pan · click a legend item to hide or show a structure · double-click it to isolate it."
    )


st.title("ToothFairy3 CBCT Segmentation")
st.caption("Automatic pretrained ToothFairy3 inference with linked slice views and interactive 3D anatomy")

with st.sidebar:
    st.header("Input")
    released_checkpoint = config.totalseg_model_dir / "fold_0/checkpoint_final.pth"
    if not released_checkpoint.is_file():
        st.error(
            "Released ToothFairy3 model not downloaded. Run scripts/download_totalseg_model.py."
        )
    try:
        import torch

        if not torch.cuda.is_available():
            st.error("CUDA is unavailable. A working NVIDIA host driver is required for inference.")
        else:
            gpu = torch.cuda.get_device_properties(0)
            vram_gib = gpu.total_memory / 1024**3
            if vram_gib < config.min_vram_gib:
                st.error(
                    f"{gpu.name} has {vram_gib:.1f} GiB VRAM; "
                    f"at least {config.min_vram_gib:.0f} GiB is required."
                )
            else:
                st.success(f"CUDA ready: {gpu.name} ({vram_gib:.1f} GiB)")
    except Exception as exc:
        st.error(f"CUDA runtime could not be inspected: {exc}")
    available_samples = {
        label: config.sample_images_dir / filename
        for label, filename in BUILT_IN_SAMPLES
        if (config.sample_images_dir / filename).is_file()
    }
    source_options = ("Built-in sample", "Upload") if available_samples else ("Upload",)
    input_source = st.radio(
        "Volume source",
        source_options,
        horizontal=True,
        help="The built-in examples are broad-field ToothFairy3 F cases.",
    )
    selected_sample = None
    uploaded = None
    if input_source == "Built-in sample":
        sample_label = st.selectbox("Full-volume example", tuple(available_samples))
        selected_sample = available_samples[sample_label]
        st.caption(
            "F cases have the dataset's broader field of view and complete upper-tooth "
            "segmentations. The app still runs a fresh prediction."
        )
    else:
        uploaded = st.file_uploader(
            "CBCT volume",
            type=["nii", "gz", "zip"],
            help="Upload one .nii/.nii.gz volume or a ZIP containing exactly one DICOM series.",
        )
    opacity = st.slider("Mask opacity", 0.0, 1.0, 0.55, 0.05)
    st.divider()
    st.caption(
        f"Expected runtime: CUDA GPU with at least {config.min_vram_gib:.0f} GiB VRAM · "
        f"up to {config.patch_batch_size} patches per GPU forward · "
        f"GPU logit-resampling chunks of {config.logit_chunk_size}, both with automatic OOM fallback."
    )

if selected_sample is not None:
    digest = sample_digest(selected_sample)
elif uploaded is not None:
    raw_upload = uploaded.getvalue()
    digest = upload_digest(raw_upload)
else:
    st.info("Select a built-in sample or upload a CBCT volume to inspect it and enable segmentation.")
    st.stop()

if st.session_state.get("input_digest") != digest:
    for state_key in (
        "segmentation_result",
        "interactive_surfaces",
        "interactive_surface_digest",
    ):
        st.session_state.pop(state_key, None)
    try:
        with st.spinner("Reading and validating CBCT volume…"):
            if selected_sample is not None:
                st.session_state["loaded_volume"] = load_nifti_volume(selected_sample, config)
            else:
                st.session_state["loaded_volume"] = load_uploaded_volume(
                    uploaded.name,
                    raw_upload,
                    config,
                )
        st.session_state["input_digest"] = digest
    except (VolumeInputError, RuntimeError) as exc:
        st.error(str(exc))
        st.stop()

volume = st.session_state["loaded_volume"]
result = st.session_state.get("segmentation_result")
filenames = output_filenames(volume.case_id)

metadata = volume.metadata
metric_columns = st.columns(5)
metric_columns[0].metric("Dimensions", " × ".join(str(value) for value in metadata.size_xyz))
metric_columns[1].metric("Spacing (mm)", " × ".join(f"{value:.3f}" for value in metadata.spacing_xyz))
metric_columns[2].metric("Uploaded orientation", metadata.orientation)
metric_columns[3].metric("Model orientation", "RAS")
metric_columns[4].metric("Input", metadata.source_format)
st.caption(
    f"Intensity range {metadata.intensity_min:.0f} to {metadata.intensity_max:.0f}; "
    f"1st–99th percentile {metadata.intensity_p01:.0f} to {metadata.intensity_p99:.0f}."
)
for warning in volume.warnings:
    st.warning(warning)

if result is None:
    st.subheader("CBCT slice explorer")
    show_slice_explorer(volume, None, opacity, digest[:12])
    if st.button("Run segmentation", type="primary", use_container_width=True):
        try:
            with st.status("Preparing ToothFairy3 inference…", expanded=True) as status:
                st.write("Validating CUDA and loading the released 77-class checkpoint")
                predictor, checkpoint_hash = cached_model()
                st.write(
                    f"Running 0.5 mm nnU-Net preprocessing and sliding-window inference "
                    f"with patch batches up to {config.patch_batch_size}"
                )
                st.write("Resampling model logits and selecting labels on the GPU when geometry permits")
                result = segment_loaded_volume(
                    volume,
                    config=config,
                    predictor=predictor,
                    checkpoint_sha256=checkpoint_hash,
                    render_video=True,
                )
                st.write("Restoring geometry, exporting NIfTI, and encoding the 3D turntable")
                st.session_state["segmentation_result"] = result
                status.update(label="Segmentation complete", state="complete", expanded=False)
            st.rerun()
        except (CheckpointError, RuntimePrerequisiteError, RenderingError, RuntimeError) as exc:
            st.error(friendly_error_message(exc))
    st.stop()

slice_tab, anatomy_tab, results_tab = st.tabs(
    ("Slice explorer", "Interactive 3D anatomy", f"Results · {len(result.labels)} structures")
)

with slice_tab:
    st.subheader("CBCT and segmentation overlay")
    show_slice_explorer(volume, result, opacity, digest[:12])

with anatomy_tab:
    st.subheader("Interactive colored segmentation")
    try:
        show_interactive_viewer(result, digest)
    except RenderingError as exc:
        st.error(str(exc))
    with st.expander("Turntable video and MP4 export"):
        st.video(
            result.video_mp4_bytes,
            format="video/mp4",
            autoplay=True,
            muted=True,
            loop=True,
            width="stretch",
        )

with results_tab:
    st.subheader("Detected structures")
    rows = [
        {
            "Label": item.value,
            "Structure": item.name,
            "Voxels": item.voxels,
            "Volume (mm³)": round(item.volume_mm3, 2),
            "Color": item.color,
        }
        for item in result.labels
    ]
    st.dataframe(rows, hide_index=True, width="stretch")

    download_columns = st.columns(3)
    download_columns[0].download_button(
        "Download segmentation (.nii.gz)",
        data=result.mask_nifti_bytes,
        file_name=filenames["mask"],
        mime="application/gzip",
        use_container_width=True,
    )
    download_columns[1].download_button(
        "Download turntable (.mp4)",
        data=result.video_mp4_bytes,
        file_name=filenames["video"],
        mime="video/mp4",
        use_container_width=True,
    )
    download_columns[2].download_button(
        "Download label legend (.csv)",
        data=label_legend_csv(result.labels),
        file_name=filenames["legend"],
        mime="text/csv",
        use_container_width=True,
    )

    with st.expander("Run details"):
        st.json(
            {
                "timings_seconds": {
                    key: round(value, 3) for key, value in result.timings_seconds.items()
                },
                "peak_vram_mib": round(result.peak_vram_mib, 1),
                "patch_batch_size": result.patch_batch_size,
                "logit_resample_device": result.logit_resample_device,
                "logit_chunk_size": result.logit_chunk_size,
                "model_sha256": result.checkpoint_sha256,
            }
        )
