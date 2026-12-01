# ToothFairy3 pretrained inference demo

Standalone Streamlit demo for automatic maxillofacial CBCT segmentation using
TotalSegmentator 2.11's released `teeth` model
(`Dataset113_ToothFairy3`). No training dataset or user-supplied checkpoint is
required.

## Model

The released model is based on the 532-case ToothFairy3 dataset and provides
77 foreground structures: jaws, inferior alveolar canals, maxillary sinuses,
pharynx, dental work, 32 individual teeth, incisive/lingual canals, and 32
individual pulp classes. It uses nnU-Net 2.6.2 with a 0.5 mm inference grid.

The official model and label list are documented by
[TotalSegmentator](https://github.com/wasserth/TotalSegmentator), and the
221 MB checkpoint archive is published in its
[GitHub releases](https://github.com/wasserth/TotalSegmentator/releases).

## Web Platform (Docker Compose)

The redesigned multi-service web platform separates the CPU API, CUDA GPU worker, Redis queue/event bus, and Apple-inspired React + Three.js frontend into independent containers:

- **`api/`** (`api/Dockerfile`): Lightweight CPU-only FastAPI backend handling uploads, built-in samples, radiological 2D MPR slice rendering, SSE event streaming, and downloads.
- **`worker/`** (`worker/Dockerfile`): Dedicated CUDA 12.4 GPU worker running TotalSegmentator ToothFairy3 inference, 3D surface extraction, and H.264 turntable rendering.
- **`frontend/`** (`frontend/Dockerfile`): React + TypeScript + Three.js web interface served by Nginx with `/api` proxying, collapsible task sidebar, live phase progress rectangles, interactive 3D anatomy & MPR viewers, and a minimizable real-time log console.

Start the full stack:

```bash
docker compose up --build
```

- Web UI: `http://localhost:3000` (override with `TF3_FRONTEND_PORT`)
- API: `http://localhost:8000` (override with `TF3_API_PORT`)

Ensure the released ToothFairy3 checkpoint is downloaded to `.runtime/totalsegmentator/` first (`conda run -n tf3-demo python scripts/download_totalseg_model.py`).

## Setup and run (Legacy Streamlit Demo)

```bash
bash scripts/setup_env.sh
bash scripts/run_demo.sh
```

Sliding-window inference batches up to four patches per network forward by
default while preserving nnU-Net's original Gaussian overlap accumulation.
If a CUDA allocation fails, the same volume is restarted automatically with
batch 2 and then batch 1. Override the maximum before starting the server:

```bash
TF3_PATCH_BATCH_SIZE=2 bash scripts/run_demo.sh
```

Any positive integer is accepted. The effective batch is capped by the number
of patches in the volume, and overly large values can be slower or exhaust
VRAM before the automatic fallback retries. Compare the inference timing and
actual batch reported under **Run details**. Patch batching does not change the
0.5 tile step or model input.

The final 78-channel resample-before-argmax conversion runs on CUDA in chunks
of eight channels by default, avoiding nnU-Net's slow per-channel CPU resize.
Set another positive chunk size with:

```bash
TF3_LOGIT_CHUNK_SIZE=16 bash scripts/run_demo.sh
```

Chunking changes peak memory, not the interpolation or argmax order. CUDA OOM
reduces the chunk automatically. Anisotropic cases that require nnU-Net's
separate-axis interpolation use the original CPU converter for correctness.

`setup_env.sh` installs TotalSegmentator 2.11.0 and downloads the released
checkpoint to the ignored `.runtime/totalsegmentator/` folder. To download or
validate only the model:

```bash
conda run -n tf3-demo python scripts/download_totalseg_model.py
```

The app opens at `http://localhost:8501` by default. It accepts:

- one of three broad-field ToothFairy3 `F` examples read directly from
  `/scratch/narjis/ToothFairy3/imagesTr`;
- one `.nii` or `.nii.gz` scalar 3D CBCT volume; or
- one `.zip` containing exactly one DICOM image series.

The default built-in case is `ToothFairy3F_009`, selected for its broad
anatomical coverage. Set `TF3_SAMPLE_IMAGES_DIR` before launching the app if
the ToothFairy3 `imagesTr` directory is mounted elsewhere. If no configured
sample is available, the app falls back to upload-only mode.

Use original CT/CBCT intensities rather than a screenshot, mesh, or normalized
display export. The result is a geometry-preserving NIfTI label mask, label
legend, synchronized orthogonal overlays, an interactive mouse-controlled 3D
surface viewer, and a looping H.264 turntable video. The slice explorer uses a
temporary RAS model-space copy displayed in radiological convention and
includes dental-bone/soft-tissue window presets, crosshairs, and adjustable
mask opacity. DICOM SEG export is not implemented.

The metadata banner distinguishes the orientation encoded by the uploaded
image header from the temporary model-space orientation. The released model's
nnU-Net plans specify `NibabelIOWithReorient`, which canonicalizes model input
to RAS. The viewer then flips the displayed axes into an explicitly labelled
radiological convention; the exported mask is always restored to the upload's
original voxel grid and orientation.

## Development checks

```bash
conda run -n tf3-demo pytest -m "not integration"
conda run -n tf3-demo python scripts/verify_runtime.py
```

The runtime verifier checks CUDA, the released model contract and checksum,
nnU-Net imports, headless VTK rendering, and H.264 encoding.
