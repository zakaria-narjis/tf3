FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    PYVISTA_OFF_SCREEN=true \
    DEBIAN_FRONTEND=noninteractive

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libgl1 \
    libegl1 \
    libglx-mesa0 \
    libosmesa6 \
    libxrender1 \
    libxext6 \
    libxcursor1 \
    libxft2 \
    libxinerama1 \
    libgomp1 \
    xvfb \
    && rm -rf /var/lib/apt/lists/*

COPY worker/constraints.txt /tmp/constraints.txt
COPY worker/requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -c /tmp/constraints.txt -r /tmp/requirements.txt

COPY tf3_demo /app/tf3_demo
COPY worker/worker_app /app/worker_app

CMD ["python", "-m", "worker_app.main"]
