# Reproducible environment for the Phase 0 2D tracking spike (see README.md).
#
# Known limitation: on Apple Silicon Macs, Docker Desktop runs containers in a
# Linux VM with no GPU/MPS passthrough. The native .venv setup on this machine
# used Apple's MPS GPU acceleration (torch.backends.mps) and was fast; this
# container runs YOLO/mediapipe on CPU only, which is noticeably slower per
# clip. Use the container for reproducibility/portability (e.g. handing this
# off to someone without a Mac, or running on a Linux capture machine later),
# not for day-to-day iteration speed on this machine.
FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libgl1 \
    libglib2.0-0 \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Pinned to the exact versions validated locally (see README.md results) --
# EXCEPT mediapipe, numpy, and opencv: PyPI only publishes linux/arm64
# mediapipe wheels up to 0.10.18 (the mac build used 0.10.35), and that older
# mediapipe requires numpy<2 and an older opencv than the mac build's
# numpy>=2-compatible 5.0.0.93. mediapipe is only used here for the "before"
# baseline comparison against YOLO, not the result being relied on, so this
# version drift is low-stakes -- flagging it in case MediaPipe's own
# behavior/output shape ever changes between versions. numpy/opencv are left
# unpinned (mediapipe pulls its own compatible opencv-contrib-python) so pip
# can resolve versions that satisfy everything.
# Install CPU-only torch/torchvision first, from PyTorch's own CPU wheel
# index. Without this, pip pulls the default CUDA-enabled torch build (even
# on linux/arm64) along with several GB of unused nvidia-*-cuXX packages --
# dead weight since this container has no GPU access anyway (see top-of-file
# note on Docker Desktop/Mac GPU passthrough).
RUN pip install --no-cache-dir torch==2.13.0 torchvision==0.28.0 \
    --index-url https://download.pytorch.org/whl/cpu

RUN pip install --no-cache-dir \
    mediapipe==0.10.18 \
    ultralytics==8.4.94 \
    yt-dlp==2026.7.4 \
    lap==0.5.13

# Pre-fetch model weights at build time so the image is usable offline
# afterwards (only yt-dlp needs network access at container runtime, to
# download source videos).
RUN curl -sL -o pose_landmarker_full.task \
    https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task
RUN python -c "from ultralytics import YOLO; YOLO('yolo11x-pose.pt')"

COPY track_2person.py track_2person_yolo.py export_keypoints.py ./

ENTRYPOINT ["/bin/bash"]
