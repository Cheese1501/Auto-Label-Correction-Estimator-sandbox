# Hugging Face Space (Docker SDK) for the hosted web demo, CPU only. This file is copied to the
# root of the Space by deploy/huggingface_space.py, together with the code it needs.
# The models come from a private model repository (ALCE_MODEL_REPO, read with the HF_TOKEN
# secret) at start-up, or from models/ in the Space when they were uploaded with it.

FROM node:22-slim AS frontend
WORKDIR /frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY frontend/ ./
# the mock dataset of the V3 pages imports the fixture labels at build time
COPY tests/fixtures/bdd/labels.json /tests/fixtures/bdd/labels.json
RUN npm run build

FROM ubuntu:24.04
ENV DEBIAN_FRONTEND=noninteractive PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 YOLO_CONFIG_DIR=/tmp/ultralytics MPLCONFIGDIR=/tmp/matplotlib \
    PATH=/opt/venv/bin:$PATH
RUN apt-get update \
    && apt-get install -y --no-install-recommends python3 python3-venv libgl1 libglib2.0-0 \
       libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && python3 -m venv /opt/venv
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src/ src/
COPY configs/ configs/
RUN pip install ".[api]" "ultralytics==8.4.227" huggingface_hub
COPY --from=frontend /frontend/dist frontend/dist
COPY models/ /srv/alce/models/
COPY start.sh /app/start.sh

ENV ALCE_ENV=server ALCE_ROOT=/app ALCE_CONFIG_DIR=/app/configs \
    ALCE_PATH_EXPERIMENTS=/tmp/alce-experiments HOME=/home/ubuntu
# Spaces run the container as user 1000 (the image's "ubuntu" user)
USER 1000
EXPOSE 7860
CMD ["sh", "/app/start.sh"]
