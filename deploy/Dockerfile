# Hosted web demo: the three-route API (alce serve --demo) and the built React frontend in one
# container, CPU only. Build from the repository root after deploy/collect_artifacts.sh:
#   docker build -f deploy/Dockerfile -t alce-demo .
# Models are not in git: collect_artifacts.sh copies them into deploy/artifacts/ (git-ignored).

FROM node:22-slim AS frontend
WORKDIR /frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY frontend/ ./
# the mock dataset of the V3 pages imports the fixture labels at build time
COPY tests/fixtures/bdd/labels.json /tests/fixtures/bdd/labels.json
RUN npm run build

FROM ubuntu:24.04
# CPU wheels keep the image small; override to https://pypi.org/simple where that host is
# unreachable (the image is then larger, the result the same).
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu
ENV DEBIAN_FRONTEND=noninteractive PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 YOLO_CONFIG_DIR=/tmp/ultralytics MPLCONFIGDIR=/tmp/matplotlib \
    PATH=/opt/venv/bin:$PATH
RUN apt-get update \
    && apt-get install -y --no-install-recommends python3 python3-venv libgl1 libglib2.0-0 \
       libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && python3 -m venv /opt/venv
RUN pip install --index-url "$TORCH_INDEX_URL" torch torchvision
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src/ src/
COPY configs/ configs/
RUN pip install ".[api]" "ultralytics==8.4.227"
COPY --from=frontend /frontend/dist frontend/dist
COPY deploy/artifacts/models/ /srv/alce/models/

# Paths: models baked in; uploads and the pilot log under ALCE_PATH_DATA (mount a Cloud Storage
# bucket there to keep them across restarts).
ENV ALCE_ENV=server ALCE_ROOT=/app \
    ALCE_CONFIG_DIR=/app/configs ALCE_PATH_MODELS=/srv/alce/models \
    ALCE_PATH_DETECTOR_WEIGHTS=/srv/alce/models/detector/yolo26s_bdd/weights/best.pt \
    ALCE_PATH_DATA=/mnt/alce-data \
    ALCE_PATH_EXPERIMENTS=/tmp/alce-experiments \
    PORT=8080
RUN mkdir -p /mnt/alce-data /tmp/alce-experiments && useradd --create-home alce \
    && chown -R alce /mnt/alce-data /tmp/alce-experiments
USER alce
EXPOSE 8080
CMD ["sh", "-c", "exec alce serve --demo --public --static-directory /app/frontend/dist --host 0.0.0.0 --port ${PORT} --device cpu"]
