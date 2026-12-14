# Public research demo of ALCE (Hugging Face Space, Docker SDK, or any container host).
# Build context = the folder written by deploy/public-demo/build_context.sh: source, configs,
# the serving models (YOLO26s, LightGBM B5c, locked policy) and the built React frontend.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 HOME=/home/user

# OpenCV (Ultralytics) needs libGL / glib; LightGBM needs OpenMP.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 1000 user

WORKDIR /home/user/app

# CPU-only torch first, then the versions the models were trained and checked with (the
# LightGBM estimator is a pickle: keep scikit-learn / numpy / pandas pinned).
RUN pip install --index-url https://download.pytorch.org/whl/cpu \
        torch==2.15.0 torchvision==0.29.2 \
    && pip install ultralytics==8.4.227 lightgbm==4.7.0 scikit-learn==1.9.1 numpy==2.4.6 \
        pandas==3.1.2 pyarrow==26.0.1 scipy==1.17.1 pillow==13.0.0 pyyaml==6.0.4 typer==0.29.3 \
        fastapi==0.168.0 uvicorn==0.56.0 python-multipart==0.0.34

COPY --chown=user pyproject.toml ./
COPY --chown=user src ./src
COPY --chown=user configs ./configs
RUN echo "ALCE public research demo" > README.md && pip install --no-deps .

COPY --chown=user models ./models
COPY --chown=user frontend ./frontend
COPY --chown=user LICENSE_NOTICE.md ./

USER user
ENV ALCE_ENV=local ALCE_PATH_MODELS=/home/user/app/models YOLO_CONFIG_DIR=/home/user/.config
EXPOSE 7860
CMD ["alce", "serve", "--public-demo", "--frontend-directory", "/home/user/app/frontend", \
     "--host", "0.0.0.0", "--port", "7860", "--device", "cpu"]
