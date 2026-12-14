#!/bin/sh
# Start the demo on a Hugging Face Space: fetch the models, then serve API and frontend on 7860.
set -e
models=/srv/alce/models
if [ -n "${ALCE_MODEL_REPO:-}" ]; then
  models=/tmp/alce-models
  echo "downloading models from $ALCE_MODEL_REPO"
  python -c 'import os, huggingface_hub; huggingface_hub.snapshot_download(repo_id=os.environ["ALCE_MODEL_REPO"], local_dir="/tmp/alce-models", token=os.environ.get("HF_TOKEN"))'
fi
# /data exists only with the paid persistent storage; otherwise uploads live until a restart
if [ -z "${ALCE_PATH_DATA:-}" ]; then
  if [ -d /data ] && [ -w /data ]; then ALCE_PATH_DATA=/data/alce; else ALCE_PATH_DATA=/tmp/alce-data; fi
fi
mkdir -p "$ALCE_PATH_DATA" /tmp/alce-experiments
export ALCE_PATH_DATA ALCE_PATH_MODELS="$models" \
  ALCE_PATH_DETECTOR_WEIGHTS="$models/detector/yolo26s_bdd/weights/best.pt"
exec alce serve --demo --public --static-directory /app/frontend/dist \
  --host 0.0.0.0 --port 7860 --device cpu
