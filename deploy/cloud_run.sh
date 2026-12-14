#!/usr/bin/env bash
# Deploy the hosted web demo to Google Cloud Run (run in Cloud Shell or any shell with gcloud
# logged in to your own project). Needs deploy/artifacts/ (deploy/collect_artifacts.sh).
#
#   PROJECT_ID=my-project deploy/cloud_run.sh
#
# Optional: REGION (asia-southeast1), SERVICE (alce-demo), BUCKET (<project>-alce-demo-data).
# The first run asks for the demo password and stores it in Secret Manager; it is never
# written to a file or passed on the command line.
set -euo pipefail
PROJECT_ID="${PROJECT_ID:?set PROJECT_ID to your Google Cloud project}"
REGION="${REGION:-asia-southeast1}"
SERVICE="${SERVICE:-alce-demo}"
BUCKET="${BUCKET:-${PROJECT_ID}-alce-demo-data}"
REPOSITORY="alce"
IMAGE="${REGION}-docker.pkg.dev/${PROJECT_ID}/${REPOSITORY}/${SERVICE}:$(date +%Y%m%d-%H%M%S)"
SECRET="${SERVICE}-password"
root="$(cd "$(dirname "$0")/.." && pwd)"

[ -f "$root/deploy/artifacts/models/policy/locked_policy.json" ] \
  || { echo "deploy/artifacts missing: run deploy/collect_artifacts.sh first" >&2; exit 1; }

gcloud config set project "$PROJECT_ID" >/dev/null
echo "== enabling services (first run takes a minute)"
gcloud services enable run.googleapis.com cloudbuild.googleapis.com \
  artifactregistry.googleapis.com secretmanager.googleapis.com storage.googleapis.com

gcloud artifacts repositories describe "$REPOSITORY" --location "$REGION" >/dev/null 2>&1 \
  || gcloud artifacts repositories create "$REPOSITORY" --repository-format docker \
       --location "$REGION" --description "ALCE demo images"

gcloud storage buckets describe "gs://$BUCKET" >/dev/null 2>&1 \
  || gcloud storage buckets create "gs://$BUCKET" --location "$REGION" \
       --uniform-bucket-level-access --public-access-prevention

if ! gcloud secrets describe "$SECRET" >/dev/null 2>&1; then
  read -r -s -p "Demo password (people type it to open the site): " password; echo
  [ -n "$password" ] || { echo "empty password" >&2; exit 1; }
  printf '%s' "$password" | gcloud secrets create "$SECRET" --data-file=- \
    --replication-policy automatic
  unset password
fi

# The service runs as the default compute service account: it reads the secret and writes
# uploads and the pilot log to the bucket.
project_number="$(gcloud projects describe "$PROJECT_ID" --format 'value(projectNumber)')"
runtime="${project_number}-compute@developer.gserviceaccount.com"
gcloud secrets add-iam-policy-binding "$SECRET" --member "serviceAccount:$runtime" \
  --role roles/secretmanager.secretAccessor >/dev/null
gcloud storage buckets add-iam-policy-binding "gs://$BUCKET" \
  --member "serviceAccount:$runtime" --role roles/storage.objectUser >/dev/null

echo "== building $IMAGE with Cloud Build (about 10 minutes)"
build_config="$(mktemp)"
trap 'rm -f "$build_config"' EXIT
cat > "$build_config" <<EOF
steps:
- name: gcr.io/cloud-builders/docker
  args: [build, -f, deploy/Dockerfile, -t, "$IMAGE", .]
images: ["$IMAGE"]
timeout: 2400s
options:
  machineType: E2_HIGHCPU_8
EOF
# uploads what .gcloudignore allows: code, configs, frontend source and deploy/artifacts
gcloud builds submit "$root" --config "$build_config"

echo "== deploying $SERVICE"
# One instance: batches are files on the bucket and their locks live in the process.
gcloud run deploy "$SERVICE" --image "$IMAGE" --region "$REGION" \
  --allow-unauthenticated --cpu 2 --memory 4Gi --concurrency 4 \
  --min-instances 0 --max-instances 1 --timeout 300 --cpu-boost \
  --execution-environment gen2 \
  --set-secrets "ALCE_DEMO_PASSWORD=${SECRET}:latest" \
  --add-volume "name=data,type=cloud-storage,bucket=${BUCKET}" \
  --add-volume-mount "volume=data,mount-path=/mnt/alce-data"

url="$(gcloud run services describe "$SERVICE" --region "$REGION" --format 'value(status.url)')"
echo "== done: $url (any user name + the demo password)"
