#!/usr/bin/env bash
# Create a Compute Engine VM that serves the web demo over HTTPS at
# https://alce.<ip>.sslip.io (and CVAT at https://cvat.<ip>.sslip.io), like the team's V5-QC VM.
# Run in Cloud Shell from the repository root, after extracting the model artifacts
# (deploy/artifacts/models, see deploy/collect_artifacts.sh):
#   PROJECT_ID=my-project bash deploy/vm/create_vm.sh
# Optional: ZONE (asia-southeast1-b), VM_NAME (alce-demo), MACHINE_TYPE (e2-standard-4 with
# CVAT, e2-standard-2 without), WITH_CVAT (1). Asks for the passwords; never prints them.
set -euo pipefail
: "${PROJECT_ID:?set PROJECT_ID}"
ZONE="${ZONE:-asia-southeast1-b}"
REGION="${ZONE%-*}"
VM_NAME="${VM_NAME:-alce-demo}"
WITH_CVAT="${WITH_CVAT:-1}"
if [ "$WITH_CVAT" = 1 ]; then default_machine=e2-standard-4; else default_machine=e2-standard-2; fi
MACHINE_TYPE="${MACHINE_TYPE:-$default_machine}"
root="$(cd "$(dirname "$0")/../.." && pwd)"
[ -f "$root/deploy/artifacts/models/policy/locked_policy.json" ] \
  || { echo "missing deploy/artifacts/models: extract alce-web-artifacts.tar.gz first" >&2; exit 1; }

read -r -s -p "Password for the ALCE web page: " demo_password; echo
[ "${#demo_password}" -ge 6 ] || { echo "use at least 6 characters" >&2; exit 1; }
cvat_password=""
if [ "$WITH_CVAT" = 1 ]; then
  read -r -s -p "Password for the CVAT admin account: " cvat_password; echo
  [ "${#cvat_password}" -ge 8 ] || { echo "CVAT needs at least 8 characters" >&2; exit 1; }
fi

gcloud config set project "$PROJECT_ID" >/dev/null
gcloud services enable compute.googleapis.com
if ! gcloud compute addresses describe "$VM_NAME-ip" --region "$REGION" >/dev/null 2>&1; then
  gcloud compute addresses create "$VM_NAME-ip" --region "$REGION"
fi
ip="$(gcloud compute addresses describe "$VM_NAME-ip" --region "$REGION" --format='value(address)')"
if ! gcloud compute firewall-rules describe alce-allow-web >/dev/null 2>&1; then
  gcloud compute firewall-rules create alce-allow-web --allow tcp:80,tcp:443 \
    --target-tags alce-web --description "HTTPS for the ALCE demo VM"
fi
if ! gcloud compute instances describe "$VM_NAME" --zone "$ZONE" >/dev/null 2>&1; then
  gcloud compute instances create "$VM_NAME" --zone "$ZONE" --machine-type "$MACHINE_TYPE" \
    --image-family ubuntu-2404-lts-amd64 --image-project ubuntu-os-cloud \
    --boot-disk-size 60GB --boot-disk-type pd-balanced --address "$ip" --tags alce-web
fi

echo "packing the code and models"
bundle="$(mktemp -d)"
trap 'rm -rf "$bundle"' EXIT
git -C "$root" archive --format=tar --prefix=alce/ HEAD > "$bundle/alce.tar"
tar -C "$root" -rf "$bundle/alce.tar" --transform 's,^,alce/,' deploy/artifacts/models
gzip "$bundle/alce.tar"
umask 077
{
  printf 'ALCE_DEMO_PASSWORD=%s\n' "$demo_password"
  printf 'CVAT_ADMIN_PASSWORD=%s\n' "$cvat_password"
  printf 'PUBLIC_IP=%s\nWITH_CVAT=%s\n' "$ip" "$WITH_CVAT"
} > "$bundle/alce.env"

echo "waiting for SSH on $VM_NAME"
for attempt in $(seq 1 30); do
  gcloud compute ssh "$VM_NAME" --zone "$ZONE" --command true --quiet >/dev/null 2>&1 && break
  sleep 10
done
gcloud compute scp --zone "$ZONE" "$bundle/alce.tar.gz" "$bundle/alce.env" \
  "$root/deploy/vm/setup_vm.sh" "$VM_NAME:~/"
gcloud compute ssh "$VM_NAME" --zone "$ZONE" --command \
  'sudo bash ~/setup_vm.sh ~/alce.tar.gz ~/alce.env && rm -f ~/alce.env'

echo
echo "ALCE web: https://alce.$ip.sslip.io  (any user name + your password)"
if [ "$WITH_CVAT" = 1 ]; then echo "CVAT:     https://cvat.$ip.sslip.io  (user admin)"; fi
echo "Stop paying when idle: gcloud compute instances stop $VM_NAME --zone $ZONE"
