#!/usr/bin/env bash
# Runs on the VM as root (called by create_vm.sh): Docker, the ALCE image, CVAT (optional) and
# Caddy, which gets the HTTPS certificates for the sslip.io names. Safe to run again to update.
# Usage: sudo bash setup_vm.sh <alce.tar.gz> <alce.env>
set -euo pipefail
archive="${1:?code archive}"
settings="${2:?settings file}"
CVAT_VERSION=v2.74.1
# shellcheck disable=SC1090
. "$settings"
: "${PUBLIC_IP:?}" "${ALCE_DEMO_PASSWORD:?}"
alce_host="alce.$PUBLIC_IP.sslip.io"
cvat_host="cvat.$PUBLIC_IP.sslip.io"

if ! command -v docker >/dev/null; then
  apt-get update && apt-get install -y ca-certificates curl
  curl -fsSL https://get.docker.com | sh
fi

mkdir -p /opt/alce /opt/alce/data
rm -rf /opt/alce/src && mkdir -p /opt/alce/src
tar xzf "$archive" -C /opt/alce/src --strip-components=1
docker build -f /opt/alce/src/deploy/Dockerfile -t alce-demo /opt/alce/src
chown -R "$(docker run --rm --entrypoint id alce-demo -u)" /opt/alce/data

if [ "${WITH_CVAT:-0}" = 1 ]; then
  if [ ! -d /opt/cvat ]; then
    curl -fsSL "https://github.com/cvat-ai/cvat/archive/refs/tags/$CVAT_VERSION.tar.gz" \
      | tar xz -C /opt && mv "/opt/cvat-${CVAT_VERSION#v}" /opt/cvat
  fi
  # CVAT's own Traefik listens on 8080 and routes by CVAT_HOST; Caddy in front adds HTTPS
  (cd /opt/cvat && CVAT_HOST="$cvat_host" docker compose up -d)
  # the first start runs the database migrations: retry until the admin can be created
  for attempt in $(seq 1 40); do
    if output="$(docker exec -e DJANGO_SUPERUSER_USERNAME=admin \
        -e DJANGO_SUPERUSER_EMAIL=admin@example.com \
        -e DJANGO_SUPERUSER_PASSWORD="$CVAT_ADMIN_PASSWORD" cvat_server \
        bash -c 'cd ~ && python3 manage.py createsuperuser --noinput' 2>&1)"; then
      echo "CVAT admin created"; break
    fi
    case "$output" in
      *"already taken"*|*"already exists"*) echo "CVAT admin exists (password unchanged)"; break ;;
    esac
    sleep 15
  done
fi

umask 077
{
  printf 'ALCE_DEMO_PASSWORD=%s\n' "$ALCE_DEMO_PASSWORD"
  if [ "${WITH_CVAT:-0}" = 1 ]; then
    printf 'ALCE_CVAT_URL=https://%s\nALCE_CVAT_USERNAME=admin\n' "$cvat_host"
    printf 'ALCE_CVAT_PASSWORD=%s\n' "$CVAT_ADMIN_PASSWORD"
  fi
} > /opt/alce/alce.env
umask 022

cvat_option=""
[ "${WITH_CVAT:-0}" = 1 ] && cvat_option="--demo-cvat"
docker rm -f alce-demo >/dev/null 2>&1 || true
docker run -d --name alce-demo --restart unless-stopped --env-file /opt/alce/alce.env \
  -p 127.0.0.1:8000:8080 -v /opt/alce/data:/mnt/alce-data alce-demo \
  sh -c "exec alce serve --demo $cvat_option --public --static-directory /app/frontend/dist \
    --host 0.0.0.0 --port 8080 --device cpu"

{
  printf '%s {\n\treverse_proxy 127.0.0.1:8000\n}\n' "$alce_host"
  if [ "${WITH_CVAT:-0}" = 1 ]; then
    printf '%s {\n\treverse_proxy 127.0.0.1:8080\n}\n' "$cvat_host"
  fi
} > /opt/alce/Caddyfile
docker rm -f caddy >/dev/null 2>&1 || true
docker run -d --name caddy --restart unless-stopped --network host \
  -v /opt/alce/Caddyfile:/etc/caddy/Caddyfile:ro -v caddy_data:/data caddy:2

for attempt in $(seq 1 60); do
  curl -fs http://127.0.0.1:8000/healthz >/dev/null && break
  sleep 5
done
curl -fs http://127.0.0.1:8000/healthz >/dev/null && echo "ALCE is up at https://$alce_host" \
  || { echo "ALCE did not start; see: docker logs alce-demo" >&2; exit 1; }
