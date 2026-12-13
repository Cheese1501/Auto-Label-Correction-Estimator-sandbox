#!/usr/bin/env bash
# One-time setup of the ALCE online demo on a fresh Ubuntu 24.04 Compute Engine VM.
# Expects in the current directory: alce-source.tar.gz (tracked repository files),
# alce-artifacts.tar.gz (files of production_artifacts.txt) and alce-frontend.tar.gz (built dist).
# Usage: sudo ALCE_SITE=alce.<ip>.sslip.io CVAT_SITE=cvat.<ip>.sslip.io bash setup_vm.sh
set -euo pipefail

: "${ALCE_SITE:?set ALCE_SITE}"
: "${CVAT_SITE:?set CVAT_SITE}"
CVAT_VERSION="${CVAT_VERSION:-v2.74.1}"   # must match cvat-sdk==2.74.1 in pyproject.toml
BUNDLE_DIRECTORY="$(pwd)"

echo "== packages"
apt-get update -q
apt-get install -y -q python3-venv python3-pip git curl ca-certificates gnupg debian-keyring \
  debian-archive-keyring apt-transport-https docker.io docker-compose-v2 libgl1 libglib2.0-0t64
if ! command -v caddy >/dev/null; then
  curl -1sLf https://dl.cloudsmith.io/public/caddy/stable/gpg.key \
    | gpg --dearmor -o /usr/share/keyrings/caddy-stable-archive-keyring.gpg
  curl -1sLf https://dl.cloudsmith.io/public/caddy/stable/debian.deb.txt \
    > /etc/apt/sources.list.d/caddy-stable.list
  apt-get update -q && apt-get install -y -q caddy
fi

echo "== swap (headroom for CVAT and ALCE on one VM)"
if ! swapon --show | grep -q /swapfile; then
  fallocate -l 4G /swapfile && chmod 600 /swapfile && mkswap /swapfile && swapon /swapfile
  echo "/swapfile none swap sw 0 0" >> /etc/fstab
fi

echo "== ALCE application"
id alce >/dev/null 2>&1 || useradd --system --create-home --home-dir /opt/alce alce
mkdir -p /opt/alce/app /opt/alce/frontend
tar -xzf "$BUNDLE_DIRECTORY/alce-source.tar.gz" -C /opt/alce/app
tar -xzf "$BUNDLE_DIRECTORY/alce-artifacts.tar.gz" -C /opt/alce/app
rm -rf /opt/alce/frontend/* && tar -xzf "$BUNDLE_DIRECTORY/alce-frontend.tar.gz" -C /opt/alce/frontend
touch /opt/alce/app/.env && chmod 600 /opt/alce/app/.env
chown -R alce:alce /opt/alce
# Caddy may traverse /opt/alce to serve the frontend; the application directory stays private.
chmod 711 /opt/alce && chmod 750 /opt/alce/app
if [ ! -x /opt/alce/venv/bin/alce ]; then
  sudo -u alce python3 -m venv /opt/alce/venv
  # CPU-only PyTorch: the demo serves on CPU and the CUDA wheels would add several GB.
  sudo -u alce /opt/alce/venv/bin/pip install -q --upgrade pip
  sudo -u alce /opt/alce/venv/bin/pip install -q torch torchvision \
    --index-url https://download.pytorch.org/whl/cpu
fi
sudo -u alce /opt/alce/venv/bin/pip install -q -e "/opt/alce/app[vision,api,cvat]"

install -m 644 /opt/alce/app/deploy/gcp/alce-api.service /etc/systemd/system/alce-api.service
install -m 644 /opt/alce/app/deploy/gcp/alce-cleanup.service /etc/systemd/system/
install -m 644 /opt/alce/app/deploy/gcp/alce-cleanup.timer /etc/systemd/system/
systemctl daemon-reload
systemctl enable --now alce-cleanup.timer

echo "== CVAT ${CVAT_VERSION}"
if [ ! -d /opt/cvat ]; then
  git clone --depth 1 --branch "$CVAT_VERSION" https://github.com/cvat-ai/cvat /opt/cvat
fi
# Traefik of CVAT listens on 8080; Caddy terminates HTTPS for CVAT_SITE and forwards to it.
cat > /opt/cvat/.env <<EOF
CVAT_HOST=${CVAT_SITE}
EOF
# Trust the X-Forwarded-Proto of Caddy so that Django accepts the HTTPS origin (CSRF check).
cat > /opt/cvat/docker-compose.override.yml <<'EOF'
services:
  traefik:
    environment:
      TRAEFIK_ENTRYPOINTS_web_FORWARDEDHEADERS_TRUSTEDIPS: 127.0.0.1/32,172.16.0.0/12
EOF
(cd /opt/cvat && docker compose up -d)

echo "== next: render_caddy.sh (site passwords, HTTPS), then bootstrap_cvat.sh"
echo "done"
