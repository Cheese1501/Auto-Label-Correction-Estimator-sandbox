#!/usr/bin/env bash
# One-time CVAT bootstrap after setup_vm.sh and render_caddy.sh: creates the CVAT administrator
# with a random password (kept in /root/cvat-admin-password.txt, never printed), gives ALCE its
# CVAT credentials in /opt/alce/app/.env (mode 600), creates the SIMULATED sandbox project with
# the BDD100K labels, points configs/cvat.yaml at its id, adds the ALCE schema and starts the API.
# Usage: sudo CVAT_SITE=cvat.<ip>.sslip.io bash bootstrap_cvat.sh
set -euo pipefail
: "${CVAT_SITE:?set CVAT_SITE}"
APP=/opt/alce/app
PASSWORD_FILE=/root/cvat-admin-password.txt

echo "== CVAT administrator"
if [ ! -f "$PASSWORD_FILE" ]; then
  umask 077
  openssl rand -base64 24 | tr -d '/+=' > "$PASSWORD_FILE"
fi
if ! docker exec cvat_server python3 manage.py shell -c \
    "from django.contrib.auth import get_user_model; import sys; sys.exit(0 if get_user_model().objects.filter(username='admin').exists() else 1)"; then
  docker exec -e DJANGO_SUPERUSER_PASSWORD="$(cat "$PASSWORD_FILE")" cvat_server \
    python3 manage.py createsuperuser --noinput --username admin --email admin@example.com
fi

echo "== ALCE credentials (.env, readable by the alce user only)"
{
  echo "ALCE_CVAT_URL=https://${CVAT_SITE}"
  echo "ALCE_CVAT_USERNAME=admin"
  echo "ALCE_CVAT_PASSWORD=$(cat "$PASSWORD_FILE")"
} > "$APP/.env"
chown alce:alce "$APP/.env" && chmod 600 "$APP/.env"

echo "== sandbox project"
PROJECT_ID=$(cd "$APP" && sudo -u alce env ALCE_ROOT="$APP" PYTHONUTF8=1 /opt/alce/venv/bin/python - <<'EOF'
from alce.annotation.cvat_adapter import CvatAdapter, CvatSettings, connect_to_cvat

settings = CvatSettings.from_configuration()
with connect_to_cvat(settings.default_url) as client:
    project = CvatAdapter(client, settings, settings.sandbox_project_name).ensure_project()
    print(project.id)
EOF
)
echo "sandbox project id: $PROJECT_ID"
sed -i -E "s/^(  sandbox_project_id: )[0-9]+/\1${PROJECT_ID}/" "$APP/configs/cvat.yaml"
grep -n "sandbox_project_id" "$APP/configs/cvat.yaml"

echo "== ALCE schema in the sandbox"
(cd "$APP" && sudo -u alce env ALCE_ROOT="$APP" PYTHONUTF8=1 /opt/alce/venv/bin/alce v5-cvat-check)
(cd "$APP" && sudo -u alce env ALCE_ROOT="$APP" PYTHONUTF8=1 /opt/alce/venv/bin/alce v5-cvat-sandbox-schema --apply)

systemctl enable --now alce-api
systemctl restart alce-api
echo "done"
