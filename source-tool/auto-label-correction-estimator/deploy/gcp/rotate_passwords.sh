#!/usr/bin/env bash
# Replaces every demo password with new random ones, without printing them:
#   * ALCE site users demo and admin (Caddy basic auth, /root/alce-site-passwords.txt)
#   * the CVAT user admin (/root/cvat-admin-password.txt) and the copy ALCE uses in .env
# Read the new values afterwards with:
#   sudo cat /root/alce-site-passwords.txt /root/cvat-admin-password.txt
# Usage: sudo bash rotate_passwords.sh
set -euo pipefail
ALCE_SITE="${ALCE_SITE:-alce.34.21.145.113.sslip.io}"
CVAT_SITE="${CVAT_SITE:-cvat.34.21.145.113.sslip.io}"
DIRECTORY="$(cd "$(dirname "$0")" && pwd)"
APP=/opt/alce/app
umask 077

echo "== ALCE site passwords"
rm -f /root/alce-site-passwords.txt
GENERATE_PASSWORDS=1 ALCE_SITE="$ALCE_SITE" CVAT_SITE="$CVAT_SITE" \
  bash "$DIRECTORY/render_caddy.sh" > /dev/null 2>&1
echo "changed (Caddy reloaded)"

echo "== CVAT administrator password"
openssl rand -base64 24 | tr -d '/+=' > /root/cvat-admin-password.txt
docker exec -i -e NEW_PASSWORD="$(cat /root/cvat-admin-password.txt)" cvat_server \
  python3 manage.py shell <<'EOF'
import os
from django.contrib.auth import get_user_model
user = get_user_model().objects.get(username="admin")
user.set_password(os.environ["NEW_PASSWORD"])
user.save()
EOF
sed -i -E "s|^ALCE_CVAT_PASSWORD=.*|ALCE_CVAT_PASSWORD=$(cat /root/cvat-admin-password.txt)|" "$APP/.env"
systemctl restart alce-api
echo "changed (ALCE restarted with the new CVAT password)"
