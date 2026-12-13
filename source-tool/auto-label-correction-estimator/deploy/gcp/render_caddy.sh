#!/usr/bin/env bash
# Renders /etc/caddy/Caddyfile from Caddyfile.template with bcrypt hashes of the two passwords.
# The passwords are read from the terminal (never from arguments, so they stay out of the shell
# history) and only their hashes are written to the server.
# Usage: sudo ALCE_SITE=alce.<ip>.sslip.io CVAT_SITE=cvat.<ip>.sslip.io bash render_caddy.sh
set -euo pipefail
: "${ALCE_SITE:?set ALCE_SITE}"
: "${CVAT_SITE:?set CVAT_SITE}"
TEMPLATE=/opt/alce/app/deploy/gcp/Caddyfile.template

PASSWORD_FILE=/root/alce-site-passwords.txt
if [ "${GENERATE_PASSWORDS:-0}" = "1" ]; then
  # Random passwords kept in a root-only file; read them with: sudo cat /root/alce-site-passwords.txt
  umask 077
  if [ ! -f "$PASSWORD_FILE" ]; then
    printf 'demo %s\nadmin %s\n' "$(openssl rand -base64 12 | tr -d '/+=')" \
      "$(openssl rand -base64 18 | tr -d '/+=')" > "$PASSWORD_FILE"
  fi
  DEMO_PASSWORD=$(awk '$1 == "demo" {print $2}' "$PASSWORD_FILE")
  ADMIN_PASSWORD=$(awk '$1 == "admin" {print $2}' "$PASSWORD_FILE")
else
  read -r -s -p "Visitor password (user demo): " DEMO_PASSWORD; echo
  read -r -s -p "Administrator password (user admin): " ADMIN_PASSWORD; echo
fi
DEMO_HASH=$(caddy hash-password --plaintext "$DEMO_PASSWORD")
ADMIN_HASH=$(caddy hash-password --plaintext "$ADMIN_PASSWORD")
unset DEMO_PASSWORD ADMIN_PASSWORD

python3 - "$TEMPLATE" /etc/caddy/Caddyfile "$ALCE_SITE" "$CVAT_SITE" "$DEMO_HASH" "$ADMIN_HASH" <<'EOF'
import sys
template, output, alce_site, cvat_site, demo_hash, admin_hash = sys.argv[1:]
text = open(template, encoding="utf-8").read()
for key, value in {"__ALCE_SITE__": alce_site, "__CVAT_SITE__": cvat_site,
                   "__DEMO_HASH__": demo_hash, "__ADMIN_HASH__": admin_hash}.items():
    text = text.replace(key, value)
open(output, "w", encoding="utf-8").write(text)
EOF
chmod 640 /etc/caddy/Caddyfile && chown root:caddy /etc/caddy/Caddyfile
caddy validate --config /etc/caddy/Caddyfile --adapter caddyfile
systemctl reload caddy || systemctl restart caddy
echo "Caddy reloaded for https://$ALCE_SITE and https://$CVAT_SITE"
