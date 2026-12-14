#!/usr/bin/env bash
# Assemble the Docker build context of the public demo (Hugging Face Space layout).
#   deploy/public-demo/build_context.sh <model package zip> <output folder>
# The model package comes from `alce export-model-package` (docs/MODEL_PACKAGE.md); only the
# serving files are kept (detector, estimator, locked policy), never the VLM judge adapter.
set -euo pipefail
repository="$(cd "$(dirname "$0")/../.." && pwd)"
package="$(cd "$(dirname "$1")" && pwd)/$(basename "$1")"
output="$2"
[ -e "$output" ] && { echo "refusing to overwrite $output" >&2; exit 1; }
[ -f "$repository/frontend/dist/index.html" ] || {
  echo "frontend/dist is missing: run (cd frontend && npm ci && npm run build)" >&2; exit 1; }

mkdir -p "$output"
cp "$repository/deploy/public-demo/Dockerfile" "$output/Dockerfile"
cp "$repository/deploy/public-demo/SPACE_README.md" "$output/README.md"
cp "$repository/deploy/public-demo/LICENSE_NOTICE.md" "$output/LICENSE_NOTICE.md"
cp "$repository/pyproject.toml" "$output/"
cp -R "$repository/src" "$repository/configs" "$output/"
find "$output/src" -name "__pycache__" -type d -prune -exec rm -rf {} +
cp -R "$repository/frontend/dist" "$output/frontend"

unpacked="$(mktemp -d)"
trap 'rm -rf "$unpacked"' EXIT
unzip -q "$package" -d "$unpacked"
(cd "$unpacked" && alce check-model-package --root .)
mkdir -p "$output/models"
cp -R "$unpacked/models/detector" "$unpacked/models/estimator" "$unpacked/models/policy" \
  "$output/models/"
printf '*.pt filter=lfs diff=lfs merge=lfs -text\n*.pkl filter=lfs diff=lfs merge=lfs -text\n' \
  > "$output/.gitattributes"
echo "build context ready: $output"
du -sh "$output"
