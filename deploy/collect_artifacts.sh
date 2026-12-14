#!/usr/bin/env bash
# Copy the files the hosted demo needs into deploy/artifacts/models/ (git-ignored):
#   policy/locked_policy.json, estimator/<locked variant>/estimator.pkl, web_bundle/,
#   detector/yolo26s_bdd/weights/best.pt
# Usage: deploy/collect_artifacts.sh <models directory> <detector best.pt>
# The models directory is the one `alce tune-gate`, `calibrate` and `export-web-bundle` wrote.
set -euo pipefail
models="${1:?models directory}"
weights="${2:?path to the fine-tuned detector best.pt}"
root="$(cd "$(dirname "$0")/.." && pwd)"
target="$root/deploy/artifacts/models"
variant="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["variant"])' "$models/policy/locked_policy.json")"
for path in "$models/policy/locked_policy.json" "$models/estimator/$variant/estimator.pkl" \
    "$models/web_bundle/summary.json" "$models/web_bundle/residuals.json" "$weights"; do
  [ -f "$path" ] || { echo "missing: $path" >&2; exit 1; }
done
rm -rf "$target"
mkdir -p "$target/policy" "$target/estimator/$variant" "$target/web_bundle" \
    "$target/detector/yolo26s_bdd/weights"
cp "$models/policy/locked_policy.json" "$target/policy/"
cp "$models/estimator/$variant/estimator.pkl" "$target/estimator/$variant/"
cp "$models/web_bundle/summary.json" "$models/web_bundle/residuals.json" "$target/web_bundle/"
cp "$weights" "$target/detector/yolo26s_bdd/weights/best.pt"
echo "artifacts for $variant in $target:"
du -sh "$target"/*
