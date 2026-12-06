#!/usr/bin/env bash
set -euo pipefail

if [ "$(uname -s)" != "Darwin" ]; then
    echo "Run this acquisition script on the Mac."
    exit 1
fi

DEST="$HOME/brainmaps_sources/wheels/pcntoolkit035"
PY="$HOME/brainmaps_download_env/bin/python"

mkdir -p "$DEST"

# Build the pure-Python dependency locally.
"$PY" -m pip wheel \
    --no-deps \
    --wheel-dir "$DEST" \
    "bspline==0.1.1"

# Verify platform independence.
find "$DEST" -name 'bspline-*-none-any.whl' |
    grep -q .

# Resolve Linux Python 3.11 dependencies.
"$PY" -m pip download \
    --dest "$DEST" \
    --find-links "$DEST" \
    --index-url https://pypi.org/simple \
    --platform manylinux2014_x86_64 \
    --python-version 311 \
    --implementation cp \
    --abi cp311 \
    --only-binary=:all: \
    "pcntoolkit==0.35.0" \
    "numpy<2"

cd "$DEST"

shasum -a 256 ./*.whl > SHA256SUMS.txt

ls -lh
du -sh .

echo "PASS_PCNT_WHEEL_DOWNLOAD"
