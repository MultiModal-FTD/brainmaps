#!/usr/bin/env bash
set -euo pipefail

[[ "$(uname -s)" == Darwin ]] || {
    echo "STOP: Run on Mac, not ISS."
    exit 1
}

DEST="$HOME/brainmaps_sources/wheels/pcntoolkit035_repair"

mkdir -p "$DEST"
cd "$DEST"

"$HOME/brainmaps_download_env/bin/python" - <<'PY'
import json
import hashlib
import urllib.request
from pathlib import Path

url = "https://pypi.org/pypi/pcntoolkit/0.35.0/json"

with urllib.request.urlopen(url, timeout=60) as r:
    metadata = json.load(r)

name = "pcntoolkit-0.35.0-py3-none-any.whl"

entry = next(x for x in metadata["urls"]
             if x["filename"] == name)

expected = entry["digests"]["sha256"]

print("URL:", entry["url"])
print("Expected SHA256:", expected)

urllib.request.urlretrieve(entry["url"], name + ".part")

actual = hashlib.sha256(
    Path(name + ".part").read_bytes()
).hexdigest()

assert actual == expected, (actual, expected)

Path(name + ".part").replace(name)

Path("pcntoolkit.sha256").write_text(
    f"{expected}  {name}\n"
)

Path("pcntoolkit_source.json").write_text(
    json.dumps(entry, indent=2)
)

print("PASS_OFFICIAL_PYPI_CHECKSUM")
PY

REMOTE="sara.monteiro@sphpc-login02.icm-institute.org"
TARGET="/network/iss/levy/migliaccio/multiscale/data/paris_01/derivatives/brainmaps/sources/wheels/pcntoolkit035_repair"

ssh "$REMOTE" "mkdir -p '$TARGET'"

rsync -avh --whole-file --progress \
    "$DEST/" "$REMOTE:$TARGET/"

ssh "$REMOTE" \
    "cd '$TARGET' && sha256sum -c pcntoolkit.sha256"

echo "PASS_VERIFIED_WHEEL_TRANSFER"
