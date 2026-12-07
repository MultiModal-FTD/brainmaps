#!/bin/bash
set -eo pipefail

DEST="$HOME/brainmaps_sources"

mkdir -p "$DEST/developmental_mri/myelin_lifespan"
mkdir -p "$DEST/epigenomics/cortical_clock"

(
cd "$DEST/developmental_mri/myelin_lifespan"

python3 - <<'PY'
import json
import subprocess
from pathlib import Path
from urllib.request import urlopen

url = "https://zenodo.org/api/records/19473723"

with urlopen(url, timeout=60) as r:
    record = json.load(r)

Path("zenodo_metadata.json").write_text(
    json.dumps(record, indent=2)
)

for f in record["files"]:
    name = f["key"]
    print("Downloading:", name, flush=True)

    subprocess.run([
        "curl", "-fL", "--retry", "3",
        "-C", "-", f["links"]["self"],
        "-o", name
    ], check=True)

print("PASS_MYELIN_SOURCE_DOWNLOAD")
PY
) &

P1=$!

(
cd "$DEST/epigenomics/cortical_clock"

if [ ! -d CorticalClock/.git ]; then
    git clone --depth 1 \
        https://github.com/gemmashireby/CorticalClock.git
fi

echo "PASS_CORTICAL_CLOCK_DOWNLOAD"
) &

P2=$!

wait "$P1"
wait "$P2"

echo "PASS_REMAINING_SOURCE_ACQUISITION"
