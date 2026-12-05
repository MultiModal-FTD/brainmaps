#!/usr/bin/env python3

import argparse
import subprocess
from pathlib import Path

import pandas as pd

parser = argparse.ArgumentParser()
parser.add_argument("--root", required=True)
args = parser.parse_args()

root = Path(args.root)
source = root / "sources/hansen_receptors"

out = root / "multiscale/cognitive_native"
out.mkdir(parents=True, exist_ok=True)

commit = subprocess.check_output(
    ["git", "-C", str(source), "rev-parse", "HEAD"],
    text=True
).strip()

registry = []

for p in sorted(
    (source / "data/neurosynth").glob("ns_scale*.csv")
):
    df = pd.read_csv(p)

    df.to_csv(
        out / f"{p.stem}.tsv",
        sep="\t", index=False
    )

    registry.append({
        "source_file": str(p.relative_to(source)),
        "source_commit": commit,
        "n_rows": df.shape[0],
        "n_columns": df.shape[1],
        "status": "native_extracted",
        "harmonization": "pending"
    })

    print("EXTRACTED:", p.name, df.shape)

pd.DataFrame(registry).to_csv(
    out / "cognitive_registry.tsv",
    sep="\t", index=False
)

print("PASS_NEUROSYNTH_NATIVE_EXTRACTION")

