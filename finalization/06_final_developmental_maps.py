import os
import sys
import subprocess
import numpy as np
import pandas as pd
from pathlib import Path

root = Path(os.environ["ROOT"])
repo = Path(os.environ["REPO"])
out = root/"final_release"

subprocess.run([
    sys.executable,
    str(repo/"reproducibility/finalize_myelin_networks.py")
], check=True)

records = []

for n in [116,416]:
    p = root/f"multiscale/atlas{n}_developmental_surfacearea"

    x = pd.read_csv(
        p/"surfacearea_trajectories.tsv.gz", sep="\t"
    )

    assert len(x) == (n-16)*342
    assert np.isfinite(x["surfacearea_estimate"]).all()
    assert (x["surfacearea_estimate"] > 0).all()

    records.append({
        "annotation": "surface_area_trajectories",
        "atlas": n,
        "records": len(x),
        "file": str(
            (p/"surfacearea_trajectories.tsv.gz")
            .relative_to(root)
        ),
        "resolution": "cortical_parcel",
        "status": "PASS_NUMERICAL"
    })

for p in sorted((root/"multiscale").rglob("*.tsv*")):
    name = str(p).lower()

    if any(k in name for k in [
        "developmental_mri",
        "developmental_myelin_native"
    ]):
        records.append({
            "annotation": p.name,
            "atlas": (
                116 if "atlas116" in name else
                416 if "atlas416" in name else "native"
            ),
            "file": str(p.relative_to(root)),
            "resolution": (
                "native" if "myelin_native" in name
                else "atlas"
            ),
            "status": "EXTRACTED"
        })

pd.DataFrame(records).to_csv(
    out/"developmental_registry.tsv",
    sep="\t", index=False
)

print("PASS_DEVELOPMENTAL_REGISTRY")
