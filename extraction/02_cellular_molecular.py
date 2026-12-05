#!/usr/bin/env python3

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

parser = argparse.ArgumentParser()
parser.add_argument("--root", required=True)
args = parser.parse_args()

root = Path(args.root)
source = root / "sources/hansen_receptors"
out = root / "cellular_molecular"
out.mkdir(parents=True, exist_ok=True)

commit = subprocess.check_output(
    ["git", "-C", str(source), "rev-parse", "HEAD"],
    text=True
).strip()

receptors = np.load(
    source / "data/receptor_names_pet.npy",
    allow_pickle=False
).astype(str)

assert len(receptors) == 19
assert len(set(receptors)) == 19

registry = []

for scale in (100, 400):

    folder = out / f"schaefer{scale}_native"
    folder.mkdir(exist_ok=True)

    coords = pd.read_csv(
        source / "data/schaefer/coordinates"
        / f"Schaefer_{scale}_centres.txt",
        sep=r"\s+",
        header=None,
        names=["parcel", "x", "y", "z"]
    )

    assert len(coords) == scale
    assert coords["parcel"].is_unique

    coords.to_csv(
        folder / "source_coordinates.tsv",
        sep="\t", index=False
    )

    p = source / "results" / (
        f"receptor_data_scale{scale:03d}.csv"
    )

    aggregated = pd.read_csv(p, header=None)
    assert aggregated.shape == (scale, 19)

    aggregated.columns = [
        f"hansen_aggregate_{r}" for r in receptors
    ]

    aggregated.index = coords["parcel"]
    aggregated.index.name = "source_parcel"

    individual = {}

    files = sorted(
        (source / "data/PET_parcellated"
         / f"scale{scale}").glob("*.csv")
    )

    assert len(files) == 38

    for f in files:

        values = pd.read_csv(
            f, header=None
        ).to_numpy(dtype=float).ravel()

        assert len(values) == scale

        label = f"hansen_pet_{f.stem}"
        individual[label] = values

        registry.append({
            "annotation": label,
            "category": "individual_PET_tracer",
            "resolution": scale,
            "source_file": str(f.relative_to(source)),
            "source_commit": commit,
            "finite_regions": int(np.isfinite(values).sum()),
            "status": "native_extracted"
        })

    tracers = pd.DataFrame(
        individual,
        index=aggregated.index
    )

    for label in aggregated.columns:

        registry.append({
            "annotation": label,
            "category": "aggregated_receptor",
            "resolution": scale,
            "source_file": str(p.relative_to(source)),
            "source_commit": commit,
            "finite_regions": int(
                np.isfinite(aggregated[label]).sum()
            ),
            "status": "native_extracted"
        })

    combined = pd.concat(
        [aggregated, tracers], axis=1
    )

    assert combined.shape == (scale, 57)

    aggregated.to_csv(
        folder / "aggregated_receptors.tsv",
        sep="\t"
    )

    tracers.to_csv(
        folder / "individual_tracers.tsv",
        sep="\t"
    )

    combined.to_csv(
        folder / "all_hansen_annotations.tsv",
        sep="\t"
    )

    print(
        f"Schaefer{scale}: "
        f"{combined.shape[0]} parcels, "
        f"{combined.shape[1]} annotations"
    )

pd.DataFrame(registry).to_csv(
    out / "hansen_annotation_registry.tsv",
    sep="\t", index=False
)

qc = {
    "source": "Hansen receptor atlas",
    "source_commit": commit,
    "resolutions": [100, 400],
    "aggregated_receptors": 19,
    "individual_tracers": 38,
    "unique_annotation_labels": 57,
    "harmonization_status": "pending",
    "cell_type_extraction_status": "pending"
}

(out / "hansen_extraction_qc.json").write_text(
    json.dumps(qc, indent=2)
)

print(json.dumps(qc, indent=2))
print("PASS_HANSEN_NATIVE_EXTRACTION")


# Autoradiography: preserve native anatomical regions.

auto = source / "data/autoradiography"
auto_out = out / "autoradiography_native"
auto_out.mkdir(exist_ok=True)

region_names = np.load(
    auto / "RegionNames.npy", allow_pickle=True
).astype(str).ravel()

receptor_names = np.load(
    auto / "ReceptorNames.npy", allow_pickle=True
).astype(str).ravel()

for p in sorted(auto.glob("ReceptData*.npy")):
    values = np.load(p, allow_pickle=False)

    print(p.name, values.shape)

    expected = (len(region_names), len(receptor_names))

    if values.shape != expected:
        print("QC_PENDING: incompatible dimensions", p.name)
        continue

    df = pd.DataFrame(
        values,
        index=region_names,
        columns=receptor_names
    )

    df.index.name = "source_region"

    df.to_csv(
        auto_out / f"{p.stem}.tsv",
        sep="\t"
    )

    print("EXTRACTED:", p.stem, df.shape)

print("PASS_AUTORADIOGRAPHY_EXPORT")

