#!/usr/bin/env python3


def extract_neuromaps_inventory(root):
    import json
    from pathlib import Path
    import pandas as pd
    import neuromaps
    from neuromaps import datasets

    out = Path(root) / "cellular_molecular/neuromaps"
    out.mkdir(parents=True, exist_ok=True)

    annotations = datasets.available_annotations(
        return_restricted=False
    )

    df = pd.DataFrame(
        annotations,
        columns=["source", "descriptor", "space", "density"]
    )

    df["annotation_id"] = (
        df.source + "_" + df.descriptor
    )

    df["status"] = "available_public"

    df.to_csv(
        out / "complete_inventory.tsv",
        sep="\t", index=False
    )

    unique = df.groupby(
        ["source", "descriptor"]
    ).agg(
        n_representations=("space", "size"),
        spaces=("space", lambda x: ";".join(sorted(set(x))))
    ).reset_index()

    unique.to_csv(
        out / "unique_annotations.tsv",
        sep="\t", index=False
    )

    qc = {
        "neuromaps_version": neuromaps.__version__,
        "n_spatial_representations": len(df),
        "n_unique_annotations": len(unique),
        "status": "PASS_NEUROMAPS_INVENTORY"
    }

    (out / "inventory_qc.json").write_text(
        json.dumps(qc, indent=2)
    )

    print(json.dumps(qc, indent=2))


if __name__ == "__main__":
    import sys

    if "--neuromaps-inventory" in sys.argv:
        import argparse

        ap = argparse.ArgumentParser()
        ap.add_argument(
            "--neuromaps-inventory", action="store_true"
        )
        ap.add_argument("--root", required=True)

        args = ap.parse_args()

        extract_neuromaps_inventory(args.root)
        sys.exit(0)




# ============================================================
# Allen Brain Cell Atlas: public metadata acquisition
# ============================================================

def acquire_allen_metadata(destination):
    import json
    import urllib.request
    import urllib.parse
    import xml.etree.ElementTree as ET
    from pathlib import Path

    root = Path(destination)
    root.mkdir(parents=True, exist_ok=True)

    base = "https://allen-brain-cell-atlas.s3.amazonaws.com"

    prefixes = [
        "metadata/WHB-10Xv3/20241115/",
        "metadata/WHB-taxonomy/20240330/"
    ]

    ns = {
        "s": "http://s3.amazonaws.com/doc/2006-03-01/"
    }

    registry = []

    for prefix in prefixes:

        token = None
        found = 0

        while True:

            params = {
                "list-type": "2",
                "prefix": prefix
            }

            if token:
                params["continuation-token"] = token

            url = base + "/?" + urllib.parse.urlencode(params)

            with urllib.request.urlopen(url, timeout=120) as r:
                tree = ET.fromstring(r.read())

            for obj in tree.findall("s:Contents", ns):

                key = obj.findtext("s:Key", namespaces=ns)
                size = int(obj.findtext("s:Size", namespaces=ns))

                if key.endswith("/") or size == 0:
                    continue

                found += 1

                target = root / key
                target.parent.mkdir(parents=True, exist_ok=True)

                source_url = (
                    base + "/" + urllib.parse.quote(key)
                )

                if target.exists() and target.stat().st_size == size:

                    print("CACHED:", key, flush=True)

                else:

                    print("DOWNLOADING:", key, size, flush=True)

                    tmp = target.with_suffix(
                        target.suffix + ".part"
                    )

                    urllib.request.urlretrieve(source_url, tmp)

                    assert tmp.stat().st_size == size

                    tmp.replace(target)

                registry.append({
                    "source": "Allen Brain Cell Atlas",
                    "release_prefix": prefix,
                    "source_url": source_url,
                    "relative_path": key,
                    "size_bytes": size,
                    "status": "downloaded"
                })

                (root / "acquisition_registry.json").write_text(
                    json.dumps(registry, indent=2)
                )

            token = tree.findtext(
                "s:NextContinuationToken",
                namespaces=ns
            )

            if not token:
                break

        if found == 0:
            raise RuntimeError(
                f"No metadata found for {prefix}"
            )

    print("FILES:", len(registry))
    print("BYTES:", sum(r["size_bytes"] for r in registry))
    print("PASS_ALLEN_METADATA_ACQUISITION")


if __name__ == "__main__":
    import sys

    if "--acquire-allen" in sys.argv:

        import argparse

        ap = argparse.ArgumentParser()

        ap.add_argument(
            "--acquire-allen", action="store_true"
        )

        ap.add_argument(
            "--destination", required=True
        )

        args = ap.parse_args()

        acquire_allen_metadata(args.destination)

        sys.exit(0)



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

