#!/usr/bin/env python3


def extract_volumetric_annotations(root, atlas, atlas_image, cache):
    from pathlib import Path
    import numpy as np
    import pandas as pd
    import nibabel as nib
    from nilearn.image import resample_to_img
    import json

    root = Path(root)
    out = root / "multiscale" / f"atlas{atlas}_volumetric"
    out.mkdir(parents=True, exist_ok=True)

    target = nib.load(atlas_image)
    labels = np.asarray(target.dataobj).astype(int)

    nodes = np.arange(1, atlas + 1)

    assert set(np.unique(labels)) - {0} == set(nodes)

    sources = [
        root / "sources/neuromaps",
        Path(cache)
    ]

    files = {}

    for source in sources:
        if source.exists():
            for f in sorted(source.rglob("*.nii.gz")):
                if "space-MNI152" in f.name and "desc-" in f.name:
                    files.setdefault(f.name, f)

    assert files, "No local MNI152 annotations found"

    maps = {}
    coverage = {}
    registry = []

    for name, f in files.items():
        try:
            img = nib.load(str(f))

            # SINGLETON_DIMENSION_COMPAT
            if len(img.shape) == 4 and img.shape[-1] == 1:
                import nibabel as _nib
                img = _nib.squeeze_image(img)
            if len(img.shape) != 3:
                raise ValueError("Not a scalar 3D annotation")

            resampled = resample_to_img(
                img,
                target,
                interpolation="linear",
                fill_value=np.nan,
                force_resample=True,
                copy_header=True
            )

            data = resampled.get_fdata()

            values = []
            fractions = []

            for node in nodes:
                x = data[labels == node]
                valid = np.isfinite(x)

                fractions.append(float(valid.mean()))

                values.append(
                    float(x[valid].mean())
                    if valid.any() else np.nan
                )

            maps[name] = values
            coverage[name] = fractions

            registry.append({
                "annotation": name,
                "source_file": str(f),
                "status": "EXTRACTED_QC_PENDING",
                "finite_parcels": int(
                    np.isfinite(values).sum()
                )
            })

            print("EXTRACTED", name, flush=True)

        except Exception as e:
            registry.append({
                "annotation": name,
                "source_file": str(f),
                "status": "FAILED",
                "error": str(e)
            })
            print("FAILED", name, str(e), flush=True)

    pd.DataFrame(
        maps, index=nodes
    ).rename_axis("node_index").to_csv(
        out / "annotations.tsv", sep="\t"
    )

    pd.DataFrame(
        coverage, index=nodes
    ).rename_axis("node_index").to_csv(
        out / "finite_voxel_coverage.tsv", sep="\t"
    )

    pd.DataFrame(registry).to_csv(
        out / "annotation_registry.tsv",
        sep="\t", index=False
    )

    qc = {
        "status": "VOLUMETRIC_EXTRACTION_QC_PENDING",
        "atlas": atlas,
        "n_candidates": len(files),
        "n_extracted": len(maps),
        "n_failed": len(files) - len(maps),
        "surface_annotations": "pending",
        "source_specific_masks": "pending"
    }

    (out / "extraction_qc.json").write_text(
        json.dumps(qc, indent=2)
    )

    print(json.dumps(qc, indent=2))
    assert maps, "No annotations extracted"


if __name__ == "__main__":
    import sys

    if "--volumetric" in sys.argv:
        import argparse

        ap = argparse.ArgumentParser()
        ap.add_argument("--volumetric", action="store_true")
        ap.add_argument("--root", required=True)
        ap.add_argument("--atlas", type=int, required=True)
        ap.add_argument("--atlas-image", required=True)
        ap.add_argument("--cache", required=True)

        a = ap.parse_args()

        extract_volumetric_annotations(
            a.root, a.atlas, a.atlas_image, a.cache
        )

        sys.exit(0)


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

