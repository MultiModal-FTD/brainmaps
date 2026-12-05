"""Spatial harmonization and quality control."""

import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment


def build_crosswalk(base, root, n):

    out = root / "harmonization" / f"atlas{n+16}"
    out.mkdir(parents=True, exist_ok=True)

    source = (
        root / "sources/schaefer_reference"
        / f"Schaefer2018_{n}Parcels_7Networks_order_FSLMNI152_2mm.nii.gz"
    )

    name = f"atlas_schaefer{n}-17N_TianS1-16_merged"

    target = (
        base / "atlases/custom" / name
        / f"{name}.nii.gz"
    )

    a = nib.load(source)
    b = nib.load(target)

    assert a.shape == b.shape, "Grid mismatch"
    assert np.allclose(a.affine, b.affine), "Affine mismatch"

    x = np.asarray(a.dataobj).astype(int)
    y = np.asarray(b.dataobj).astype(int)

    assert set(np.unique(x)) - {0} == set(range(1, n+1))
    assert set(np.unique(y)) - {0} == set(range(1, n+17))

    valid = (
        (x > 0) & (x <= n)
        & (y > 0) & (y <= n)
    )

    overlap = np.bincount(
        (x[valid]-1)*n + y[valid]-1,
        minlength=n*n
    ).reshape(n, n)

    rows, cols = linear_sum_assignment(-overlap)

    records = []

    for i, j in zip(rows, cols):

        shared = int(overlap[i, j])

        source_total = int(
            ((x == i+1) & (y <= n)).sum()
        )

        target_total = int((y == j+1).sum())

        source_fraction = shared / max(source_total, 1)
        target_fraction = shared / max(target_total, 1)

        records.append({
            "source_7N": int(i+1),
            "target_17N": int(j+1),
            "shared_voxels": shared,
            "source_overlap": source_fraction,
            "target_overlap": target_fraction,
            "tian_overwritten_voxels": int(
                ((x == i+1) & (y > n)).sum()
            )
        })

    df = pd.DataFrame(records)

    df.to_csv(
        out / "schaefer_crosswalk.tsv",
        sep="\t", index=False
    )

    passed = bool(
        df.source_overlap.min() >= 0.95
        and df.target_overlap.min() >= 0.95
        and df.target_17N.nunique() == n
    )

    qc = {
        "status": (
            "PASS_SCHAEFER_CROSSWALK"
            if passed else "FAIL_SCHAEFER_CROSSWALK"
        ),
        "n_cortical_parcels": n,
        "min_source_overlap": float(df.source_overlap.min()),
        "min_target_overlap": float(df.target_overlap.min()),
        "source_atlas": str(source),
        "target_atlas": str(target),
        "subcortical_assignment": "not applicable"
    }

    (out / "crosswalk_qc.json").write_text(
        json.dumps(qc, indent=2)
    )

    print(json.dumps(qc, indent=2))

    assert passed, "Crosswalk requires review"


def main():

    ap = argparse.ArgumentParser()

    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--atlas", type=int, choices=[116, 416],
                    required=True)

    args = ap.parse_args()

    build_crosswalk(
        args.base, args.root, args.atlas-16
    )


if __name__ == "__main__":
    main()
