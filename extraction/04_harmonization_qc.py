"""Spatial harmonization and quality control."""


# HANSEN_COGNITIVE_HARMONIZATION
def harmonize_hansen_cognitive():
    import argparse
    import json
    from pathlib import Path
    import numpy as np
    import pandas as pd
    import nibabel as nib
    from scipy.spatial.distance import cdist
    from scipy.optimize import linear_sum_assignment
    from nibabel.affines import apply_affine

    parser = argparse.ArgumentParser()
    parser.add_argument("--hansen-cognitive", action="store_true")
    parser.add_argument("--base", required=True)
    parser.add_argument("--root", required=True)
    parser.add_argument("--atlas", type=int, required=True)
    args = parser.parse_args()

    root = Path(args.root)
    base = Path(args.base)
    n = args.atlas
    c = n - 16

    out = root / "harmonization" / f"atlas{n}"
    out.mkdir(parents=True, exist_ok=True)

    ref = nib.load(
        root / "sources/schaefer_reference" /
        f"Schaefer2018_{c}Parcels_7Networks_order_FSLMNI152_2mm.nii.gz"
    )

    target = nib.load(
        base / "atlases/custom" /
        f"atlas_schaefer{c}-17N_TianS1-16_merged" /
        f"atlas_schaefer{c}-17N_TianS1-16_merged.nii.gz"
    )

    assert ref.shape == target.shape
    assert np.allclose(ref.affine, target.affine)

    a = np.asarray(ref.dataobj).astype(int)
    b = np.asarray(target.dataobj).astype(int)

    overlap = np.zeros((c, c), dtype=int)
    centers = []

    for i in range(1, c + 1):
        mask = a == i
        centers.append(
            apply_affine(
                ref.affine,
                np.argwhere(mask).mean(axis=0)
            )
        )
        overlap[i-1] = np.bincount(
            b[mask], minlength=n+1
        )[1:c+1]

    src_idx, dst_idx = linear_sum_assignment(-overlap)

    assert len(src_idx) == c
    assert np.all(
        overlap[src_idx, dst_idx] ==
        overlap.sum(axis=1)[src_idx]
    )
    assert np.all(
        overlap[src_idx, dst_idx] ==
        overlap.sum(axis=0)[dst_idx]
    )

    source_to_target = dict(
        zip(src_idx + 1, dst_idx + 1)
    )

    native = (
        root / "cellular_molecular" /
        f"schaefer{c}_native"
    )

    coords = pd.read_csv(
        native / "source_coordinates.tsv", sep="\t"
    )

    receptors = pd.read_csv(
        native / "all_hansen_annotations.tsv", sep="\t"
    )

    assert len(coords) == len(receptors) == c
    assert coords.parcel.tolist() == receptors.source_parcel.tolist()

    distances = cdist(
        coords[["x", "y", "z"]].to_numpy(),
        np.asarray(centers)
    )

    rows, cols = linear_sum_assignment(distances)

    audit = pd.DataFrame({
        "source_parcel": coords.parcel.iloc[rows].to_numpy(),
        "expected_source_id": rows + 1,
        "coordinate_matched_id": cols + 1,
        "distance_mm": distances[rows, cols]
    })

    audit.to_csv(
        out / "hansen_coordinate_audit.tsv",
        sep="\t", index=False
    )

    if not np.array_equal(rows, cols):
        raise RuntimeError(
            "Hansen coordinate ordering requires review. "
            "See hansen_coordinate_audit.tsv."
        )

    def reorder(frame):
        frame = frame.copy()
        frame.index = [
            source_to_target[i]
            for i in range(1, c+1)
        ]
        frame.index.name = "region_id"
        return frame.reindex(range(1, n+1))

    h = reorder(receptors.drop(columns="source_parcel"))

    assert h.shape == (n, 57)
    assert h.iloc[c:].isna().all().all()

    h.to_csv(
        out / "hansen_annotations.tsv", sep="\t"
    )

    report = {
        "atlas": n,
        "hansen_annotations": h.shape[1],
        "hansen_cortical_regions": c,
        "maximum_centroid_distance_mm": float(
            audit.distance_mm.max()
        ),
        "subcortical_values": "not available",
        "cognitive_annotations": 0
    }

    if c == 100:
        cognitive = pd.read_csv(
            root / "multiscale/cognitive_native/ns_scale100.tsv",
            sep="\t"
        )

        labels = cognitive.iloc[:, 0].astype(str)
        assert labels.is_unique
        assert labels.str.startswith("7Networks_").all()

        # Independently validate label ordering against
        # the seven-network FreeSurfer annotation files.
        expected = []

        for hemi in ("lh", "rh"):
            name = (
                f"{hemi}.Schaefer2018_100Parcels_"
                "7Networks_order.annot"
            )

            candidates = list(
                (root / "sources/schaefer_reference").rglob(name)
            )

            if not candidates:
                candidates = list(
                    (Path.home() / "nnt-data").rglob(name)
                )

            if not candidates:
                raise RuntimeError(
                    f"Missing label reference: {name}"
                )

            _, _, names = nib.freesurfer.read_annot(
                str(candidates[0])
            )

            expected.extend([
                v.decode() for v in names
                if v.decode().startswith("7Networks_")
            ])

        assert len(expected) == 100
        assert set(labels) == set(expected)

        cognitive = cognitive.set_index(
            cognitive.columns[0]
        ).loc[expected]

        cognitive = reorder(cognitive)
        cognitive.columns = [
            f"neurosynth_{v}" for v in cognitive.columns
        ]

        assert cognitive.shape == (116, 124)

        cognitive.to_csv(
            out / "cognitive_annotations.tsv", sep="\t"
        )

        report["cognitive_annotations"] = cognitive.shape[1]

    report["status"] = "PASS_HANSEN_COGNITIVE_HARMONIZATION"

    (out / "hansen_cognitive_qc.json").write_text(
        json.dumps(report, indent=2)
    )

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    import sys as _hc_sys
    if "--hansen-cognitive" in _hc_sys.argv:
        harmonize_hansen_cognitive()
        raise SystemExit(0)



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
