#!/usr/bin/env python3

import argparse
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from abagen.images import check_atlas_info

parser = argparse.ArgumentParser()
parser.add_argument("--base", required=True)
parser.add_argument("--output", required=True)
args = parser.parse_args()

base = Path(args.base)
out = Path(args.output)
out.mkdir(parents=True, exist_ok=True)

for cortical_n in (100, 400):

    total = cortical_n + 16
    name = f"atlas{total}"

    folder = (
        base / "atlases/custom" /
        f"atlas_schaefer{cortical_n}-17N_TianS1-16_merged"
    )

    meta = pd.read_csv(folder / "atlas_metadata.csv")

    candidates = sorted(folder.glob("*.nii*"))
    matches = []

    for path in candidates:
        img = nib.load(path)
        data = np.asarray(img.dataobj)

        if data.ndim != 3:
            continue

        labels = np.unique(data)
        labels = labels[labels != 0]

        if np.array_equal(labels, np.arange(1, total + 1)):
            matches.append(path)

    if len(matches) != 1:
        raise RuntimeError(
            f"{name}: ambiguous atlas selection: {matches}"
        )

    atlas_path = matches[0]
    img = nib.load(atlas_path)
    data = np.asarray(img.dataobj)

    print(f"\n===== {name.upper()} =====")
    print("Atlas:", atlas_path)
    print("Metadata columns:", meta.columns.tolist())

    id_col = meta.columns[0]
    meta = meta.rename(columns={id_col: "id"})

    assert meta["id"].is_unique
    assert set(meta["id"]) == set(range(1, total + 1))

    rows = []

    for region_id in range(1, total + 1):

        voxels = np.argwhere(data == region_id)
        xyz = nib.affines.apply_affine(img.affine, voxels)

        x = xyz[:, 0]

        left = float(np.mean(x < 0))
        right = float(np.mean(x > 0))
        midline = float(np.mean(x == 0))

        nonmidline = left + right
        if nonmidline == 0:
            raise RuntimeError(f"No lateral voxels: {name}, {region_id}")

        if region_id <= cortical_n:
            hemisphere = meta.set_index("id").loc[
                region_id, "hemisphere"
            ]

            if hemisphere not in ("L", "R"):
                raise RuntimeError(
                    f"Invalid cortical hemisphere: {region_id}"
                )

            purity = (
                left if hemisphere == "L" else right
            ) / nonmidline

            if purity <= 0.5:
                raise RuntimeError(
                    f"Hemisphere conflict: {name}, {region_id}"
                )

            if purity < 0.95:
                print(
                    f"QC_WARNING: {name}, region {region_id}, "
                    f"hemisphere={hemisphere}, purity={purity:.4f}"
                )

        elif left / nonmidline >= 0.95:
            hemisphere = "L"
        elif right / nonmidline >= 0.95:
            hemisphere = "R"
        else:
            raise RuntimeError(
                f"Ambiguous hemisphere: {name}, "
                f"region {region_id}, L={left}, R={right}"
            )

        structure = (
            "cortex" if region_id <= cortical_n
            else "subcortex/brainstem"
        )

        rows.append({
            "id": region_id,
            "hemisphere": hemisphere,
            "structure": structure,
            "n_voxels": len(voxels),
            "centroid_x": float(x.mean()),
            "fraction_left": left,
            "fraction_right": right,
            "fraction_midline": midline
        })

    qc = pd.DataFrame(rows)

    info = qc[["id", "hemisphere", "structure"]].copy()

    if "hemisphere" in meta.columns:
        original = meta.set_index("id")["hemisphere"]
        for row in info.itertuples():
            if row.id <= cortical_n:
                expected = original.loc[row.id]
                if expected != row.hemisphere:
                    raise RuntimeError(
                        f"Cortical hemisphere mismatch: {row.id}"
                    )

    check_atlas_info(info, np.arange(1, total + 1))

    info.to_csv(
        out / f"{name}_abagen_info.csv",
        index=False
    )

    qc.to_csv(
        out / f"{name}_hemisphere_qc.tsv",
        sep="\t",
        index=False
    )

    (out / f"{name}_image_path.txt").write_text(
        str(atlas_path) + "\n"
    )

    print(info.groupby(["structure", "hemisphere"]).size())
    print(qc.tail(16).to_string(index=False))
    print("PASS_ABAGEN_ATLAS_METADATA")

