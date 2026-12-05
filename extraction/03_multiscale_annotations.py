

# BIGBRAIN_HISTOLOGICAL_EXTRACTION

def extract_bigbrain():
    import argparse
    import json
    import re
    from pathlib import Path

    import nibabel as nib
    import numpy as np
    import pandas as pd

    parser = argparse.ArgumentParser()
    parser.add_argument("--bigbrain", action="store_true")
    parser.add_argument("--root", required=True)
    parser.add_argument("--base", required=True)
    parser.add_argument("--atlas", type=int, required=True)
    args = parser.parse_args()

    root = Path(args.root)
    n = args.atlas
    nc = n - 16

    source = (
        root / "sources/cytoarchitecture/BigBrain_measurements"
        / "BBW_BigData/spaces/tpl-fsaverage"
    )

    refs = root / "sources/schaefer_reference/surface"

    atlas_name = (
        f"atlas_schaefer{nc}-17N_TianS1-16_merged"
    )

    meta = pd.read_csv(
        Path(args.base) / "atlases/custom"
        / atlas_name / "atlas_metadata.csv"
    )

    id_col = next(
        c for c in ["roi", "node_index", "region_id", "id"]
        if c in meta.columns
    )

    def normalize(x):
        return re.sub(r"[^a-z0-9]", "", str(x).lower())

    lookup = {
        normalize(row["label"]): int(row[id_col])
        for _, row in meta.iterrows()
    }

    features = {
        **{f"layer{i}": "shape.gii" for i in range(1, 7)},
        **{f"Hist_G{i}": "shape.gii" for i in range(1, 3)},
        **{f"Micro_G{i}": "curv" for i in range(1, 3)},
        **{f"Func_G{i}": "curv" for i in range(1, 4)}
    }

    result = pd.DataFrame(
        index=pd.Index(range(1, n + 1), name="region_id")
    )

    coverage = result.copy()
    registry = []

    for feature, extension in features.items():
        result[feature] = np.nan
        coverage[feature] = np.nan

        for hemi, prefix in [("L", "lh"), ("R", "rh")]:
            annot = refs / (
                f"{prefix}.Schaefer2018_{nc}Parcels_"
                "17Networks_order.annot"
            )

            labels, _, names = nib.freesurfer.read_annot(
                str(annot), orig_ids=False
            )

            f = source / (
                f"tpl-fsaverage_hemi-{hemi}_den-164k_"
                f"desc-{feature}.{extension}"
            )

            if extension == "curv":
                values = nib.freesurfer.read_morph_data(str(f))
            else:
                values = np.asarray(
                    nib.load(str(f)).agg_data()
                ).squeeze()

            assert values.ndim == 1
            assert len(values) == len(labels), f

            matched = set()

            for k, name in enumerate(names):
                key = normalize(name.decode())
                roi = lookup.get(key)

                if roi is None or roi > nc:
                    continue

                mask = labels == k
                valid = mask & np.isfinite(values)

                if feature.startswith("layer"):
                    valid &= values > 0

                if mask.sum():
                    coverage.loc[roi, feature] = (
                        valid.sum() / mask.sum()
                    )

                if valid.any():
                    result.loc[roi, feature] = values[valid].mean()

                matched.add(roi)

            assert len(matched) == nc // 2, (
                feature, hemi, len(matched)
            )

            registry.append({
                "annotation": feature,
                "hemisphere": hemi,
                "source_file": str(f),
                "matched_parcels": len(matched),
                "space": "fsaverage164k"
            })

    assert result.iloc[nc:].isna().all().all()

    out = root / f"multiscale/atlas{n}_bigbrain"
    out.mkdir(parents=True, exist_ok=True)

    result.to_csv(out / "annotations.tsv", sep="\t")
    coverage.to_csv(out / "vertex_coverage.tsv", sep="\t")

    pd.DataFrame(registry).to_csv(
        out / "annotation_registry.tsv",
        sep="\t", index=False
    )

    report = {
        "status": "BIGBRAIN_EXTRACTION_QC_PENDING",
        "atlas": n,
        "annotations": len(features),
        "finite_parcels": result.notna().sum().to_dict(),
        "subcortical_values": "not available",
        "aggregation": "finite vertex mean",
        "layer_nonpositive_values_excluded": True
    }

    (out / "extraction_qc.json").write_text(
        json.dumps(report, indent=2)
    )

    print(json.dumps(report, indent=2))


if "--bigbrain" in __import__("sys").argv:
    extract_bigbrain()
    raise SystemExit(0)




# EXPANDED_SURFACE_EXTRACTION
def extract_surface_annotations():
    import argparse
    import json
    import re
    from collections import defaultdict
    from pathlib import Path

    import numpy as np
    import pandas as pd
    import nibabel as nib

    from netneurotools import datasets
    from neuromaps import transforms
    from neuromaps.images import dlabel_to_gifti, annot_to_gifti

    parser = argparse.ArgumentParser()
    parser.add_argument("--surface", action="store_true")
    parser.add_argument("--base", required=True)
    parser.add_argument("--root", required=True)
    parser.add_argument("--atlas", required=True, type=int)
    args = parser.parse_args()

    root = Path(args.root)
    n = args.atlas
    c = n - 16

    out = root / "multiscale" / f"atlas{n}_surface"
    out.mkdir(parents=True, exist_ok=True)

    meta = pd.read_csv(
        Path(args.base) / "atlases/custom" /
        f"atlas_schaefer{c}-17N_TianS1-16_merged" /
        "atlas_metadata.csv"
    )

    def normalize(x):
        return re.sub(
            r"[^a-z0-9]", "", str(x).lower()
        )

    id_col = next(
        k for k in ["roi", "node_index", "region_id", "id"]
        if k in meta.columns
    )

    target = {
        normalize(row.label): int(row[id_col])
        for _, row in meta.iterrows()
        if int(row[id_col]) <= c
    }

    assert len(target) == c

    key = f"{c}Parcels17Networks"
    cache = Path.home() / "nnt-data"

    parcellations = {}

    def get_parcellation(space, density):
        pair = (space, density)

        if pair in parcellations:
            return parcellations[pair]

        if pair == ("fsLR", "32k"):
            atlas = datasets.fetch_schaefer2018(
                "fslr32k", data_dir=str(cache),
                verbose=0
            )
            parc = dlabel_to_gifti(atlas[key])

        elif space == "fsaverage":
            version = {
                "10k": "fsaverage5",
                "41k": "fsaverage6",
                "164k": "fsaverage"
            }[density]

            atlas = datasets.fetch_schaefer2018(
                version, data_dir=str(cache),
                verbose=0
            )

            parc = annot_to_gifti(tuple(atlas[key]))

        else:
            raise ValueError(f"Unsupported atlas: {pair}")

        parcellations[pair] = parc
        return parc

    pattern = re.compile(
        r"source-(.+?)_desc-(.+?)_space-(.+?)"
        r"_den-(.+?)_hemi-([LR])_.*\.gii$"
    )

    groups = defaultdict(dict)

    for path in sorted(
        (root / "sources/neuromaps").rglob("*.func.gii")
    ):
        match = pattern.match(path.name)

        if match:
            source, desc, space, density, hemi = match.groups()
            groups[(source, desc, space, density)][hemi] = path

    maps = {}
    coverage = {}
    registry = []

    for (source, desc, space, density), files in groups.items():

        annotation = f"{source}_{desc}_{space}_{density}"

        vector = np.full(n, np.nan)
        fraction = np.full(n, np.nan)

        row = {
            "annotation": annotation,
            "source": source,
            "descriptor": desc,
            "source_space": space,
            "source_density": density,
            "hemispheres": "".join(sorted(files)),
            "source_files": ";".join(
                str(v) for v in files.values()
            )
        }

        try:
            target_space = space
            target_density = density
            transformation = "native"

            if space.lower() == "fslr" and density != "32k":
                target_space = "fsLR"
                target_density = "32k"
                transformation = f"fsLR-{density}_to_32k"

            elif space.lower() == "civet":
                target_space = "fsLR"
                target_density = "32k"
                transformation = f"CIVET-{density}_to_fsLR32k"

            parc = get_parcellation(
                target_space, target_density
            )

            mapped_ids = set()

            for hemi, path in files.items():

                data = nib.load(str(path))

                if transformation != "native":
                    transform = (
                        transforms.civet_to_fslr
                        if space.lower() == "civet"
                        else transforms.fslr_to_fslr
                    )

                    data = transform(
                        str(path),
                        target_density="32k",
                        hemi=hemi
                    )

                    if isinstance(data, (tuple, list)):
                        assert len(data) == 1
                        data = data[0]

                if isinstance(data, (str, Path)):
                    data = nib.load(str(data))

                par = parc[0 if hemi == "L" else 1]

                if isinstance(par, (str, Path)):
                    par = nib.load(str(par))

                values = np.asarray(
                    data.agg_data()
                ).squeeze().astype(float)

                labels = np.asarray(
                    par.agg_data()
                ).squeeze().astype(int)

                assert values.ndim == labels.ndim == 1
                assert values.shape == labels.shape

                names = {
                    int(item.key): item.label
                    for item in par.labeltable.labels
                }

                for label in np.unique(labels):
                    if label == 0:
                        continue

                    name = normalize(names[label])

                    if name not in target:
                        raise ValueError(
                            f"Unmatched parcel label: {names[label]}"
                        )

                    region = target[name]

                    assert region not in mapped_ids
                    mapped_ids.add(region)

                    parcel_values = values[labels == label]
                    valid = np.isfinite(parcel_values)

                    fraction[region-1] = valid.mean()

                    if valid.any():
                        vector[region-1] = (
                            parcel_values[valid].mean()
                        )

            assert len(mapped_ids) == c * len(files) // 2
            assert np.isnan(vector[c:]).all()

            maps[annotation] = vector
            coverage[annotation] = fraction

            row.update({
                "status": "EXTRACTED_QC_PENDING",
                "transformation": transformation,
                "finite_parcels": int(np.isfinite(vector).sum()),
                "error": ""
            })

        except Exception as e:
            row.update({
                "status": "FAILED",
                "finite_parcels": 0,
                "error": repr(e)
            })

        registry.append(row)
        print(annotation, row["status"], row.get("error", ""))

    index = pd.Index(range(1, n+1), name="region_id")

    pd.DataFrame(maps, index=index).to_csv(
        out / "annotations.tsv", sep="\t"
    )

    pd.DataFrame(coverage, index=index).to_csv(
        out / "finite_vertex_coverage.tsv", sep="\t"
    )

    pd.DataFrame(registry).to_csv(
        out / "annotation_registry.tsv",
        sep="\t", index=False
    )

    report = {
        "status": "SURFACE_EXTRACTION_QC_PENDING",
        "atlas": n,
        "candidate_representations": len(groups),
        "extracted_representations": len(maps),
        "failed_representations": len(groups)-len(maps),
        "subcortical_values": "not available",
        "aggregation": "finite vertex mean"
    }

    (out / "extraction_qc.json").write_text(
        json.dumps(report, indent=2)
    )

    print(json.dumps(report, indent=2))

    if not maps:
        raise RuntimeError("No surface annotations extracted")


if __name__ == "__main__":
    import sys as _surface_sys
    if "--surface" in _surface_sys.argv:
        extract_surface_annotations()
        raise SystemExit(0)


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

