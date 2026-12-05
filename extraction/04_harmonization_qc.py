"""Spatial harmonization and quality control."""


# DEVELOPMENTAL_MRI_HARMONIZATION
def harmonize_developmental_mri():
    import argparse
    import json
    import re
    from pathlib import Path
    import nibabel as nib
    import numpy as np
    import pandas as pd

    parser = argparse.ArgumentParser()
    parser.add_argument("--developmental-harmonization", action="store_true")
    parser.add_argument("--root", required=True)
    parser.add_argument("--atlas", type=int, choices=[116,416], required=True)
    args = parser.parse_args()

    root = Path(args.root)
    n = args.atlas - 16

    source = root / "sources/developmental_mri/CTdev"
    native = root / "multiscale/developmental_mri_native"
    out = root / f"multiscale/atlas{args.atlas}_developmental_mri"
    out.mkdir(parents=True, exist_ok=True)

    x = pd.read_csv(
        native / "normative_trajectories.tsv.gz",
        sep="\t"
    )

    regions = [
        c for c in x.columns
        if c.endswith("_thickness")
        and c.startswith(("lh_", "rh_"))
    ]

    def norm(v):
        return re.sub(
            r"[^a-z0-9]", "",
            v.lower().replace("&", "and")
        )

    lookup = {norm(c): c for c in regions}
    assert len(lookup) == 148

    hist = pd.read_csv(
        root / "sources/schaefer_reference/historical"
        / f"atlas{args.atlas}_historical_lookup.tsv",
        sep="\t"
    )

    target = {
        norm(r.target_label): int(r.target_id)
        for r in hist.itertuples(index=False)
    }

    weights = np.zeros((n, len(regions)))
    coverage = np.zeros(n)
    records = []
    seen = set()

    for hemi, prefix in [("L","lh"), ("R","rh")]:
        d = nib.load(
            source / "templates"
            / f"destrieux.fsa.10k.{hemi}.label.gii"
        )

        dl = np.asarray(d.agg_data())
        names = d.labeltable.get_labels_as_dict()

        sp = (
            Path.home() / "nnt-data/atl-schaefer2018/fsaverage5"
            / f"atl-Schaefer2018_space-fsaverage5_hemi-{hemi}_desc-{n}Parcels17Networks_deterministic.annot"
        )

        sl, _, sn = nib.freesurfer.read_annot(sp)

        assert len(dl) == len(sl) == 10242

        for i, name in enumerate(sn):
            name = name.decode()
            key = norm(name)

            if key not in target:
                assert not any(sl == i) or key in {
                    "unknown", "medialwall", "background",
                    "backgroundfreesurferdefinedmedialwall"
                }, name
                continue

            node = target[key]
            assert node not in seen
            seen.add(node)

            mask = sl == i
            total = int(mask.sum())
            assert total > 0

            for code, label in names.items():
                if code == 0:
                    continue

                col = lookup[
                    norm(f"{prefix}_{label}_thickness")
                ]

                count = int((mask & (dl == code)).sum())

                if count:
                    weights[node-1, regions.index(col)] = count

                    records.append({
                        "node_index": node,
                        "source_region": col,
                        "shared_vertices": count,
                        "target_vertices": total,
                        "target_fraction": count/total
                    })

            coverage[node-1] = weights[node-1].sum()/total

    assert seen == set(range(1,n+1))
    assert np.all(coverage >= 0.8), coverage.min()

    weights /= weights.sum(axis=1, keepdims=True)

    pd.DataFrame(records).to_csv(
        out / "surface_crosswalk.tsv",
        sep="\t", index=False
    )

    matrix = pd.DataFrame(
        index=pd.Index(
            range(1,args.atlas+1),
            name="node_index"
        )
    )

    trajectories = []

    for sex, g in x[np.isclose(x.cent,0.5)].groupby("sex"):
        g = g.sort_values("tp")
        age = g.tp.to_numpy(float)
        assert np.all(np.diff(age)>0)

        values = g[regions].to_numpy(float)
        assert np.isfinite(values).all()

        y = values @ weights.T
        rate = np.gradient(y, age, axis=0)

        for j, a in enumerate(age):
            trajectories.append(
                pd.DataFrame({
                    "sex": sex,
                    "age": a,
                    "node_index": np.arange(1,n+1),
                    "thickness": y[j],
                    "annual_rate": rate[j]
                })
            )

        def add(name, values):
            matrix[f"{sex}__{name}"] = np.r_[
                values, np.full(16,np.nan)
            ]

        for a in [5,10,15,20,25,30,40,50,60,70,80,90]:
            if age.min() <= a <= age.max():
                add(
                    f"thickness_age{a}",
                    np.array([
                        np.interp(a,age,y[:,j])
                        for j in range(n)
                    ])
                )

                add(
                    f"thinning_rate_age{a}",
                    np.array([
                        -np.interp(a,age,rate[:,j])
                        for j in range(n)
                    ])
                )

        peak = np.argmax(y,axis=0)
        peak_age = age[peak].astype(float)
        boundary = (peak==0)|(peak==len(age)-1)

        add("maximum_observed_thickness", y.max(axis=0))
        add("age_maximum_observed_thickness", peak_age)

        peak_age[boundary] = np.nan
        add("interior_peak_thickness_age", peak_age)

        add("maximum_thinning_rate", -rate.min(axis=0))
        add("age_maximum_thinning", age[np.argmin(rate,axis=0)])

        for lo,hi in [(5,10),(10,15),(15,20),(20,30),(5,30)]:
            if age.min() <= lo < hi <= age.max():
                delta = np.array([
                    np.interp(hi,age,y[:,j])
                    - np.interp(lo,age,y[:,j])
                    for j in range(n)
                ])

                add(f"annual_thickness_change_{lo}_{hi}",delta/(hi-lo))

    matrix = matrix.dropna(axis=1,how="all")

    matrix.to_csv(out/"annotations.tsv",sep="\t")

    pd.concat(trajectories,ignore_index=True).to_csv(
        out/"harmonized_trajectories.tsv.gz",
        sep="\t",index=False
    )

    pd.DataFrame({
        "node_index": range(1,n+1),
        "destrieux_vertex_coverage": coverage
    }).to_csv(out/"regional_coverage.tsv",sep="\t",index=False)

    qc = {
        "status": "PASS_DEVELOPMENTAL_HARMONIZATION",
        "atlas": args.atlas,
        "annotations": matrix.shape[1],
        "minimum_vertex_coverage": float(coverage.min()),
        "mean_vertex_coverage": float(coverage.mean()),
        "method": "fsaverage5 vertex-overlap weighted trajectories",
        "age_range": [5,90],
        "subcortical_imputation": False,
        "boundary_peak_ages_excluded": True
    }

    (out/"extraction_qc.json").write_text(json.dumps(qc,indent=2))
    print(json.dumps(qc,indent=2))


if __name__ == "__main__":
    import sys
    if "--developmental-harmonization" in sys.argv:
        harmonize_developmental_mri()
        raise SystemExit(0)



# EXTRACTION_FREEZE_V1
def extraction_freeze_v1():
    import argparse
    import json
    from pathlib import Path
    import pandas as pd
    import numpy as np

    parser = argparse.ArgumentParser()
    parser.add_argument("--freeze-v1", action="store_true")
    parser.add_argument("--root", required=True)
    parser.add_argument("--atlas", type=int, required=True)
    a = parser.parse_args()

    root = Path(a.root)
    n = a.atlas
    core = root / f"integration/atlas{n}_core"
    out = root / f"integration/atlas{n}_freeze_v1"
    out.mkdir(parents=True, exist_ok=True)

    index = pd.Index(range(1, n+1), name="region_id")

    sources = {
        "core": core / "biological_annotations.tsv.gz",
        "surface": root / f"multiscale/atlas{n}_surface/annotations.tsv",
        "volumetric": root / f"multiscale/atlas{n}_volumetric/annotations.tsv",
        "bigbrain": root / f"multiscale/atlas{n}_bigbrain/annotations.tsv",
        "laminar": root / f"multiscale/atlas{n}_laminar/annotations.tsv",
        "pak": root / f"cellular_molecular/atlas{n}_pak/annotations.tsv",
        "mitobrain": root / f"cellular_molecular/atlas{n}_mitobrain/annotations.tsv",
        "developmental_mri": root / f"multiscale/atlas{n}_developmental_mri/annotations.tsv",
        "zhang": root / f"cellular_molecular/atlas{n}_zhang/cellular_annotations.tsv.gz",
    }

    matrices = []
    inventory = []
    registry = []

    for source, path in sources.items():
        try:
            if not path.is_file():
                raise FileNotFoundError(str(path))

            x = pd.read_csv(path, sep="\t", index_col=0)
            x.index = pd.to_numeric(x.index, errors="raise")
            assert x.index.is_unique
            assert set(x.index).issubset(set(index))
            if source == "core":
                assert set(x.index) == set(index)

            x = x.apply(pd.to_numeric, errors="raise")
            x = x.reindex(index)
            x = x.replace([np.inf, -np.inf], np.nan)

            if source != "core":
                x.columns = [f"{source}::{c}" for c in x.columns]

            assert x.columns.is_unique
            x = x.loc[:, x.notna().any(axis=0)]

            for c in x.columns:
                v = x[c]
                registry.append({
                    "annotation": c,
                    "source": source,
                    "source_file": str(path),
                    "finite_regions": int(v.notna().sum()),
                    "finite_cortical": int(v.iloc[:n-16].notna().sum()),
                    "finite_subcortical": int(v.iloc[n-16:].notna().sum()),
                    "constant": bool(v.nunique() <= 1),
                    "status": "PROVISIONAL_QC_PENDING"
                })

            matrices.append(x)
            inventory.append({
                "source": source,
                "status": "INCLUDED_PROVISIONAL",
                "annotations": x.shape[1]
            })

        except Exception as e:
            if source == "core":
                raise
            inventory.append({
                "source": source,
                "status": "DEFERRED",
                "reason": str(e)
            })

    result = pd.concat(matrices, axis=1)
    assert result.columns.is_unique
    assert result.shape[0] == n

    result.to_csv(
        out / "biological_annotations.tsv.gz",
        sep="\t", compression="gzip"
    )

    pd.DataFrame(registry).to_csv(
        out / "annotation_dictionary.tsv",
        sep="\t", index=False
    )

    pd.DataFrame(inventory).to_csv(
        out / "source_inventory.tsv",
        sep="\t", index=False
    )

    result.notna().sum(axis=1).rename(
        "available_annotations"
    ).to_csv(out / "regional_coverage.tsv", sep="\t")

    report = {
        "status": "PASS_EXTRACTION_FREEZE_V1_PROVISIONAL",
        "atlas": n,
        "regions": n,
        "annotations": result.shape[1],
        "missing_values_preserved": True,
        "sources": inventory,
        "scientific_validation": "pending",
        "native_anatomy_retained_separately": [
            "BrainSpan", "Allen", "HPA", "autoradiography"
        ],
        "remaining_work": [
            "Source-specific spatial masks and templates",
            "Four unavailable MEG representations",
            "Native anatomy harmonization",
            "Direct epigenomics",
            "Approved catalogue coverage audit",
            "Zhang Atlas416 repair"
        ]
    }

    (out / "integration_qc.json").write_text(
        json.dumps(report, indent=2)
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__" and "--freeze-v1" in __import__("sys").argv:
    extraction_freeze_v1()
    raise SystemExit(0)




# PARALLEL_SOURCE_READINESS
def audit_source_readiness():
    import argparse
    import json
    from pathlib import Path

    parser = argparse.ArgumentParser()
    parser.add_argument("--source-readiness", required=True)
    parser.add_argument("--root", required=True)
    args = parser.parse_args()

    root = Path(args.root)
    domain = args.source_readiness

    domains = {
        "developmental": ["brainspan"],
        "cellular": ["allen_cells"],
        "protein": ["protein", "hpa", "human_protein_atlas"],
        "histology": ["cytoarchitecture", "bigbrain"],
        "developmental_mri": ["developmental_mri", "enigma"],
        "epigenomics": ["epigenomics", "psychencode", "methylation"]
    }

    out = root / "source_readiness"
    out.mkdir(parents=True, exist_ok=True)

    if domain == "summary":
        reports = []

        for name in domains:
            p = out / f"{name}.json"

            if p.exists():
                reports.append(json.loads(p.read_text()))
            else:
                reports.append({
                    "domain": name,
                    "status": "AUDIT_MISSING"
                })

        (out / "summary.json").write_text(
            json.dumps(reports, indent=2)
        )

        print(json.dumps(reports, indent=2))
        return

    inventory = []

    for name in domains[domain]:
        directory = root / "sources" / name

        if not directory.exists():
            continue

        for p in directory.rglob("*"):
            if not p.is_file():
                continue

            if ".git" in p.parts:
                continue

            if not p.name.lower().endswith((
                ".csv", ".csv.gz", ".tsv", ".tsv.gz",
                ".nii", ".nii.gz", ".gii", ".mgh",
                ".mgz", ".h5", ".h5ad", ".parquet",
                ".zip", ".tar.gz", ".bed", ".bed.gz",
                ".bigwig", ".bw", ".npy", ".mat"
            )):
                continue

            size = p.stat().st_size

            if size == 0:
                continue

            inventory.append({
                "file": str(p.relative_to(root)),
                "bytes": size
            })

    report = {
        "domain": domain,
        "status": (
            "CANDIDATE_FILES_PRESENT"
            if inventory else "SOURCE_ACQUISITION_REQUIRED"
        ),
        "n_files": len(inventory),
        "total_bytes": sum(x["bytes"] for x in inventory),
        "scientific_validation": "pending",
        "files": inventory
    }

    (out / f"{domain}.json").write_text(
        json.dumps(report, indent=2)
    )

    print(domain, report["status"], len(inventory))


if __name__ == "__main__":
    import sys as _readiness_sys
    if "--source-readiness" in _readiness_sys.argv:
        audit_source_readiness()
        raise SystemExit(0)




# ALLEN_BRAINSPAN_ANATOMICAL_CROSSWALK
def harmonize_native_anatomy():
    import argparse
    import json
    from pathlib import Path
    import pandas as pd

    parser = argparse.ArgumentParser()
    parser.add_argument("--native-anatomy", action="store_true")
    parser.add_argument("--root", required=True)
    args = parser.parse_args()

    root = Path(args.root)
    out = root / "harmonization/native_anatomy"
    out.mkdir(parents=True, exist_ok=True)

    bs = pd.read_csv(
        root / "transcriptomics/brainspan_native/sample_metadata.tsv",
        sep="\t"
    )

    bs = bs[
        ["structure_id", "structure_acronym", "structure_name"]
    ].drop_duplicates()

    bs["structure_id"] = bs.structure_id.astype(str)

    candidates = list(
        (root / "sources/allen_cells")
        .rglob("*structure_map.csv")
    )

    allen = None

    for path in candidates:
        table = pd.read_csv(path)

        id_cols = [
            c for c in table.columns
            if table[c].astype(str)
            .str.startswith("DHBA:").any()
        ]

        roi_cols = [
            c for c in table.columns
            if table[c].astype(str)
            .str.startswith("Human ").any()
        ]

        if id_cols and roi_cols:
            allen = table.copy()
            allen["allen_roi"] = table[roi_cols[0]]
            allen["structure_id"] = (
                table[id_cols[0]].astype(str)
                .str.replace("DHBA:", "", regex=False)
            )
            break

    if allen is None:
        raise RuntimeError("Allen anatomical mapping not found")

    allen = allen[
        ["allen_roi", "structure_id"]
    ].drop_duplicates()

    counts = allen.groupby("allen_roi").structure_id.nunique()

    allen["n_structures"] = allen.allen_roi.map(counts)

    crosswalk = allen.merge(
        bs, on="structure_id", how="left"
    )

    crosswalk["match_status"] = "UNMATCHED"

    crosswalk.loc[
        crosswalk.structure_acronym.notna()
        & crosswalk.n_structures.eq(1),
        "match_status"
    ] = "EXACT_STRUCTURE_ID"

    crosswalk.loc[
        crosswalk.n_structures.gt(1),
        "match_status"
    ] = "COMBINED_SAMPLING_REGION"

    exact = crosswalk[
        crosswalk.match_status.eq("EXACT_STRUCTURE_ID")
    ].copy()

    crosswalk.to_csv(
        out / "complete_anatomical_crosswalk.tsv",
        sep="\t", index=False
    )

    exact.to_csv(
        out / "exact_anatomical_matches.tsv",
        sep="\t", index=False
    )

    report = {
        "status": "PASS_NATIVE_ANATOMICAL_CROSSWALK",
        "allen_regions": int(allen.allen_roi.nunique()),
        "brainspan_structures": int(bs.structure_id.nunique()),
        "exact_shared_structures": int(
            exact.structure_id.nunique()
        ),
        "exact_allen_regions": int(
            exact.allen_roi.nunique()
        ),
        "spatial_resolution": "native anatomical structures",
        "schaefer_projection": "not performed"
    }

    (out / "crosswalk_qc.json").write_text(
        json.dumps(report, indent=2)
    )

    print(exact.to_string(index=False))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    import sys as _native_sys
    if "--native-anatomy" in _native_sys.argv:
        harmonize_native_anatomy()
        raise SystemExit(0)




# INTEGRATED_CORE_ATLAS
def assemble_core_atlas():
    import argparse
    import json
    from pathlib import Path

    import numpy as np
    import pandas as pd

    parser = argparse.ArgumentParser()
    parser.add_argument("--assemble-core", action="store_true")
    parser.add_argument("--root", required=True)
    parser.add_argument("--atlas", required=True, type=int)
    args = parser.parse_args()

    root = Path(args.root)
    n = args.atlas
    c = n - 16

    out = root / "integration" / f"atlas{n}_core"
    out.mkdir(parents=True, exist_ok=True)

    tx = root / "transcriptomics" / f"atlas{n}"
    hz = root / "harmonization" / f"atlas{n}"

    sources = [
        ("AHBA", "gene_expression",
         tx / "all_genes.tsv.gz"),

        ("GO_Reactome", "pathway_expression",
         tx / "pathway_maps/pathway_expression_maps.tsv.gz"),

        ("FTD_catalogue", "gene_category_signature",
         tx / "gene_category_signatures/category_signatures.tsv"),

        ("Hansen", "neurochemical",
         hz / "hansen_annotations.tsv")
    ]

    if n == 116:
        sources.append(
            ("Neurosynth", "cognitive",
             hz / "cognitive_annotations.tsv")
        )

    frames = []
    registry = []
    inventory = []

    for source, category, path in sources:

        if not path.is_file():
            raise FileNotFoundError(path)

        frame = pd.read_csv(
            path, sep="\t", index_col="region_id"
        )

        frame.index = frame.index.astype(int)

        assert frame.index.is_unique
        assert set(frame.index) == set(range(1, n+1))
        assert frame.columns.is_unique

        frame = frame.reindex(range(1, n+1))
        frame = frame.apply(pd.to_numeric, errors="raise")

        assert not np.isinf(frame.to_numpy()).any()

        original_names = list(frame.columns)

        frame.columns = [
            f"{source}::{name}"
            for name in original_names
        ]

        for original, annotation in zip(
            original_names, frame.columns
        ):
            values = frame[annotation]
            cortex = values.iloc[:c]
            subcortex = values.iloc[c:]

            registry.append({
                "annotation_id": annotation,
                "annotation_label": original,
                "source": source,
                "biological_category": category,
                "source_file": str(path.relative_to(root)),
                "finite_regions": int(values.notna().sum()),
                "cortical_coverage": float(cortex.notna().mean()),
                "subcortical_coverage": float(
                    subcortex.notna().mean()
                ),
                "constant_cortex": bool(
                    cortex.dropna().nunique() <= 1
                ),
                "constant_subcortex": bool(
                    subcortex.dropna().nunique() <= 1
                ),
                "integration_status": "CORE_PROVISIONAL"
            })

        frames.append(frame)

        inventory.append({
            "source": source,
            "category": category,
            "n_annotations": frame.shape[1]
        })

    matrix = pd.concat(frames, axis=1)
    matrix.index.name = "region_id"

    assert matrix.columns.is_unique
    assert matrix.shape[0] == n

    dictionary = pd.DataFrame(registry)

    assert dictionary.annotation_id.tolist() == list(
        matrix.columns
    )

    matrix.to_csv(
        out / "biological_annotations.tsv.gz",
        sep="\t", compression="gzip"
    )

    dictionary.to_csv(
        out / "annotation_dictionary.tsv",
        sep="\t", index=False
    )

    pd.DataFrame(inventory).to_csv(
        out / "source_inventory.tsv",
        sep="\t", index=False
    )

    coverage = pd.DataFrame({
        "region_id": matrix.index,
        "finite_annotations": matrix.notna().sum(axis=1),
        "missing_annotations": matrix.isna().sum(axis=1)
    })

    coverage.to_csv(
        out / "regional_coverage.tsv",
        sep="\t", index=False
    )

    report = {
        "status": "PASS_CORE_INTEGRATION_PROVISIONAL",
        "atlas": n,
        "n_regions": n,
        "n_annotations": matrix.shape[1],
        "n_sources": len(sources),
        "all_missing_annotations": int(
            matrix.isna().all(axis=0).sum()
        ),
        "missing_values_preserved": True,
        "sources": inventory,
        "excluded_pending_qc": [
            "surface_neuromaps",
            "volumetric_neuromaps",
            "brainspan",
            "allen_cell_types",
            "autoradiography",
            "extended_histology",
            "direct_epigenomics"
        ]
    }

    (out / "integration_qc.json").write_text(
        json.dumps(report, indent=2)
    )

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    import sys as _integration_sys
    if "--assemble-core" in _integration_sys.argv:
        assemble_core_atlas()
        raise SystemExit(0)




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
