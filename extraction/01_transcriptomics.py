

# BRAINSPAN_CATEGORY_SIGNATURES
def extract_developmental_signatures():
    import argparse
    import json
    from pathlib import Path
    import numpy as np
    import pandas as pd

    parser = argparse.ArgumentParser()
    parser.add_argument("--developmental-signatures", action="store_true")
    parser.add_argument("--root", required=True)
    parser.add_argument("--catalogue", required=True)
    args = parser.parse_args()

    root = Path(args.root)
    source = root / "transcriptomics/brainspan_native"
    out = source / "category_signatures"
    out.mkdir(parents=True, exist_ok=True)

    x = pd.read_csv(
        source / "approved_gene_features.tsv.gz",
        sep="\t"
    )

    catalogue = pd.read_csv(
        Path(args.catalogue) / "approved_annotations.tsv",
        sep="\t"
    )

    gene_col = next(
        (c for c in ["gene_symbol", "gene", "symbol"]
         if c in x.columns),
        None
    )

    region_col = next(
        (c for c in ["structure_acronym", "structure", "region"]
         if c in x.columns),
        None
    )

    if gene_col is None or region_col is None:
        raise RuntimeError(
            f"Unrecognized BrainSpan schema: {x.columns.tolist()}"
        )

    catalogue = catalogue[
        catalogue.worksheet.str.startswith("gene_")
    ].copy()

    excluded = (
        "count", "donor", "sample", "row_num",
        "gene_id", "structure_id", "entrez",
        "n_age", "coverage", "n_valid"
    )

    features = [
        c for c in x.select_dtypes(include="number").columns
        if not any(k in c.lower() for k in excluded)
    ]

    if not features:
        raise RuntimeError("No numeric developmental features")

    records = []
    registry = []

    for category, group in catalogue.groupby("worksheet"):

        genes = set(
            group["Annotation label"].dropna().astype(str)
        )

        for feature in features:

            m = x.pivot_table(
                index=region_col,
                columns=gene_col,
                values=feature,
                aggfunc="median"
            )

            matched = sorted(genes.intersection(m.columns))

            if len(matched) < 3:
                continue

            m = m[matched]
            sd = m.std(axis=0, ddof=0)
            m = m.loc[:, sd.gt(0)]

            if m.shape[1] < 3:
                continue

            z = (m - m.mean()) / m.std(ddof=0)

            coverage = z.notna().sum(axis=1)
            minimum = max(3, int(np.ceil(0.8 * z.shape[1])))

            score = z.mean(axis=1).where(
                coverage >= minimum
            )

            label = f"{category}::{feature}"

            for region, value in score.items():
                records.append({
                    "region": region,
                    "annotation": label,
                    "value": value,
                    "n_genes": int(coverage.loc[region])
                })

            registry.append({
                "annotation": label,
                "category": category,
                "feature": feature,
                "requested_genes": len(genes),
                "usable_genes": z.shape[1],
                "finite_regions": int(score.notna().sum()),
                "genes": ";".join(z.columns)
            })

    if not records:
        raise RuntimeError("No developmental signatures generated")

    result = pd.DataFrame(records)

    result.to_csv(
        out / "developmental_signatures_long.tsv.gz",
        sep="\t", index=False
    )

    result.pivot(
        index="region",
        columns="annotation",
        values="value"
    ).to_csv(
        out / "developmental_signatures.tsv",
        sep="\t"
    )

    pd.DataFrame(registry).to_csv(
        out / "signature_registry.tsv",
        sep="\t", index=False
    )

    report = {
        "status": "PASS_DEVELOPMENTAL_SIGNATURES",
        "annotations": len(registry),
        "regions": int(result.region.nunique()),
        "features": features,
        "spatial_status": "NATIVE_BRAINSPAN_ANATOMY",
        "interpretation": "unsigned standardized feature composites",
        "minimum_genes": 3,
        "regional_gene_coverage_threshold": 0.8
    }

    (out / "extraction_qc.json").write_text(
        json.dumps(report, indent=2)
    )

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    import sys as _dev_sys
    if "--developmental-signatures" in _dev_sys.argv:
        extract_developmental_signatures()
        raise SystemExit(0)




# APPROVED_GENE_CATEGORY_SIGNATURES
def extract_gene_category_signatures():
    import argparse
    import json
    from pathlib import Path
    import numpy as np
    import pandas as pd

    parser = argparse.ArgumentParser()
    parser.add_argument("--gene-signatures", action="store_true")
    parser.add_argument("--root", required=True)
    parser.add_argument("--catalogue", required=True)
    parser.add_argument("--atlas", type=int, required=True)
    args = parser.parse_args()

    root = Path(args.root)
    n = args.atlas

    source = root / "transcriptomics" / f"atlas{n}"
    out = source / "gene_category_signatures"
    out.mkdir(parents=True, exist_ok=True)

    expr = pd.read_csv(
        source / "all_genes.tsv.gz",
        sep="\t", index_col="region_id"
    )

    catalogue = pd.read_csv(
        Path(args.catalogue) / "approved_annotations.tsv",
        sep="\t"
    )

    genes = catalogue[
        catalogue["worksheet"].str.startswith("gene_")
    ].copy()

    assert genes.worksheet.nunique() == 11
    assert len(expr) == n
    assert expr.columns.is_unique

    # Standardize within anatomical compartments.
    # Avoid mixing cortical and subcortical expression scales.
    c = n - 16
    z = expr.copy().astype(float)

    for ids in [list(range(1, c+1)),
                list(range(c+1, n+1))]:

        block = expr.loc[ids]
        sd = block.std(axis=0, ddof=0).replace(0, np.nan)

        z.loc[ids] = (
            block - block.mean(axis=0)
        ).div(sd)

    maps = {}
    coverage = {}
    registry = []
    memberships = []

    for category, group in genes.groupby("worksheet"):

        requested = sorted(set(
            group["Annotation label"].dropna().astype(str)
        ))

        matched = [g for g in requested if g in z.columns]
        missing = sorted(set(requested) - set(matched))

        for g in requested:
            memberships.append({
                "category": category,
                "gene_symbol": g,
                "matched": g in matched
            })

        if not matched:
            continue

        block = z[matched]
        count = block.notna().sum(axis=1)
        minimum = int(np.ceil(0.8 * len(matched)))

        signature = block.mean(axis=1).where(
            count >= minimum
        )

        maps[category] = signature
        coverage[category] = count / len(matched)

        registry.append({
            "category": category,
            "requested_genes": len(requested),
            "matched_genes": len(matched),
            "gene_match_fraction": len(matched)/len(requested),
            "finite_regions": int(signature.notna().sum()),
            "missing_genes": ";".join(missing),
            "matched_gene_symbols": ";".join(matched)
        })

    result = pd.DataFrame(maps, index=expr.index)
    result.index.name = "region_id"

    result.to_csv(
        out / "category_signatures.tsv",
        sep="\t"
    )

    pd.DataFrame(coverage).to_csv(
        out / "regional_gene_coverage.tsv",
        sep="\t"
    )

    pd.DataFrame(registry).to_csv(
        out / "signature_registry.tsv",
        sep="\t", index=False
    )

    pd.DataFrame(memberships).to_csv(
        out / "gene_membership.tsv",
        sep="\t", index=False
    )

    report = {
        "status": "PASS_GENE_CATEGORY_SIGNATURES",
        "atlas": n,
        "n_signatures": len(maps),
        "n_requested_memberships": len(memberships),
        "standardization": "within anatomical compartment",
        "aggregation": "mean standardized expression",
        "minimum_regional_gene_coverage": 0.8,
        "interpretation": "unsigned expression signatures"
    }

    (out / "extraction_qc.json").write_text(
        json.dumps(report, indent=2)
    )

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    import sys as _signature_sys
    if "--gene-signatures" in _signature_sys.argv:
        extract_gene_category_signatures()
        raise SystemExit(0)




# PATHWAY_SPATIAL_SIGNATURES
def extract_pathway_signatures():
    import argparse
    import json
    from pathlib import Path
    import numpy as np
    import pandas as pd

    parser = argparse.ArgumentParser()
    parser.add_argument("--pathway-maps", action="store_true")
    parser.add_argument("--root", required=True)
    parser.add_argument("--atlas", type=int, required=True)
    args = parser.parse_args()

    root = Path(args.root)
    atlas = args.atlas
    base = root / "transcriptomics"
    out = base / f"atlas{atlas}" / "pathway_maps"
    out.mkdir(parents=True, exist_ok=True)

    x = pd.read_csv(
        base / f"atlas{atlas}" / "all_genes.tsv.gz",
        sep="\t"
    ).set_index("region_id")

    assert x.shape[0] == atlas
    assert x.index.is_unique
    assert x.columns.is_unique

    sd = x.std(axis=0, ddof=0).replace(0, np.nan)
    z = ((x - x.mean(axis=0)) / sd).dropna(
        axis=1, how="all"
    )

    registry = []
    maps = {}

    sources = [
        ("Reactome", "reactome_memberships.tsv.gz", "pathway_id"),
        ("GO", "go_memberships.tsv.gz", "go_id")
    ]

    for source, filename, identifier in sources:
        membership = pd.read_csv(
            base / "pathways" / filename, sep="\t"
        )

        for term, group in membership.groupby(identifier):
            genes = set(group.gene_symbol.dropna())
            matched = sorted(genes.intersection(z.columns))
            coverage = len(matched) / len(genes) if genes else 0
            key = f"{source}:{term}"

            accepted = len(matched) >= 10 and coverage >= 0.5
            finite_regions = 0

            if accepted:
                subset = z[matched]
                score = subset.mean(axis=1)
                required = max(10, int(np.ceil(len(matched) * 0.8)))
                score = score.where(
                    subset.notna().sum(axis=1) >= required
                )
                finite_regions = int(score.notna().sum())
                if finite_regions:
                    maps[key] = score
                else:
                    accepted = False

            registry.append({
                "annotation": key,
                "source": source,
                "term_id": term,
                "n_source_genes": len(genes),
                "n_matched_genes": len(matched),
                "gene_coverage": coverage,
                "finite_regions": finite_regions,
                "accepted": accepted,
                "matched_genes": ";".join(matched)
            })

    result = pd.DataFrame(maps, index=x.index)
    audit = pd.DataFrame(registry)

    result.to_csv(
        out / "pathway_expression_maps.tsv.gz", sep="\t"
    )
    audit.to_csv(
        out / "pathway_registry.tsv.gz", sep="\t", index=False
    )

    report = {
        "status": "PASS_PATHWAY_EXPRESSION_EXTRACTION",
        "atlas": atlas,
        "input_genes": x.shape[1],
        "usable_genes": z.shape[1],
        "candidate_pathways": len(audit),
        "retained_pathways": result.shape[1],
        "minimum_genes": 10,
        "minimum_gene_set_coverage": 0.5,
        "minimum_regional_gene_coverage": 0.8,
        "method": "Mean spatially standardized gene expression",
        "retained_by_source": audit.loc[
            audit.accepted
        ].groupby("source").size().to_dict()
    }

    (out / "extraction_qc.json").write_text(
        json.dumps(report, indent=2)
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    import sys as _pathway_sys
    if "--pathway-maps" in _pathway_sys.argv:
        extract_pathway_signatures()
        raise SystemExit(0)




def extract_pathway_definitions(root):
    from pathlib import Path
    import pandas as pd
    import gzip
    import zipfile
    import json

    root = Path(root)
    src = root / "sources/pathways"
    out = root / "transcriptomics/pathways"
    out.mkdir(parents=True, exist_ok=True)

    reactome = []

    with zipfile.ZipFile(
        src / "ReactomePathways.gmt.zip"
    ) as z:
        names = [
            n for n in z.namelist()
            if n.endswith(".gmt")
        ]
        assert names

        for name in names:
            with z.open(name) as f:
                for line in f:
                    fields = line.decode().strip().split("\t")
                    if len(fields) < 3:
                        continue

                    pathway, identifier, *genes = fields

                    for gene in set(genes):
                        reactome.append((
                            identifier, pathway, gene
                        ))

    reactome = pd.DataFrame(
        reactome,
        columns=["pathway_id", "pathway_name", "gene_symbol"]
    ).drop_duplicates()

    reactome.to_csv(
        out / "reactome_memberships.tsv.gz",
        sep="\t", index=False
    )

    go = set()

    with gzip.open(
        src / "goa_human.gaf.gz", "rt"
    ) as f:
        for line in f:
            if line.startswith("!"):
                continue

            fields = line.rstrip("\n").split("\t")

            if len(fields) < 15:
                continue
            if "NOT" in fields[3].split("|"):
                continue
            if fields[12].split("|")[0] != "taxon:9606":
                continue

            go.add((
                fields[4], fields[2],
                fields[6], fields[8]
            ))

    go = pd.DataFrame(
        sorted(go),
        columns=[
            "go_id", "gene_symbol",
            "evidence_code", "aspect"
        ]
    )

    go.to_csv(
        out / "go_memberships.tsv.gz",
        sep="\t", index=False
    )

    terms = []

    for block in (
        src / "go-basic.obo"
    ).read_text().split("[Term]")[1:]:

        term = {}

        for line in block.splitlines():
            if line.startswith("["):
                break

            for key in [
                "id", "name", "namespace", "is_obsolete"
            ]:
                if line.startswith(key + ": "):
                    term[key] = line.split(": ", 1)[1]

        if (
            "id" in term
            and term.get("is_obsolete") != "true"
        ):
            terms.append(term)

    pd.DataFrame(terms).to_csv(
        out / "go_terms.tsv",
        sep="\t", index=False
    )

    assert len(reactome) > 0
    assert len(go) > 0

    qc = {
        "status": "PASS_PATHWAY_DEFINITION_EXTRACTION",
        "reactome_pathways": int(
            reactome.pathway_id.nunique()
        ),
        "reactome_genes": int(
            reactome.gene_symbol.nunique()
        ),
        "reactome_memberships": len(reactome),
        "go_terms": int(go.go_id.nunique()),
        "go_genes": int(go.gene_symbol.nunique()),
        "go_memberships": len(go),
        "spatial_scoring": "pending AHBA expression"
    }

    (out / "extraction_qc.json").write_text(
        json.dumps(qc, indent=2)
    )
    print(json.dumps(qc, indent=2))


if __name__ == "__main__":
    import sys

    if "--pathways" in sys.argv:
        import argparse

        ap = argparse.ArgumentParser()
        ap.add_argument("--pathways", action="store_true")
        ap.add_argument("--root", required=True)
        args = ap.parse_args()

        extract_pathway_definitions(args.root)
        sys.exit(0)


# ABAGEN_APPEND_COMPAT
import pandas as _pd

if not hasattr(_pd.DataFrame, "append"):
    def _append_compat(self, other, ignore_index=False,
                       verify_integrity=False, sort=False):
        if isinstance(other, dict):
            other = _pd.DataFrame([other])
        elif isinstance(other, _pd.Series):
            other = other.to_frame().T
        objects = other if isinstance(other, list) else [other]
        return _pd.concat(
            [self] + objects,
            ignore_index=ignore_index,
            verify_integrity=verify_integrity,
            sort=sort
        )

    _pd.DataFrame.append = _append_compat


# ABAGEN_PANDAS_COMPAT
import pandas as _pd
import inspect as _inspect

if "inplace" not in _inspect.signature(
    _pd.DataFrame.set_axis
).parameters:
    _original_set_axis = _pd.DataFrame.set_axis

    def _compatible_set_axis(
        self, labels, axis=0, inplace=False, **kwargs
    ):
        if inplace:
            self.axes[axis]
            if axis in (0, "index"):
                self.index = labels
            elif axis in (1, "columns"):
                self.columns = labels
            else:
                raise ValueError(f"Invalid axis: {axis}")
            return None

        return _original_set_axis(
            self, labels, axis=axis, **kwargs
        )

    _pd.DataFrame.set_axis = _compatible_set_axis

#!/usr/bin/env python3


# ============================================================
# BrainSpan developmental transcriptomics
# ============================================================

def extract_brainspan(root, catalogue):
    import json
    import re
    from pathlib import Path

    import numpy as np
    import pandas as pd

    root = Path(root)
    catalogue = Path(catalogue)

    source = root / "sources/brainspan"
    out = root / "transcriptomics/brainspan_native"
    out.mkdir(parents=True, exist_ok=True)

    rows = pd.read_csv(source / "rows_metadata.csv")
    cols = pd.read_csv(source / "columns_metadata.csv")

    raw = pd.read_csv(
        source / "expression_matrix.csv",
        header=None,
        index_col=0
    )

    assert rows.row_num.is_unique
    assert cols.column_num.is_unique
    assert raw.index.is_unique

    assert raw.shape == (len(rows), len(cols))
    assert raw.index.tolist() == rows.row_num.tolist()
    assert cols.column_num.tolist() == list(
        range(1, len(cols) + 1)
    )

    raw.columns = cols.column_num.tolist()

    assert not np.isinf(raw.to_numpy()).any()
    assert not (raw < 0).any().any()

    def parse_age(value):
        m = re.fullmatch(
            r"(\d+(?:\.\d+)?)\s+(pcw|mos|yrs)",
            str(value).strip()
        )

        if m is None:
            raise ValueError(f"Unknown age: {value}")

        n = float(m.group(1))
        unit = m.group(2)

        if unit == "pcw":
            return (n - 38) / 52.1775
        if unit == "mos":
            return n / 12
        return n

    cols["age_years_from_birth"] = cols.age.map(parse_age)

    cols["period"] = np.where(
        cols.age.str.endswith("pcw"),
        "prenatal",
        "postnatal"
    )

    cols.to_csv(
        out / "sample_metadata.tsv",
        sep="\t", index=False
    )

    rows.to_csv(
        out / "gene_metadata.tsv",
        sep="\t", index=False
    )

    raw.index.name = "row_num"

    raw.to_csv(
        out / "all_expression.tsv.gz",
        sep="\t", compression="gzip"
    )

    (out / "source_readme.txt").write_text(
        (source / "readme.txt").read_text()
    )

    coverage = cols.groupby(
        ["structure_id", "structure_acronym",
         "structure_name"]
    ).agg(
        n_samples=("column_num", "size"),
        n_donors=("donor_id", "nunique"),
        n_ages=("age", "nunique"),
        minimum_age=("age_years_from_birth", "min"),
        maximum_age=("age_years_from_birth", "max")
    ).reset_index()

    coverage.to_csv(
        out / "regional_coverage.tsv",
        sep="\t", index=False
    )

    features = []
    trajectories = []

    for sid, meta in cols.groupby("structure_id"):

        name = meta.structure_acronym.iloc[0]

        print(
            "Processing:", name,
            "donors:", meta.donor_id.nunique(),
            flush=True
        )

        # Equal donor weighting within each structure.
        x = raw.loc[:, meta.column_num].T.copy()

        x.index = pd.MultiIndex.from_frame(
            meta[["donor_id", "age_years_from_birth"]]
        )

        donor = x.groupby(level=[0, 1]).mean()

        ages = donor.index.get_level_values(
            "age_years_from_birth"
        ).to_numpy()

        # Age-specific means; no interpolation.
        trajectory = donor.groupby(
            level="age_years_from_birth"
        ).mean().T

        trajectory.columns = [
            float(a) for a in trajectory.columns
        ]

        t = trajectory.stack().rename(
            "mean_expression"
        ).reset_index()

        t.columns = [
            "row_num",
            "age_years_from_birth",
            "mean_expression"
        ]

        t["structure_id"] = sid
        t["structure_acronym"] = name

        age_counts = donor.groupby(
            level="age_years_from_birth"
        ).count().T

        ac = age_counts.stack().rename(
            "n_donors"
        ).reset_index()

        ac.columns = [
            "row_num",
            "age_years_from_birth",
            "n_donors"
        ]

        t = t.merge(
            ac,
            on=["row_num", "age_years_from_birth"],
            validate="one_to_one"
        )

        trajectories.append(t)

        f = pd.DataFrame(index=raw.index)

        f["structure_id"] = sid
        f["structure_acronym"] = name

        f["n_donors"] = donor.notna().sum(axis=0)
        f["mean_expression"] = donor.mean(axis=0)
        f["expression_sd"] = donor.std(axis=0)

        for period, mask in {
            "prenatal": ages < 0,
            "postnatal": ages >= 0,
            "adult": ages >= 18
        }.items():

            sub = donor.iloc[np.flatnonzero(mask)]

            count = sub.notna().sum(axis=0)

            f[f"{period}_n_donors"] = count

            f[f"{period}_mean"] = (
                sub.mean(axis=0).where(count >= 3)
            )

            # Descriptive linear slope of log1p expression
            # per year, requiring at least 3 distinct ages.
            slope = np.full(len(raw), np.nan)

            if period != "adult" and len(sub) >= 3:

                a = ages[mask]
                y = np.log1p(sub.to_numpy())

                valid = np.isfinite(y).all(axis=0)

                if np.unique(a).size >= 3:
                    centered = a - a.mean()

                    slope[valid] = (
                        centered @ y[:, valid]
                    ) / np.sum(centered ** 2)

            f[f"{period}_slope"] = slope

        f["prenatal_postnatal_log_contrast"] = (
            np.log1p(f["prenatal_mean"])
            - np.log1p(f["postnatal_mean"])
        )

        f["n_sampled_ages"] = (
            trajectory.notna().sum(axis=1)
        )

        # Peak observed age, not an estimated maturation age.
        peak = pd.Series(np.nan, index=raw.index)

        eligible = f["n_sampled_ages"] >= 3

        peak.loc[eligible] = (
            trajectory.loc[eligible]
            .idxmax(axis=1)
            .astype(float)
        )

        f["peak_sampled_age_years"] = peak

        features.append(f.reset_index())

    features = pd.concat(features, ignore_index=True)

    features = features.merge(
        rows,
        on="row_num",
        validate="many_to_one"
    )

    features.to_csv(
        out / "developmental_features.tsv.gz",
        sep="\t", index=False, compression="gzip"
    )

    pd.concat(
        trajectories, ignore_index=True
    ).to_csv(
        out / "developmental_trajectories.tsv.gz",
        sep="\t", index=False, compression="gzip"
    )

    approved = pd.read_csv(
        catalogue / "approved_annotations.tsv",
        sep="\t"
    )

    selected = approved[
        approved.worksheet.str.startswith("gene_")
        | approved.worksheet.eq("developmental_expression")
    ].copy()

    labels = set(
        selected["Annotation label"].dropna().astype(str)
    )

    subset = features[
        features.gene_symbol.isin(labels)
    ]

    subset.to_csv(
        out / "approved_gene_features.tsv.gz",
        sep="\t", index=False, compression="gzip"
    )

    selected["exact_gene_symbol_match"] = (
        selected["Annotation label"].isin(rows.gene_symbol)
    )

    selected.to_csv(
        out / "catalogue_coverage.tsv",
        sep="\t", index=False
    )

    qc = {
        "status": "PASS_BRAINSPAN_NATIVE_EXTRACTION",
        "n_transcriptomic_entries": len(rows),
        "n_unique_gene_symbols": rows.gene_symbol.nunique(),
        "n_samples": len(cols),
        "n_donors": cols.donor_id.nunique(),
        "n_structures": cols.structure_id.nunique(),
        "n_feature_rows": len(features),
        "n_approved_feature_rows": len(subset),
        "n_exact_matched_approved_labels": int(
            subset.gene_symbol.nunique()
        ),
        "spatial_resolution": "native anatomical structures",
        "harmonization": "pending",
        "minimum_donors_period_mean": 3,
        "minimum_distinct_ages_slope": 3,
        "minimum_sampled_ages_peak": 3,
        "age_conversion": "38 pcw assumed at birth",
        "duplicate_gene_symbols": "preserved by row_num"
    }

    (out / "extraction_qc.json").write_text(
        json.dumps(qc, indent=2)
    )

    print(json.dumps(qc, indent=2), flush=True)


if __name__ == "__main__":
    import sys

    if "--brainspan" in sys.argv:
        import argparse

        bp = argparse.ArgumentParser()
        bp.add_argument("--brainspan", action="store_true")
        bp.add_argument("--root", required=True)
        bp.add_argument("--catalogue", required=True)

        ba = bp.parse_args()

        extract_brainspan(ba.root, ba.catalogue)

        sys.exit(0)



import argparse
import json
from pathlib import Path

import abagen
import numpy as np
import pandas as pd

parser = argparse.ArgumentParser()
parser.add_argument("--root", required=True)
parser.add_argument("--atlas", type=int, choices=[116, 416],
                    required=True)
parser.add_argument("--catalogue", required=True)
args = parser.parse_args()

root = Path(args.root)
catalogue = Path(args.catalogue)
name = f"atlas{args.atlas}"

out = root / "transcriptomics" / name
out.mkdir(parents=True, exist_ok=True)

atlas = (
    root / "atlases" / f"{name}_image_path.txt"
).read_text().strip()

atlas_info = root / "atlases" / f"{name}_abagen_info.csv"
data_dir = root / "sources" / "ahba"

approved = [
    line.strip()
    for line in (
        catalogue / "approved_adult_genes.txt"
    ).read_text().splitlines()
    if line.strip()
]

assert len(set(approved)) == 303

labels = pd.Index(
    range(1, args.atlas + 1),
    name="region_id"
)

print(f"Processing {name}", flush=True)
print(f"Atlas: {atlas}", flush=True)
print(f"Abagen: {abagen.__version__}", flush=True)

donors, counts, report = abagen.get_expression_data(
    atlas,
    atlas_info=str(atlas_info),
    data_dir=str(data_dir),
    donors="all",
    ibf_threshold=0.5,
    probe_selection="diff_stability",
    donor_probes="aggregate",
    lr_mirror=None,
    missing=None,
    tolerance=2,
    sample_norm="srs",
    gene_norm="srs",
    norm_matched=True,
    norm_structures=False,
    region_agg="donors",
    agg_metric="mean",
    corrected_mni=True,
    reannotated=True,
    return_donors=True,
    return_counts=True,
    return_report=True,
    n_proc=1,
    verbose=2
)

assert len(donors) == 6

frames = []

for donor, expression in donors.items():

    expression = expression.reindex(labels)

    expression.to_csv(
        out / f"donor_{donor}_expression.tsv.gz",
        sep="\t",
        compression="gzip"
    )

    frames.append(expression)

combined = pd.concat(
    frames,
    keys=list(donors),
    names=["donor", "region_id"]
)

expression = combined.groupby(
    level="region_id"
).mean().reindex(labels)

coverage = combined.notna().groupby(
    level="region_id"
).sum().reindex(labels)

expression.to_csv(
    out / "all_genes.tsv.gz",
    sep="\t",
    compression="gzip"
)

coverage.to_csv(
    out / "gene_donor_coverage.tsv.gz",
    sep="\t",
    compression="gzip"
)

available = [
    gene for gene in approved
    if gene in expression.columns
]

missing = [
    gene for gene in approved
    if gene not in expression.columns
]

expression.reindex(columns=approved).to_csv(
    out / "approved_genes.tsv",
    sep="\t"
)

pd.DataFrame({
    "annotation_label": approved,
    "retained": [
        gene in expression.columns
        for gene in approved
    ],
    "regions_with_data": [
        int(expression[gene].notna().sum())
        if gene in expression.columns else 0
        for gene in approved
    ]
}).to_csv(
    out / "approved_gene_coverage.tsv",
    sep="\t",
    index=False
)

memberships = pd.read_csv(
    catalogue / "approved_annotations.tsv",
    sep="\t"
)

memberships = memberships[
    memberships["worksheet"].str.startswith("gene_")
].copy()

memberships["retained_in_AHBA"] = (
    memberships["Annotation label"].isin(expression.columns)
)

memberships.to_csv(
    out / "gene_memberships.tsv",
    sep="\t",
    index=False
)

counts.to_csv(
    out / "sample_counts.tsv",
    sep="\t"
)

(out / "abagen_methods.txt").write_text(str(report))

qc = {
    "atlas": name,
    "n_regions": len(expression),
    "n_donors": len(donors),
    "n_genes_retained": len(expression.columns),
    "n_approved_genes": len(approved),
    "n_approved_retained": len(available),
    "n_approved_missing": len(missing),
    "missing_approved_genes": missing,
    "regions_without_expression": [
        int(i) for i in expression.index[
            expression.isna().all(axis=1)
        ]
    ],
    "abagen_version": abagen.__version__,
    "status": "EXTRACTION_COMPLETE_QC_PENDING"
}

(out / "extraction_qc.json").write_text(
    json.dumps(qc, indent=2)
)

print(json.dumps(qc, indent=2))
print("PASS_TRANSCRIPTOME_EXTRACTION")

