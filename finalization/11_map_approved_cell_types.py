import os
import re
from pathlib import Path
import pandas as pd

root = Path(os.environ["ROOT"])
repo = Path(os.environ["REPO"])
base = root / "cellular_molecular/allen_named"

a = pd.read_csv(
    repo / "catalogue/approved_annotations.tsv", sep="\t"
)
a = a[a["worksheet"].eq("cell_types")].copy()
assert len(a) == 43

taxonomy = {}

for level in ["supercluster", "cluster", "subcluster"]:
    x = pd.read_csv(
        base / level / "biological_dictionary.tsv",
        sep="\t"
    )
    taxonomy[level] = x.iloc[:, :2].rename(
        columns={
            x.columns[0]: "taxonomy_id",
            x.columns[1]: "taxonomy_name"
        }
    )

# Explicit source-specific biological correspondences.
rules = {
    "IT": ("supercluster", r"intratelencephalic", "DIRECT_GROUP"),
    "CT": ("cluster", r"^(DLCT|L6CT)", "DIRECT_GROUP"),
    "NP": ("supercluster", r"near-projecting", "DIRECT_GROUP"),
    "L6b": ("cluster", r"6b", "CANDIDATE"),
    "MSN": ("supercluster", r"medium spiny neuron", "DIRECT_GROUP"),
    "Astrocytes": ("supercluster", r"^Astrocyte$", "DIRECT_GROUP"),
    "Oligodendrocytes": ("supercluster", r"^Oligodendrocyte$", "DIRECT_GROUP"),
    "OPCs": ("supercluster", r"^Oligodendrocyte precursor$", "DIRECT_GROUP"),
    "Microglia": ("supercluster", r"^Microglia$", "DIRECT_GROUP"),
    "Ependymal cells": ("supercluster", r"^Ependymal$", "DIRECT_GROUP"),
    "Bergmann glia": ("supercluster", r"^Bergmann glia$", "DIRECT_GROUP"),
    "Endothelial cells": ("cluster", r"^Vend", "DIRECT_GROUP"),
    "Pericytes": ("cluster", r"^Per_", "DIRECT_GROUP"),
    "Vascular smooth muscle": ("cluster", r"^Vsmc_", "DIRECT_GROUP"),
    "Fibroblasts": ("supercluster", r"^Fibroblast$", "DIRECT_GROUP"),
    "Other immune cells": ("cluster", r"^(Bcell|Tcell|Nkcell|Mono)_", "CANDIDATE"),
    "Choroid plexus cells": ("supercluster", r"^Choroid plexus$", "DIRECT_GROUP"),
    "PVALB": ("subcluster", r"PVALB", "MARKER_CANDIDATE"),
    "SST": ("subcluster", r"\bSST\b", "MARKER_CANDIDATE"),
    "VIP": ("subcluster", r"\bVIP\b", "MARKER_CANDIDATE"),
    "LAMP5": ("subcluster", r"LAMP5", "MARKER_CANDIDATE"),
    "SNCG": ("subcluster", r"SNCG", "MARKER_CANDIDATE"),
    "D1": ("subcluster", r"\bDRD1\b", "MARKER_CANDIDATE"),
    "D2": ("subcluster", r"\bDRD2\b", "MARKER_CANDIDATE"),
    "L5 ET": ("subcluster", r"L5.?ET", "CANDIDATE"),
    "L2/3 IT": ("subcluster", r"L2[/_-]?3.?IT", "CANDIDATE"),
    "ET": ("subcluster", r"\bET\b", "CANDIDATE"),
}

records = []
summary = []

for label in a["Annotation label"]:
    if label.startswith("All official"):
        groups = [
            (level, x, "FULL_TAXONOMY")
            for level, x in taxonomy.items()
        ]
    elif label in rules:
        level, pattern, status = rules[label]
        x = taxonomy[level]
        x = x[x.taxonomy_name.str.contains(
            pattern, case=False, regex=True, na=False
        )]
        groups = [(level, x, status)]
    else:
        groups = []

    count = 0

    for level, x, status in groups:
        for row in x.itertuples(index=False):
            records.append({
                "approved_target": label,
                "source": "Allen ABC",
                "taxonomy_level": level,
                "taxonomy_id": row.taxonomy_id,
                "taxonomy_name": row.taxonomy_name,
                "mapping_status": status
            })
            count += 1

    summary.append({
        "approved_target": label,
        "n_taxonomy_matches": count,
        "status": "MAPPED_FOR_REVIEW" if count else "UNRESOLVED"
    })

out = root / "final_release"
out.mkdir(exist_ok=True)

pd.DataFrame(records).to_csv(
    out / "approved_cellular_taxonomy_mapping.tsv",
    sep="\t", index=False
)

s = pd.DataFrame(summary)
s.to_csv(
    out / "approved_cellular_coverage.tsv",
    sep="\t", index=False
)

print(s.to_string(index=False))
print("\n", s.status.value_counts().to_string())
print("\nPASS_CELLULAR_MAPPING_GENERATION")
