import os
import json
import pandas as pd
from pathlib import Path

root = Path(os.environ["ROOT"])
base = root / "cellular_molecular/allen_hierarchy"

out = root / "cellular_molecular/allen_named"
out.mkdir(parents=True, exist_ok=True)

records = []

for level, expected in [
    ("supercluster", 31),
    ("cluster", 461),
    ("subcluster", 3313)
]:
    folder = base / level

    tax = pd.read_csv(
        folder / "taxonomy_membership.tsv",
        sep="\t"
    )

    id_col = "cluster_annotation_term_label"
    name_col = "cluster_annotation_term_name"

    tax = tax[[id_col, name_col]].drop_duplicates()

    assert not tax[id_col].duplicated().any()
    assert len(tax) == expected, (level, len(tax))

    mapping = dict(zip(tax[id_col], tax[name_col]))

    tax["feature_id"] = (
        "Allen__" + level + "__" +
        tax[name_col].astype(str) + "__" +
        tax[id_col].astype(str)
    )

    rename = dict(zip(tax[id_col], tax["feature_id"]))

    dest = out / level
    dest.mkdir(exist_ok=True)

    tax.to_csv(
        dest / "biological_dictionary.tsv",
        sep="\t", index=False
    )

    for p in sorted(folder.glob("*.tsv*")):

        if p.name == "taxonomy_membership.tsv":
            continue

        x = pd.read_csv(p, sep="\t")

        matches = set(x.columns) & set(mapping)

        if not matches:
            continue

        x = x.rename(columns=rename)

        x.to_csv(
            dest / p.name,
            sep="\t", index=False
        )

        records.append({
            "level": level,
            "source": str(p.relative_to(root)),
            "output": str((dest/p.name).relative_to(root)),
            "n_rows": len(x),
            "n_cellular_features": len(matches)
        })

    print("PASS_TAXONOMY:", level, len(tax))

registry = pd.DataFrame(records)

assert not registry.empty, "No cellular matrices resolved"

registry.to_csv(
    out / "named_matrix_registry.tsv",
    sep="\t", index=False
)

print(registry.to_string(index=False))

qc = {
    "status": "PASS_CELLULAR_TAXONOMY_RESOLUTION",
    "n_taxonomy_entries": 3805,
    "n_named_matrices": len(registry),
    "spatial_resolution": "source_native",
    "approved_target_validation": "pending"
}

(out / "qc.json").write_text(json.dumps(qc, indent=2))

print(json.dumps(qc, indent=2))
