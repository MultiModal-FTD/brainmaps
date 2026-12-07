import os
import re
import pandas as pd
from pathlib import Path

root = Path(os.environ["ROOT"])
repo = Path(os.environ["REPO"])

a = pd.read_csv(
    repo/"catalogue/approved_annotations.tsv", sep="\t"
)

a = a[a.worksheet.eq("molecular_extension")].copy()
assert len(a) == 7

out = root/"final_release/molecular_extensions"
out.mkdir(exist_ok=True, parents=True)

genes = {
    "MAPT", "GRN", "C9ORF72", "TARDBP",
    "FUS", "STMN2", "UNC13A", "TMEM106B", "BDNF"
}

records = []

for name in [
    "normal_ihc_data.tsv",
    "ms_tissue.tsv",
    "ms_tissue_sample_data.tsv"
]:

    p = root/"sources/protein"/name
    if not p.exists():
        print("MISSING_SOURCE:", p)
        continue

    x = pd.read_csv(p, sep="\t", low_memory=False)

    gene_col = next(
        (c for c in x.columns
         if c.lower() in {
             "gene name", "gene_name", "gene symbol",
             "gene_symbol", "symbol"
         }),
        None
    )

    if gene_col is None:
        print("UNRESOLVED_GENE_COLUMN:", name)
        print(x.columns.tolist())
        continue

    g = x.copy()

    tissue_col = next(
        (c for c in g.columns
         if c.lower() in {"tissue", "tissue name", "organ"}),
        None
    )

    if tissue_col:
        g = g[g[tissue_col].astype(str).str.contains(
            r"brain|cortex|cortical|cerebr|hippocamp|"
            r"caudate|putamen|thalam|amygdal|"
            r"basal ganglia|substantia nigra|"
            r"frontal|temporal|parietal|occipital",
            case=False, regex=True, na=False
        )]

    g["source_file"] = name

    g.to_csv(
        out/f"{p.stem}_all_brain_proteins.tsv.gz",
        sep="\t", index=False, compression="gzip"
    )

    print("ALL BRAIN PROTEINS:", name,
          len(g), "records",
          g[gene_col].nunique(), "unique genes")

    g = g[
        g[gene_col].astype(str).str.upper().isin(genes)
    ].copy()


    g.to_csv(
        out/f"{p.stem}_targeted_proteins.tsv",
        sep="\t", index=False
    )

    for gene, z in g.groupby(gene_col):
        records.append({
            "gene": gene,
            "source": name,
            "n_records": len(z),
            "measurement": "native HPA protein measurement",
            "spatial_resolution": "source_native"
        })

    print(name, len(g), "records")

pd.DataFrame(records).to_csv(
    out/"protein_extraction_coverage.tsv",
    sep="\t", index=False
)

a.to_csv(
    out/"approved_molecular_targets.tsv",
    sep="\t", index=False
)

print("\n===== APPROVED MOLECULAR TARGETS =====")
print(a[[
    "Annotation label",
    "Full target / feature",
    "Measurement / derivation"
]].to_string(index=False))

print("\n===== EXTRACTED PROTEINS =====")
print(pd.DataFrame(records).to_string(index=False))
