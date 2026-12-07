import os
import numpy as np
import pandas as pd
from pathlib import Path

root = Path(os.environ["ROOT"])
out = root / "final_release"
base = root / "cellular_molecular/genome_wide_epigenomics"

records = []

expected = {
    "atac": 115,
    "methylation": 10,
    "histone": 21,
    "atac_regional": 28
}

for assay, n_expected in expected.items():
    files = sorted((base / assay).glob("*.tsv.gz"))
    assert len(files) == n_expected, (assay, len(files))

    for p in files:
        x = pd.read_csv(p, sep="\t", low_memory=False)

        assert len(x) == 57783, p
        assert x.gene_id.is_unique, p

        for c in x.select_dtypes(include="number").columns:
            v = x[c].dropna().to_numpy()
            valid = np.isfinite(v).all()

            if "count" in c.lower():
                valid &= bool(
                    (v >= 0).all() and
                    np.allclose(v, np.round(v))
                )

                if assay == "atac_regional":
                    valid &= bool((v <= 5).all())

            elif "coverage" in c.lower():
                valid &= bool(
                    (v >= 0).all() and (v <= 1).all()
                )

            elif "std" in c.lower():
                valid &= bool((v >= 0).all())

            records.append({
                "assay": assay,
                "file": str(p.relative_to(root)),
                "feature": c,
                "finite_values": len(v),
                "missing_values": int(x[c].isna().sum()),
                "status": "PASS" if valid else "REVIEW"
            })

r = pd.DataFrame(records)
r.to_csv(out/"epigenomic_qc.tsv", sep="\t", index=False)

flags = r[r.status != "PASS"]
flags.to_csv(
    out/"epigenomic_qc_flags.tsv",
    sep="\t", index=False
)

print("Epigenomic tables:", sum(expected.values()))
print("Checks:", len(r))
print("Remaining flags:", len(flags))
