import os
import json
import numpy as np
import pandas as pd
from pathlib import Path

root = Path(os.environ["ROOT"])

base = root/"cellular_molecular/genome_wide_epigenomics"

dest = root/"qc/epigenomics"
dest.mkdir(parents=True, exist_ok=True)

expected = {
    "atac":115,
    "methylation":10,
    "histone":21,
    "atac_regional":28
}

records = []

for family, n_expected in expected.items():

    files = sorted((base/family).glob("*.tsv.gz"))

    assert len(files) == n_expected, (
        family, len(files), n_expected
    )

    for f in files:

        df = pd.read_csv(f, sep="\t", low_memory=False)

        assert len(df) == 57783, f
        assert df.gene_id.is_unique, f
        assert df.gene_id.notna().all(), f

        for col in df.select_dtypes(include="number"):

            if not any(k in col.lower() for k in (
                "mean", "coverage", "signal",
                "count", "std", "donor"
            )):
                continue

            x = df[col].to_numpy(dtype=float)
            valid = x[np.isfinite(x)]

            issues = []

            if np.isinf(x).any():
                issues.append("INFINITE_VALUES")

            if "coverage" in col.lower() and len(valid):
                if valid.min() < -1e-8 or valid.max() > 1+1e-8:
                    issues.append("COVERAGE_OUT_OF_RANGE")

            records.append({
                "family":family,
                "file":f.name,
                "feature":col,
                "n_genes":len(df),
                "n_valid":len(valid),
                "missing_fraction":float(np.isnan(x).mean()),
                "zero_fraction":(
                    float((valid == 0).mean())
                    if len(valid) else np.nan
                ),
                "minimum":float(valid.min()) if len(valid) else np.nan,
                "maximum":float(valid.max()) if len(valid) else np.nan,
                "median":float(np.median(valid)) if len(valid) else np.nan,
                "sd":float(valid.std()) if len(valid) else np.nan,
                "status":";".join(issues) if issues else "PASS"
            })

        print("CHECKED", family, f.name, flush=True)

qc = pd.DataFrame(records)

qc.to_csv(
    dest/"feature_qc.tsv",
    sep="\t", index=False
)

failed = qc[qc.status != "PASS"]

failed.to_csv(
    dest/"flagged_features.tsv",
    sep="\t", index=False
)

report = {
    "status":(
        "PASS_EPIGENOMIC_NUMERICAL_QC"
        if failed.empty else "REVIEW_REQUIRED"
    ),
    "n_tables":sum(expected.values()),
    "n_feature_checks":len(qc),
    "n_flagged":len(failed),
    "genes_per_table":57783,
    "missing_values_preserved":True
}

(dest/"qc.json").write_text(json.dumps(report,indent=2))

print(json.dumps(report,indent=2))
