import os
import json
import numpy as np
import pandas as pd
from pathlib import Path

root = Path(os.environ["ROOT"])

for n in (116,416):

    p = root/f"integration/atlas{n}_freeze_v2_candidate"

    x = pd.read_csv(
        p/"biological_annotations.tsv.gz",
        sep="\t", index_col=0
    )

    assert len(x) == n
    assert x.index.is_unique
    assert x.columns.is_unique

    x = x.apply(pd.to_numeric, errors="raise")

    q = pd.DataFrame({
        "feature": x.columns,
        "finite": np.isfinite(x).sum().values,
        "missing": x.isna().sum().values,
        "infinite": np.isinf(x).sum().values,
        "unique": x.nunique().values
    })

    q["coverage"] = q.finite / n

    q["eligible"] = (
        q.infinite.eq(0)
        & q.finite.ge(3)
        & q.unique.gt(1)
    )

    q.to_csv(
        root/f"final_release/atlas{n}_feature_qc.tsv",
        sep="\t", index=False
    )

    eligible = q.loc[q.eligible, "feature"].tolist()

    x[eligible].to_csv(
        p/"biological_annotations_qc_filtered.tsv.gz",
        sep="\t"
    )

    q[~q.eligible].to_csv(
        p/"excluded_features.tsv",
        sep="\t", index=False
    )

    report = {
        "atlas": n,
        "n_parcels": len(x),
        "n_original_features": x.shape[1],
        "n_numerically_eligible": len(eligible),
        "n_excluded": int((~q.eligible).sum()),
        "n_complete": int(q.coverage.eq(1).sum()),
        "scientific_validation_complete": False
    }

    (p/"numerical_qc.json").write_text(
        json.dumps(report, indent=2)
    )

    print(json.dumps(report, indent=2))
