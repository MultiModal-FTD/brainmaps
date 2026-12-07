import os
import json
import numpy as np
import pandas as pd
from pathlib import Path

root = Path(os.environ["ROOT"])

src = root / "sources/epigenomics/GSE59685"
out = root / "cellular_molecular/cortical_clock"

coef = pd.read_csv(
    out / "cortical_clock_coefficients.tsv",
    sep="\t"
).set_index("probe")["coef"]

beta = pd.read_csv(
    src / "GSE59685_clock_betas.tsv",
    sep="\t",
    index_col=0
)

assert len(coef) == 347
assert beta.index.is_unique
assert beta.columns.is_unique
assert set(coef.index) == set(beta.index)

beta = beta.loc[coef.index]
beta = beta.apply(pd.to_numeric, errors="raise")

values = beta.to_numpy(dtype=float)
finite = np.isfinite(values)

assert not np.isinf(values).any()
assert ((values[finite] >= 0) &
        (values[finite] <= 1)).all()

complete = beta.notna().all(axis=0)

# Published cortical clock linear predictor.
intercept = 0.577682570446177

score = beta.T.dot(coef) + intercept

# Published inverse age transformation.
age = np.full(len(score), np.nan)

negative = complete.to_numpy() & (score.to_numpy() < 0)
positive = complete.to_numpy() & (score.to_numpy() >= 0)

age[negative] = 21 * np.exp(score.to_numpy()[negative]) - 1
age[positive] = 21 * score.to_numpy()[positive] + 20

result = pd.DataFrame({
    "sample_barcode": beta.columns,
    "n_observed_CpGs": beta.notna().sum(axis=0).values,
    "n_missing_CpGs": beta.isna().sum(axis=0).values,
    "clock_linear_predictor": score.values,
    "predicted_methylation_age": age
})

result.to_csv(
    out / "cortical_clock_sample_predictions.tsv",
    sep="\t", index=False
)

qc = {
    "status": "PASS_CLOCK_PREDICTION" if complete.all()
              else "PARTIAL_CLOCK_PREDICTION",
    "n_probes": len(coef),
    "n_samples": len(result),
    "n_complete_samples": int(complete.sum()),
    "n_predicted_samples": int(np.isfinite(age).sum()),
    "n_missing_beta_values": int(beta.isna().sum().sum()),
    "intercept": intercept,
    "missing_value_imputation": False
}

(out / "prediction_qc.json").write_text(
    json.dumps(qc, indent=2)
)

print(json.dumps(qc, indent=2))

print(result["predicted_methylation_age"].describe())
