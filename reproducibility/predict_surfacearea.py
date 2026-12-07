import os
import pickle
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from pcntoolkit.normative import predict
from pcntoolkit.util.utils import create_design_matrix

root = Path(os.environ["ROOT"])

src = root/"sources/developmental_mri/pcn_braincharts"
out = root/"harmonization/surfacearea"
dest = out/"native_predictions"
dest.mkdir(parents=True, exist_ok=True)

inventory = pd.read_csv(
    out/"normative_model_inventory.tsv", sep="\t"
)

sites = next(src.rglob("site_ids_sa_66sites.txt"))
sites = sites.read_text().splitlines()

assert len(sites) == 66
assert len(inventory) == 150

ages = np.arange(5, 90.01, 0.5)

index = int(os.environ.get("SLURM_ARRAY_TASK_ID", "0"))
row = inventory.iloc[index]

phenotype = row.phenotype_directory
model = src/row.model

target = dest/f"{phenotype}.tsv"

if target.exists():
    old = pd.read_csv(target, sep="\t")
    if len(old) == 2*len(ages) and np.isfinite(old.median_area).all():
        print("SKIP_EXISTING", phenotype)
        raise SystemExit(0)

records = []

# Load only the trusted original published model archive.
with model.open("rb") as f:
    nm = pickle.load(f)

W = nm.blr.warp
params = nm.blr.hyp[1:W.get_n_params()+1]

with tempfile.TemporaryDirectory(
    dir=root/"tmp"
) as work:

    os.chdir(work)

    for sex in (0, 1):

        cov = np.column_stack([
            ages,
            np.full(len(ages), sex)
        ])

        X = create_design_matrix(
            cov,
            xmin=-5,
            xmax=110,
            site_ids=None,
            all_sites=sites
        )

        covfile = Path(work)/"covariates.txt"
        np.savetxt(covfile, X)

        yhat, s2 = predict(
            str(covfile),
            alg="blr",
            respfile=None,
            model_path=str(model.parent),
            inputsuffix="estimate",
            outputsuffix=f"_sex{sex}"
        )

        yhat = np.asarray(yhat).reshape(-1)
        s2 = np.asarray(s2).reshape(-1)

        assert len(yhat) == len(ages)
        assert len(s2) == len(ages)

        # Original published notebook: median prediction.
        median, _ = W.warp_predictions(
            np.squeeze(yhat), np.squeeze(s2), params
        )

        # Original published notebook: prediction intervals.
        _, intervals = W.warp_predictions(
            np.squeeze(yhat), np.squeeze(s2), params,
            percentiles=[0.05, 0.95]
        )

        intervals = np.asarray(intervals)

        assert intervals.shape == (len(ages), 2)
        assert np.isfinite(intervals).all()

        print(
            "PREDICTION_SHAPES",
            np.shape(yhat),
            np.shape(s2),
            np.shape(median),
            np.shape(intervals),
            flush=True
        )

        median = np.asarray(median).reshape(-1)

        assert len(median) == len(ages), f"median={median.shape}, ages={ages.shape}"
        assert np.isfinite(median).all()
        assert (median > 0).all()
        assert np.isfinite(s2).all()
        assert (s2 >= 0).all()

        rate = np.gradient(median, ages)

        records.append(pd.DataFrame({
            "phenotype": phenotype,
            "sex": sex,
            "age": ages,
            "median_area": median,
            "centile_05": intervals[:, 0],
            "centile_95": intervals[:, 1],
            "growth_rate": rate,
            "relative_growth_rate": 100*rate/median,
            "warped_prediction": yhat,
            "warped_variance": s2
        }))

df = pd.concat(records, ignore_index=True)

assert len(df) == 342

tmp = target.with_suffix(".tmp")
df.to_csv(tmp, sep="\t", index=False)
tmp.replace(target)

print("PASS_SURFACEAREA_PREDICTION", phenotype, len(df))
