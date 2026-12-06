#!/usr/bin/env bash
set -eo pipefail

source ~/brainmaps_env.sh

"$PY" - <<'PY'
import os
import json
import numpy as np
import pandas as pd
import nibabel as nib
from pathlib import Path

root = Path(os.environ["ROOT"])

out = root/"harmonization/surfacearea"
out.mkdir(parents=True, exist_ok=True)

for n in (100, 400):

    rows = []
    qc = []

    for h in ("L", "R"):

        dp = (
            root/"sources/developmental_mri/CTdev/templates"
            /f"destrieux.fsa.10k.{h}.label.gii"
        )

        ap = (
            root/"sources/neuromaps/atlases/fsaverage"
            /f"tpl-fsaverage_den-10k_hemi-{h}_desc-vaavg_midthickness.shape.gii"
        )

        sp = (
            Path.home()/"nnt-data/atl-schaefer2018/fsaverage5"
            /f"atl-Schaefer2018_space-fsaverage5_hemi-{h}_desc-{n}Parcels17Networks_deterministic.annot"
        )

        img = nib.load(dp)

        d = np.asarray(img.agg_data())
        a = np.asarray(nib.load(ap).agg_data())

        s, _, names = nib.freesurfer.read_annot(sp)

        labels = {
            x.key:x.label
            for x in img.labeltable.labels
        }

        assert len(d) == len(a) == len(s) == 10242
        assert np.isfinite(a).all()
        assert (a > 0).all()

        valid_s = {
            i for i,name in enumerate(names)
            if name.decode().startswith("17Networks_")
        }

        assert len(valid_s) == n//2

        for i in np.unique(d):

            label = labels.get(int(i), str(i))

            if i <= 0 or any(
                k in label.lower()
                for k in [
                    "unknown", "medial",
                    "wall", "background"
                ]
            ):
                continue

            mask = d == i
            total = float(a[mask].sum())

            assigned = 0.0

            for j in np.unique(s[mask]):

                if int(j) not in valid_s:
                    continue

                overlap = mask & (s == j)
                area = float(a[overlap].sum())

                assigned += area

                rows.append({
                    "hemisphere":h,
                    "source_id":int(i),
                    "source_label":label,
                    "target_id":int(j),
                    "target_label":names[j].decode(),
                    "overlap_vertices":int(overlap.sum()),
                    "overlap_area":area,
                    "source_area":total,
                    "weight":area/total
                })

            qc.append({
                "hemisphere":h,
                "source_id":int(i),
                "source_label":label,
                "source_area":total,
                "assigned_area":assigned,
                "unmapped_area":total-assigned,
                "assigned_fraction":assigned/total
            })

    w = pd.DataFrame(rows)
    q = pd.DataFrame(qc)

    sums = w.groupby(
        ["hemisphere","source_id"]
    ).weight.sum()

    assert (sums <= 1.000001).all()
    assert (w.weight > 0).all()

    assert np.allclose(
        q.source_area,
        q.assigned_area + q.unmapped_area
    )

    assert w.target_label.nunique() == n

    w.to_csv(
        out/f"atlas{n+16}_area_crosswalk.tsv",
        sep="\t",index=False
    )

    q.to_csv(
        out/f"atlas{n+16}_area_coverage.tsv",
        sep="\t",index=False
    )

    report = {
        "atlas":n+16,
        "cortical_targets":n,
        "source_regions":len(q),
        "overlap_pairs":len(w),
        "mapped_area_fraction":float(
            q.assigned_area.sum()/q.source_area.sum()
        ),
        "operator":"source-area fractional redistribution",
        "renormalized":False,
        "subcortical_imputation":False,
        "status":"PASS_CROSSWALK_NUMERICAL_QC"
    }

    (out/f"atlas{n+16}_area_qc.json").write_text(
        json.dumps(report,indent=2)
    )

    print(json.dumps(report,indent=2))
PY
