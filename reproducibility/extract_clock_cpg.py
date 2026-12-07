import os
import gzip
import pandas as pd
from pathlib import Path

root = Path(os.environ["ROOT"])

out = root / "cellular_molecular/cortical_clock"

coef = pd.read_csv(
    out / "cortical_clock_coefficients.tsv",
    sep="\t"
)

probes = set(coef["probe"])

src = root / "sources/epigenomics/GSE59685/GSE59685_series_matrix.txt.gz"

rows = []
header = None
inside = False

with gzip.open(src, "rt") as f:

    for line in f:

        if line.startswith("!series_matrix_table_begin"):
            inside = True
            continue

        if line.startswith("!series_matrix_table_end"):
            break

        if not inside:
            continue

        fields = line.rstrip("\n").replace('"', '').split("\t")

        if header is None:
            header = fields
            continue

        if fields[0] in probes:
            rows.append(fields)

assert header is not None, "No expression table"

df = pd.DataFrame(rows, columns=header)

df = df.rename(columns={header[0]: "probe"})

assert df.probe.is_unique

df.to_csv(
    out / "GSE59685_clock_CpG_measurements.tsv",
    sep="\t", index=False
)

print("Clock CpGs required:", len(probes))
print("Clock CpGs recovered:", len(df))
print("Samples:", len(header)-1)
print("Missing CpGs:", len(probes-set(df.probe)))

if len(df) == 347:
    print("PASS_COMPLETE_CLOCK_CPG_EXTRACTION")
else:
    print("INCOMPLETE: supplementary beta matrix may be required")
