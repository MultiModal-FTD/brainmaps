import os
import pyBigWig
import pandas as pd
from pathlib import Path

root = Path(os.environ["ROOT"])
src = root/"sources/epigenomics"

dest = root/"qc/methylation_clock"
dest.mkdir(parents=True, exist_ok=True)

records = []

for f in sorted(src.rglob("*")):

    if f.suffix.lower() not in (".bw",".bigwig"):
        continue

    path = str(f).lower()

    if "hydroxymethylation" in path:
        continue

    if "methylation" not in path:
        continue

    with pyBigWig.open(str(f)) as bw:

        chroms = bw.chroms()
        h = bw.header()

        records.append({
            "file":str(f.relative_to(root)),
            "chr1_length":chroms.get("chr1"),
            "chr2_length":chroms.get("chr2"),
            "hg19_compatible_lengths":(
                chroms.get("chr1") == 249250621
                and chroms.get("chr2") == 243199373
            ),
            "covered_bases":h["nBasesCovered"],
            "minimum_header":h["minVal"],
            "maximum_header":h["maxVal"]
        })

df = pd.DataFrame(records)

df.to_csv(
    dest/"clock_input_inventory.tsv",
    sep="\t", index=False
)

print(df.to_string(index=False))
print("PASS_CLOCK_INPUT_INVENTORY")
