import csv
import gzip
import re
from pathlib import Path

with open("cortical_clock_coefficients.tsv") as f:
    probes = {
        row["probe"]
        for row in csv.DictReader(f, delimiter="\t")
    }

assert len(probes) == 347

target = Path("GSE59685_clock_betas.tsv")
tmp = target.with_suffix(".tmp")

found = set()
header = None

with gzip.open("GSE59685_betas.csv.gz", "rt") as f, \
     tmp.open("w") as out:

    reader = csv.reader(f)
    writer = csv.writer(out, delimiter="\t")

    for row in reader:

        if not row:
            continue

        row = [x.strip() for x in row]

        if row[0].startswith("#"):
            continue

        if header is None:

            barcodes = [
                x for x in row
                if re.fullmatch(r"\d+_R\d+C\d+", x)
            ]

            if len(barcodes) < 10:
                print("Skipping:", row[:4])
                continue

            header = ["probe"] + barcodes
            writer.writerow(header)

            print("Samples:", len(barcodes))
            continue

        if row[0] not in probes:
            continue

        assert row[0] not in found
        assert len(row) == len(header), (
            row[0], len(row), len(header)
        )

        writer.writerow(row)
        found.add(row[0])

assert header is not None, "Barcode header not found"

print("Recovered:", len(found))
print("Missing:", sorted(probes-found))

assert found == probes, "Incomplete probe coverage"

tmp.replace(target)

print("PASS_CLOCK_BETA_EXTRACTION")
