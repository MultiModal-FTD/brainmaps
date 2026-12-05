from pathlib import Path
import argparse
import abagen
import json

parser = argparse.ArgumentParser()
parser.add_argument("--data-dir", required=True)
args = parser.parse_args()

root = Path(args.data_dir)
root.mkdir(parents=True, exist_ok=True)

print("Abagen version:", abagen.__version__)
print("Data directory:", root)

files = abagen.fetch_microarray(
    data_dir=str(root),
    donors="all",
    resume=True,
    convert=False,
    verbose=2,
    n_proc=1,
)

manifest = {
    str(donor): {
        key: str(value)
        for key, value in paths.items()
    }
    for donor, paths in files.items()
}

with (root / "download_manifest.json").open("w") as f:
    json.dump(manifest, f, indent=2)

if len(files) != 6:
    raise RuntimeError("Expected six AHBA donors")

print("PASS: Six AHBA donor datasets retrieved")
