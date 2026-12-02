"""Copy the data pack's CSVs into data/ under the names the code expects.

    python scripts/import_pack.py /path/to/unzipped/pack
"""
import shutil
import sys
from pathlib import Path

NAMES = {"train.csv": "train.csv", "test_unlabelled.csv": "test.csv", "partners.csv": "partners.csv",
         "products.csv": "products.csv", "sample_submission.csv": "sample_submission.csv"}

src = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
dst = Path(__file__).resolve().parent.parent / "data"
dst.mkdir(exist_ok=True)
for suffix, target in NAMES.items():
    hits = [p for p in src.rglob(f"*{suffix}") if "__MACOSX" not in p.parts and not p.name.startswith("._")]
    if not hits:
        sys.exit(f"Could not find *{suffix} under {src}")
    shutil.copy(hits[0], dst / target)
    print(f"{hits[0].name} -> data/{target}")
