#!/bin/bash
# Find the RUWV-NSR word-variation sheet under a folder (default ~/Downloads) and run the evaluation.
set -e
ROOT="${1:-$HOME/Downloads}"
cd "$(dirname "$0")/.."
SHEET=$(PYTHONPATH=src python3 - "$ROOT" <<'P'
import sys, pathlib
from variantlab.data import load_ruwv
for p in sorted(pathlib.Path(sys.argv[1]).rglob("*")):
    if p.suffix.lower() in (".xlsx", ".xls", ".csv") and not p.name.startswith("~"):
        try:
            pairs = load_ruwv(p)
            if len(pairs) > 1000:
                print(p); break
        except Exception:
            pass
P
)
[ -n "$SHEET" ] || { echo "No RUWV-NSR word sheet found under $ROOT. Download and unzip the dataset first."; exit 1; }
echo "using $SHEET"
shasum -a 256 "$SHEET" | tee results/results_input_sha256.txt
PYTHONPATH=src python3 -m variantlab.cli --data "$SHEET" --out results
