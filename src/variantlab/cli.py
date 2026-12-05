"""python3 -m variantlab.cli --data RUWV.xlsx|pairs.csv --out results"""
import argparse

from .data import load_pairs_csv, load_ruwv
from .evaluate import evaluate, markdown, write


def main(argv=None):
    p = argparse.ArgumentParser(description="Evaluate Roman Urdu spelling normalisers")
    p.add_argument("--data", default="data/variant_pairs.csv", help="RUWV-NSR word sheet (.xlsx/.csv) or a variant,canonical CSV")
    p.add_argument("--out", default="results")
    p.add_argument("--boot", type=int, default=1000)
    a = p.parse_args(argv)
    with open(a.data, "rb") as f:
        head = f.read(200)
    pairs = load_pairs_csv(a.data) if b"variant" in head.lower() and b"canonical" in head.lower() else load_ruwv(a.data)
    s = evaluate(pairs, n_boot=a.boot)
    write(s, a.out)
    print(markdown(s))


if __name__ == "__main__":
    main()
