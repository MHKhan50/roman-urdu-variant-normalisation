"""Load variant -> common-spelling pairs: a two-column CSV, or the RUWV-NSR word-variation sheet
(columns Var-1 ... Var-5 and "common"; Soomro et al., 2024, Data in Brief 57:111170, doi:10.17632/v5jfhsvtmd.5)."""
from __future__ import annotations

import csv
import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Set, Tuple


def clean(s) -> str:
    s = "" if s is None else str(s)
    if s.lower() == "nan":
        return ""
    return re.sub(r"\s+", " ", s.strip().lower())


def load_pairs_csv(path) -> List[Tuple[str, str]]:
    with open(path, encoding="utf-8", newline="") as f:
        rows = [(clean(r["variant"]), clean(r["canonical"])) for r in csv.DictReader(f)]
    rows = [r for r in rows if r[0] and r[1]]
    if not rows:
        raise ValueError("no variant/canonical pairs")
    return rows


def load_ruwv(path) -> List[Tuple[str, str]]:
    """Every (variant, common) pair from the sheet, including a variant equal to the common form."""
    import pandas as pd
    p = Path(path)
    df = pd.read_excel(p) if p.suffix.lower() in (".xlsx", ".xls") else pd.read_csv(p)
    cols = {c.lower().replace(" ", "").replace("_", "-"): c for c in df.columns}
    common = next((cols[c] for c in cols if c.startswith("common")), None)
    var_cols = [cols[c] for c in sorted(cols) if c.startswith("var")]
    if common is None or not var_cols:
        raise ValueError(f"expected columns Var-1..Var-5 and common, found {list(df.columns)}")
    pairs = []
    for _, r in df.iterrows():
        c = clean(r[common])
        if not c:
            continue
        for v in var_cols:
            x = clean(r[v])
            if x:
                pairs.append((x, c))
        pairs.append((c, c))
    return sorted(set(pairs))


def gold(pairs) -> Tuple[Dict[str, Set[str]], List[str]]:
    """Variant -> set of acceptable common forms (a variant listed under two words accepts either); the lexicon."""
    g: Dict[str, Set[str]] = defaultdict(set)
    for v, c in pairs:
        g[v].add(c)
    return dict(g), sorted({c for _, c in pairs})
