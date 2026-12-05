"""Evaluate the normalisers on every variant that differs from its common form."""
from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

from . import __version__
from .data import gold
from .normalise import METHODS, Normaliser, levenshtein, phonetic_key


def bucket(d: int) -> str:
    return str(d) if d < 3 else "3+"


def evaluate(pairs: List[Tuple[str, str]], n_boot: int = 1000, seed: int = 0, log=print) -> Dict:
    g, lexicon = gold(pairs)
    norm = Normaliser(lexicon)
    queries = sorted(v for v, cs in g.items() if v not in cs)          # variants that differ from their common form
    lex_set = set(lexicon)
    collisions = [v for v in queries if v in lex_set]                  # the variant is itself another word's common form
    per = []
    for i, q in enumerate(queries, 1):
        row = {"variant": q, "gold": sorted(g[q]), "distance": min(levenshtein(q, c) for c in g[q]),
               "same_key": any(phonetic_key(q) == phonetic_key(c) for c in g[q]), "collision": q in lex_set}
        for m in METHODS:
            top = norm.predict(m, q, 5)
            row[f"{m}_top1"] = bool(top) and top[0] in g[q]
            row[f"{m}_top5"] = any(t in g[q] for t in top)
        per.append(row)
        if i % 2000 == 0:
            log(f"{i}/{len(queries)}")
    rng = random.Random(seed)
    by_word = defaultdict(list)                                        # bootstrap over common words (variant groups)
    for r in per:
        by_word[r["gold"][0]].append(r)
    words = list(by_word)

    def ci(key):
        vals = []
        for _ in range(n_boot):
            sample = [r for w in (words[rng.randrange(len(words))] for _ in words) for r in by_word[w]]
            vals.append(sum(r[key] for r in sample) / len(sample))
        vals.sort()
        return [round(vals[int(0.025 * n_boot)], 4), round(vals[int(0.975 * n_boot) - 1], 4)]

    n = len(per)
    out = {"version": __version__, "pairs": len(pairs), "lexicon": len(lexicon), "queries": n,
           "words_with_variants": len(words), "collisions": len(collisions),
           "collision_share": round(len(collisions) / n, 4) if n else 0,
           "same_phonetic_key_share": round(sum(r["same_key"] for r in per) / n, 4) if n else 0,
           "methods": {}, "by_distance": {}}
    for m in METHODS:
        out["methods"][m] = {"top1": round(sum(r[f"{m}_top1"] for r in per) / n, 4),
                             "top1_ci95": ci(f"{m}_top1") if n_boot else None,
                             "top5": round(sum(r[f"{m}_top5"] for r in per) / n, 4)}
    for b in ("1", "2", "3+"):
        rows = [r for r in per if bucket(r["distance"]) == b]
        out["by_distance"][b] = {"queries": len(rows), **{m: round(sum(r[f"{m}_top1"] for r in rows) / len(rows), 4)
                                                          for m in METHODS}} if rows else {"queries": 0}
    sub = [r for r in per if not r["collision"]]
    out["without_collisions"] = {m: round(sum(r[f"{m}_top1"] for r in sub) / len(sub), 4) for m in METHODS} if sub else {}
    out["_rows"] = per
    return out


def markdown(s: Dict) -> str:
    names = {"identity": "Identity (no change)", "edit": "Edit distance", "ngram": "Character n-gram cosine",
             "phonetic": "Phonetic key + edit distance"}
    L = [f"{s['queries']:,} variants of {s['words_with_variants']:,} words, mapped to one of {s['lexicon']:,} common spellings.", "",
         "| Method | Top-1 [95% CI] | Top-5 | Top-1, distance 1 | 2 | 3+ |", "|---|---|---|---|---|---|"]
    for m, r in s["methods"].items():
        ci = f" [{r['top1_ci95'][0]:.3f}, {r['top1_ci95'][1]:.3f}]" if r.get("top1_ci95") else ""
        d = s["by_distance"]
        L.append(f"| {names[m]} | {r['top1']:.3f}{ci} | {r['top5']:.3f} | " +
                 " | ".join(f"{d[b].get(m, float('nan')):.3f}" for b in ("1", "2", "3+")) + " |")
    L += ["", f"Queries at edit distance 1 / 2 / 3+ from their common form: " +
          " / ".join(f"{s['by_distance'][b]['queries']:,}" for b in ("1", "2", "3+")) + ".",
          f"Variants that are themselves another word's common spelling: {s['collisions']:,} ({s['collision_share']:.1%}).",
          f"Variants sharing the phonetic key of their common form: {s['same_phonetic_key_share']:.1%}."]
    return "\n".join(L) + "\n"


def write(s: Dict, out_dir: str) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows = s.pop("_rows")
    (out / "summary.json").write_text(json.dumps(s, indent=2), encoding="utf-8")
    (out / "summary.md").write_text(markdown(s), encoding="utf-8")
    # per-variant results contain dataset words: kept locally, not committed (see .gitignore)
    with open(out / "per_variant.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
