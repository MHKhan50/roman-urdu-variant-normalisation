"""A learned Roman Urdu spelling normaliser (ByT5-small) against the phonetic-key baseline.

Words are split 80/10/10 by common spelling, so every test word, with all its variants, is unseen in
training. The task is the one in README: map a variant to one of the lexicon's common spellings.
  - phonetic: phonetic key + edit distance (best simple method, 71.0% top-1 on all words);
  - byt5: the first of 8 beam outputs that is a lexicon word, then phonetic for the rest of the list;
  - byt5 free: the raw top beam, lexicon or not (what a generator alone would output).
Top-1/top-5 with 95% bootstrap intervals over test words, split by edit distance to the common form.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from variantlab.data import gold, load_ruwv  # noqa: E402
from variantlab.normalise import Normaliser, levenshtein  # noqa: E402


def split_words(pairs, seed=0, frac=(0.8, 0.1, 0.1)):
    commons = sorted({c for _, c in pairs})
    rng = random.Random(seed)
    rng.shuffle(commons)
    n1, n2 = int(frac[0] * len(commons)), int((frac[0] + frac[1]) * len(commons))
    part = {c: "train" for c in commons[:n1]} | {c: "val" for c in commons[n1:n2]} | {c: "test" for c in commons[n2:]}
    out = defaultdict(list)
    for v, c in pairs:
        out[part[c]].append((v, c))
    return out


def queries(pairs):
    """Variants that differ from their common form, with every acceptable answer."""
    g, _ = gold(pairs)
    return sorted((v, frozenset(cs)) for v, cs in g.items() if v not in cs)


def combine(beams, lexicon_set, fallback, k=5):
    ranked = [b for b in dict.fromkeys(beams) if b in lexicon_set]
    ranked += [c for c in fallback if c not in ranked]
    return ranked[:k]


def evaluate(qs, preds: dict, n_boot=1000, seed=0):
    """preds[method] = list of ranked lists aligned with qs. Bootstrap over words (common forms)."""
    rng = np.random.default_rng(seed)
    words = sorted({min(cs) for _, cs in qs})
    idx = defaultdict(list)
    for i, (_, cs) in enumerate(qs):
        idx[min(cs)].append(i)
    dist = np.array([min(levenshtein(v, c) for c in cs) for v, cs in qs])
    out = {}
    for m, ranked in preds.items():
        top1 = np.array([r[0] in cs if r else False for r, (_, cs) in zip(ranked, qs)], float)
        top5 = np.array([bool(set(r[:5]) & cs) for r, (_, cs) in zip(ranked, qs)], float)
        boots = []
        for _ in range(n_boot):
            pick = rng.choice(len(words), len(words))
            ii = np.concatenate([idx[words[j]] for j in pick])
            boots.append(top1[ii].mean())
        out[m] = {"top1": float(top1.mean()), "lo": float(np.quantile(boots, .025)), "hi": float(np.quantile(boots, .975)),
                  "top5": float(top5.mean()),
                  "top1_by_distance": {b: float(top1[s].mean()) for b, s in
                                       (("1", dist == 1), ("2", dist == 2), ("3+", dist >= 3)) if s.any()}}
    out["n_queries"], out["n_words"] = len(qs), len(words)
    return out


def train_and_predict(train, val, test_variants, out_dir, epochs=8, lr=3e-4, bs=64, seed=0, beams=8, log=print,
                      model_name="google/byt5-small"):
    import torch
    from transformers import AutoTokenizer, T5ForConditionalGeneration
    torch.manual_seed(seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(model_name)
    model = T5ForConditionalGeneration.from_pretrained(model_name).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    data = list(train)
    steps = epochs * ((len(data) + bs - 1) // bs)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 100) * max(0.0, 1 - s / steps))

    def enc(batch):
        x = tok([v for v, _ in batch], padding=True, truncation=True, max_length=40, return_tensors="pt").to(dev)
        y = tok([c for _, c in batch], padding=True, truncation=True, max_length=40, return_tensors="pt").input_ids.to(dev)
        y[y == tok.pad_token_id] = -100
        return x, y

    def val_loss():
        model.eval(); tot = n = 0
        with torch.no_grad():
            for i in range(0, len(val), 256):
                x, y = enc(val[i:i + 256]); l = model(**x, labels=y).loss.item()
                tot += l * len(val[i:i + 256]); n += len(val[i:i + 256])
        model.train(); return tot / max(n, 1)

    rng = random.Random(seed); best = float("inf"); history = []
    t0 = time.time()
    for ep in range(epochs):
        rng.shuffle(data)
        for i in range(0, len(data), bs):
            x, y = enc(data[i:i + bs])
            loss = model(**x, labels=y).loss
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad()
        vl = val_loss(); history.append({"epoch": ep + 1, "val_loss": vl, "minutes": (time.time() - t0) / 60})
        log(f"epoch {ep + 1}: val loss {vl:.4f} ({(time.time() - t0) / 60:.1f} min)")
        if vl < best:
            best = vl; model.save_pretrained(out_dir / "model"); tok.save_pretrained(out_dir / "model")
    model = T5ForConditionalGeneration.from_pretrained(out_dir / "model").to(dev).eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(test_variants), 128):
            chunk = test_variants[i:i + 128]
            x = tok(chunk, padding=True, return_tensors="pt").to(dev)
            g = model.generate(**x, num_beams=beams, num_return_sequences=beams, max_new_tokens=40)
            txt = tok.batch_decode(g, skip_special_tokens=True)
            preds += [[t.strip() for t in txt[j * beams:(j + 1) * beams]] for j in range(len(chunk))]
    return preds, history


def find_sheet(root="/kaggle/input", work="ruwv_extracted"):
    """Find the RUWV-NSR word sheet under root: .xlsx/.xls/.csv, inside zip files too, any sheet name.
    Returns a CSV path with the word-variation columns."""
    import zipfile
    import pandas as pd
    files = [f for f in glob.glob(f"{root}/**/*", recursive=True) if os.path.isfile(f)]
    print("input files:", [os.path.relpath(f, root) for f in files][:30], flush=True)
    for f in files:
        if zipfile.is_zipfile(f) and not f.lower().endswith((".xlsx", ".xls")):
            with zipfile.ZipFile(f) as z:
                z.extractall(work)
    files += [f for f in glob.glob(f"{work}/**/*", recursive=True) if os.path.isfile(f)]
    for f in files:
        try:
            if f.lower().endswith(".csv"):
                sheets = {"csv": pd.read_csv(f)}
            else:                                   # xlsx/xls, or a file saved without an extension
                sheets = pd.read_excel(f, sheet_name=None)
        except Exception:
            continue
        for name, df in sheets.items():
            cols = [str(c).lower().replace(" ", "").replace("_", "-") for c in df.columns]
            if any(c.startswith("common") for c in cols) and any(c.startswith("var") for c in cols):
                out = Path(work) / "ruwv_word_sheet.csv"
                out.parent.mkdir(parents=True, exist_ok=True)
                df.to_csv(out, index=False)
                print(f"word sheet: {os.path.basename(f)} / {name} ({len(df)} rows)", flush=True)
                return str(out)
    raise FileNotFoundError("no sheet with Var-* and common columns under " + root)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=None, help="RUWV-NSR word sheet; default: first .xlsx under /kaggle/input")
    ap.add_argument("--out", default="byt5_results")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model", default="google/byt5-small")
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    a = ap.parse_args(argv)
    path = a.data or find_sheet()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    pairs = load_ruwv(path)
    parts = split_words(pairs, a.seed)
    lexicon = sorted({c for _, c in pairs})
    lexset = set(lexicon)
    norm = Normaliser(lexicon)
    test_q = queries(parts["test"])
    print(f"{len(pairs)} pairs; train {len(parts['train'])}, val {len(parts['val'])}; "
          f"{len(test_q)} test queries from {len({min(cs) for _, cs in test_q})} unseen words", flush=True)
    beams, history = train_and_predict(parts["train"], parts["val"], [v for v, _ in test_q], out, a.epochs,
                                        bs=a.bs, lr=a.lr, seed=a.seed, model_name=a.model)
    phon = [norm.phonetic(v, 10) for v, _ in test_q]
    preds = {"phonetic": phon,
             "byt5_lexicon_then_phonetic": [combine(b, lexset, p) for b, p in zip(beams, phon)],
             "byt5_free_top_beam": [b[:1] for b in beams]}
    res = evaluate(test_q, preds, seed=a.seed)
    res["byt5_beam_in_lexicon_share"] = float(np.mean([any(x in lexset for x in b) for b in beams]))
    res["history"], res["data_file"] = history, os.path.basename(path)
    res["model"], res["epochs"], res["batch_size"], res["lr"] = a.model, a.epochs, a.bs, a.lr
    (out / "summary.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({m: {k: res[m][k] for k in ("top1", "lo", "hi", "top5")} for m in preds}, indent=1))


if __name__ == "__main__":
    main()
