"""Export the ByT5 normaliser to ONNX (encoder + decoder), quantise to int8, and check it.

Checks on 300 variants from the RUWV-NSR word sheet:
  1. ONNX beam search (beam.py, the same algorithm as the browser) vs Hugging Face generate: top beam and
     first lexicon hit agree;
  2. int8 vs fp32 ONNX: first lexicon hit agrees.
Writes the static Space (space/ + the two int8 models + refs.json) to OUT/space and zips it.
"""
import argparse, json, os, random, shutil, sys, time, zipfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from beam import beam_search, encode  # noqa: E402

REPO = "MHkhan50/roman-urdu-byt5-small-spelling-normaliser"


def load_pairs(root="/kaggle/input"):
    import glob
    import pandas as pd
    for f in sorted(glob.glob(f"{root}/**/*", recursive=True)):
        if not os.path.isfile(f) or not f.lower().endswith((".xlsx", ".xls", ".csv")):
            continue
        sheets = {"csv": pd.read_csv(f)} if f.lower().endswith(".csv") else pd.read_excel(f, sheet_name=None)
        for df in sheets.values():
            cols = {c: str(c).lower().replace(" ", "").replace("_", "-") for c in df.columns}
            com = [c for c, n in cols.items() if n.startswith("common")]
            var = [c for c, n in cols.items() if n.startswith("var")]
            if com and var:
                pairs = []
                for _, r in df.iterrows():
                    c = str(r[com[0]]).strip().lower()
                    for v in var:
                        if isinstance(r[v], str) and r[v].strip() and r[v].strip().lower() != c:
                            pairs.append((r[v].strip().lower(), c))
                print(f"word sheet: {f} ({len(pairs)} variant pairs)", flush=True)
                return pairs
    raise FileNotFoundError("no RUWV-NSR word sheet under " + root)


def export(model, out):
    import torch

    class Enc(torch.nn.Module):
        def __init__(s, m): super().__init__(); s.m = m
        def forward(s, input_ids, attention_mask):
            return s.m.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state

    class Dec(torch.nn.Module):
        def __init__(s, m): super().__init__(); s.m = m
        def forward(s, decoder_input_ids, encoder_hidden_states, encoder_attention_mask):
            h = s.m.decoder(input_ids=decoder_input_ids, encoder_hidden_states=encoder_hidden_states,
                            encoder_attention_mask=encoder_attention_mask, use_cache=False).last_hidden_state[:, -1, :]
            if s.m.config.tie_word_embeddings:
                h = h * (s.m.config.d_model ** -0.5)
            return torch.log_softmax(s.m.lm_head(h), dim=-1)

    def _export(*args, **kw):
        try:
            torch.onnx.export(*args, dynamo=False, **kw)
        except TypeError:                                  # older torch without the dynamo flag
            torch.onnx.export(*args, **kw)

    ids = torch.tensor([encode("khushee")]); mask = torch.ones_like(ids)
    _export(Enc(model), (ids, mask), out / "encoder.onnx", input_names=["input_ids", "attention_mask"],
                      output_names=["hidden"], dynamic_axes={"input_ids": {0: "b", 1: "s"}, "attention_mask": {0: "b", 1: "s"},
                                                             "hidden": {0: "b", 1: "s"}}, opset_version=17)
    hid = model.encoder(input_ids=ids, attention_mask=mask).last_hidden_state
    dec = torch.zeros((1, 3), dtype=torch.long)
    _export(Dec(model), (dec, hid, mask), out / "decoder.onnx",
                      input_names=["decoder_input_ids", "encoder_hidden_states", "encoder_attention_mask"],
                      output_names=["logp"], dynamic_axes={"decoder_input_ids": {0: "b", 1: "t"},
                                                           "encoder_hidden_states": {0: "b", 1: "s"},
                                                           "encoder_attention_mask": {0: "b", 1: "s"}, "logp": {0: "b"}},
                      opset_version=17)


def onnx_normaliser(folder, suffix=""):
    import onnxruntime as ort
    enc = ort.InferenceSession(str(folder / f"encoder{suffix}.onnx"), providers=["CPUExecutionProvider"])
    dec = ort.InferenceSession(str(folder / f"decoder{suffix}.onnx"), providers=["CPUExecutionProvider"])

    def run(word, k=8):
        ids = np.array([encode(word)], dtype=np.int64); mask = np.ones_like(ids)
        h = enc.run(None, {"input_ids": ids, "attention_mask": mask})[0]

        def step(seqs):
            n = len(seqs)
            lp = dec.run(None, {"decoder_input_ids": np.array(seqs, dtype=np.int64),
                                "encoder_hidden_states": np.repeat(h, n, 0), "encoder_attention_mask": np.repeat(mask, n, 0)})[0]
            return [[float(x) for x in row] for row in lp]
        return beam_search(step, k=k)
    return run


def first_hit(beams, lex):
    return next((b for b in beams if b in lex), None)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="byt5_onnx"); ap.add_argument("--n", type=int, default=300)
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    import torch
    from transformers import AutoTokenizer, T5ForConditionalGeneration
    from onnxruntime.quantization import QuantType, quantize_dynamic
    tok = AutoTokenizer.from_pretrained(REPO); model = T5ForConditionalGeneration.from_pretrained(REPO).eval()
    with torch.no_grad():
        export(model, out)
    for part in ("encoder", "decoder"):
        quantize_dynamic(str(out / f"{part}.onnx"), str(out / f"{part}_int8.onnx"), weight_type=QuantType.QInt8)
    sizes = {f.name: round(f.stat().st_size / 1e6, 1) for f in out.glob("*.onnx")}
    print("sizes MB:", sizes, flush=True)

    pairs = load_pairs(); lex = {c for _, c in pairs}
    sample = random.Random(0).sample(pairs, a.n)
    fp32, int8 = onnx_normaliser(out), onnx_normaliser(out, "_int8")
    rows, t0 = [], time.time()
    for v, c in sample:
        x = tok([v], return_tensors="pt")
        with torch.no_grad():
            g = model.generate(**x, num_beams=8, num_return_sequences=8, max_new_tokens=40)
        hf = [s.strip() for s in tok.batch_decode(g, skip_special_tokens=True)]
        b32, b8 = fp32(v), int8(v)
        rows.append({"variant": v, "common": c, "hf": hf, "onnx": b32, "int8": b8})
    agree = lambda f: float(np.mean([f(r) for r in rows]))
    check = {
        "n": len(rows),
        "top_beam_onnx_vs_hf": agree(lambda r: r["onnx"][0] == r["hf"][0]),
        "lexicon_hit_onnx_vs_hf": agree(lambda r: first_hit(r["onnx"], lex) == first_hit(r["hf"], lex)),
        "lexicon_hit_int8_vs_fp32": agree(lambda r: first_hit(r["int8"], lex) == first_hit(r["onnx"], lex)),
        "correct_hf": agree(lambda r: first_hit(r["hf"], lex) == r["common"]),
        "correct_int8": agree(lambda r: first_hit(r["int8"], lex) == r["common"]),
        "seconds_per_word_int8_python": None, "sizes_mb": sizes,
        "note": "sample includes training words, so 'correct' is a parity check, not a test score",
    }
    t1 = time.time(); [int8(r["variant"]) for r in rows[:30]]; check["seconds_per_word_int8_python"] = (time.time() - t1) / 30
    print(json.dumps(check, indent=1), flush=True)
    (out / "onnx_check.json").write_text(json.dumps({"check": check, "rows": rows}, indent=1))

    space = out / "space"; shutil.copytree(HERE / "space", space, dirs_exist_ok=True)
    for part in ("encoder", "decoder"):
        shutil.copy(out / f"{part}_int8.onnx", space / f"{part}_int8.onnx")
    refs = [{"word": r["variant"], "int8_beams": r["int8"]} for r in rows[:5]]
    (space / "refs.json").write_text(json.dumps(refs, indent=1, ensure_ascii=False))
    with zipfile.ZipFile(out.with_suffix(".zip"), "w", zipfile.ZIP_STORED) as z:
        for f in space.rglob("*"):
            z.write(f, f.relative_to(out))
        z.write(out / "onnx_check.json", "onnx_check.json")
    print("wrote", out.with_suffix(".zip"), flush=True)


if __name__ == "__main__":
    main()
