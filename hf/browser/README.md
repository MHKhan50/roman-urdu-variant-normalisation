# Browser demo

`export_onnx.py` exports the normaliser to ONNX (encoder, and a decoder that returns next-byte log-probabilities),
quantises both to int8, and checks the browser beam search against Hugging Face `generate` on 300 variants
(`onnx_check.json`). `space/` is the static Space; `beam.js` mirrors `beam.py`, and `tests/test_beam_parity.py`
checks that the two return identical results. Kaggle: `notebooks/roman_urdu_byt5_onnx_export_cpu.ipynb` (CPU).
