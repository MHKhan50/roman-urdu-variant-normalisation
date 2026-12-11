---
license: apache-2.0
language:
- ur
base_model: google/byt5-small
pipeline_tag: text-generation
tags:
- roman-urdu
- spelling-normalisation
- byt5
- text-normalization
metrics:
- accuracy
---

# Roman Urdu spelling normaliser (ByT5-small)

Roman Urdu has no fixed spelling: *khushi*, *khushee* and *khooshi* are the same word. This model maps a variant
spelling to its common form. It is ByT5-small fine-tuned on word-variant pairs from RUWV-NSR. Because ByT5 reads raw
bytes, it needs no Roman Urdu vocabulary.

**Use it with a lexicon.** Generate 8 beams and keep the first one that is in your list of accepted spellings. On
unseen words that gave 83% top-1 accuracy on average (81-84% over three word splits), against 71% for a
hand-written phonetic key. The raw top beam alone was
right only 33-35% of the time.

## Results (held-out words)
Words were split 80/10/10 by common spelling, so test words and all their variants were never seen in training.
95% bootstrap intervals over words.

| Split | Phonetic key + edit distance | This model + lexicon | Raw top beam |
|---|---|---|---|
| Seed 0 (this checkpoint), 1,082 queries | 0.710 [0.675, 0.744] | **0.811 [0.778, 0.841]** | 0.332 |
| Seed 1, 1,062 queries | 0.715 [0.681, 0.748] | **0.842 [0.813, 0.872]** | 0.347 |
| Seed 2, 1,074 queries | 0.695 [0.663, 0.726] | **0.840 [0.813, 0.867]** | 0.345 |

Gains were largest for spellings 2+ edits away from the common form (+0.21 at distance 2, +0.13 at 3+).

## Usage
```python
from transformers import AutoTokenizer, T5ForConditionalGeneration

repo = "MHkhan50/roman-urdu-byt5-small-spelling-normaliser"
tok = AutoTokenizer.from_pretrained(repo)
model = T5ForConditionalGeneration.from_pretrained(repo).eval()

lexicon = {"khushi", "zindagi", "mohabbat"}          # your accepted spellings

def normalise(word, beams=8):
    x = tok([word], return_tensors="pt")
    out = model.generate(**x, num_beams=beams, num_return_sequences=beams, max_new_tokens=40)
    cands = [c.strip() for c in tok.batch_decode(out, skip_special_tokens=True)]
    return next((c for c in cands if c in lexicon), word)   # fall back to the input

print(normalise("khushee"))
```

## Training
ByT5-base (twice the size) reached the same accuracy only with a lower learning rate (0.833 vs 0.831 mean top-1
with the lexicon), so the smaller model is released.

- Base: `google/byt5-small`; AdamW, learning rate 3e-4, batch 64, linear decay with 100 warm-up steps, 8 epochs.
- The checkpoint with the lowest validation loss is kept (epoch 3 for this split).
- One Kaggle T4 GPU, about 17 minutes.

## Data
RUWV-NSR, Roman Urdu Word Variations and Normalized Sentiment Review Dataset, Mendeley Data v5,
doi:10.17632/v5jfhsvtmd.5 (CC BY 4.0). The dataset is not redistributed here.

## Limits
- Scored one word at a time, with no sentence context; words sharing a spelling family can still be confused.
- Closed vocabulary: the correct form is assumed to be in the lexicon.
- One dataset of informal review text; other domains (medical, SMS) may differ.
- Trained on 80% of the words, so the lexicon you supply matters more than the model's own guess.

## Demo
A small Gradio app is in the code repository (`hf/space/app.py`); run it locally with `pip install gradio transformers torch` and `python hf/space/app.py`.

## Code
https://github.com/MHKhan50/roman-urdu-variant-normalisation (`gpu/byt5_normaliser.py`); archived release:
https://doi.org/10.5281/zenodo.25106511 (v0.3.0)
