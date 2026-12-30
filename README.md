# Roman Urdu Variant Normalisation

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25106511.svg)](https://doi.org/10.5281/zenodo.25106511)
[![tests](https://github.com/MHKhan50/roman-urdu-variant-normalisation/actions/workflows/tests.yml/badge.svg)](https://github.com/MHKhan50/roman-urdu-variant-normalisation/actions/workflows/tests.yml)

**How well do simple normalisers map Roman Urdu spelling variants to one common spelling?**

Version `0.3.0` · Python 3.9+ · baselines on CPU (optional `rapidfuzz` for speed); ByT5 models on a Kaggle GPU

Roman Urdu has no standard spelling: *bohat, bhot, bohut* and *achha, acha* are the same words. Systems that read Roman
Urdu (sentiment classifiers, search, agents) often normalise spelling first. This project measures, on a published
variant lexicon, how often three simple normalisers recover the common spelling, and where they fail.

## Data (not redistributed)
**RUWV-NSR word variations** (Soomro et al., 2024, *Data in Brief* 57, 111170; Mendeley Data
doi:10.17632/v5jfhsvtmd.5): 5,244 Roman Urdu words, each with one to five spelling variants and its most frequent
("common") spelling, 19,527 spellings in all. Download it from
https://data.mendeley.com/datasets/v5jfhsvtmd/5 and check its licence there; this repository contains only a 12-pair
synthetic fixture (`data/variant_pairs.csv`) for the tests, and committed results contain no dataset words.

## Task and methods
Every variant that differs from its common spelling is a query; the answer must be one of the 5,244 common spellings
(the lexicon). A variant listed under two words accepts either. Methods:
- **Identity**: leave the word unchanged (baseline; correct only if the variant is already the common form).
- **Edit distance**: the lexicon word with the smallest Levenshtein distance.
- **Character n-gram cosine**: the lexicon word with the most similar character 2- and 3-grams.
- **Phonetic key + edit distance**: words with the same key (doubled letters collapsed, *ph/f, q/k, w/v, ee/i, oo/u*
  unified, vowels after the first letter dropped), ranked by edit distance; edit distance when no word shares the key.
  The key was fixed before looking at the data.

Reported: top-1 accuracy with a 95% bootstrap interval over words, top-5, top-1 by edit distance from the common form,
the share of variants that are themselves another word's common spelling (unavoidable errors for any word-level
normaliser), and the share that share their common form's phonetic key.

## Results

![Top-1 accuracy by method and by edit distance](figures/top1_by_distance.png)

**Data.** RUWV-NSR, Roman Urdu Word Variations and Normalized Sentiment Review Dataset
(Mendeley Data, v5, doi:10.17632/v5jfhsvtmd.5). The word sheet gives 10,865 variant
spellings of 4,837 words. Each variant is mapped to one of 5,211 common spellings.
The SHA-256 of the input file is in `results/results_input_sha256.txt`. The dataset itself
is not redistributed here.

**Task.** Each method gets a variant spelling and ranks all 5,211 common spellings. It is
correct at top-1 when the dataset's common form is ranked first. The 95% intervals are
bootstrap intervals over words (all variants of a word are resampled together). Results are also split by the edit distance between the
variant and its common form.

| Method | Top-1 [95% CI] | Top-5 | Top-1, distance 1 | 2 | 3+ |
|---|---|---|---|---|---|
| Identity (no change) | 0.000 [0.000, 0.000] | 0.000 | 0.000 | 0.000 | 0.000 |
| Edit distance | 0.531 [0.520, 0.543] | 0.822 | 0.677 | 0.317 | 0.159 |
| Character n-gram cosine | 0.558 [0.547, 0.569] | 0.823 | 0.745 | 0.284 | 0.076 |
| **Phonetic key + edit distance** | **0.710 [0.698, 0.720]** | **0.939** | **0.828** | **0.560** | **0.328** |

The number of queries at edit distance 1 / 2 / 3+ is 6,863 / 3,080 / 922.

No variant is also another word's common spelling, so the mapping has no built-in
ambiguity. 85.1% of variants share the phonetic key of their common form.

**Findings.**

- The phonetic key with edit-distance tie-breaking is the best method: 71.0% top-1 and
  93.9% top-5. That is 17.9 points above plain edit distance, and the intervals do not
  overlap.
- The gain grows as the spellings move further apart. At distance 2 it scores 0.560
  against 0.317, and at distance 3+ it scores 0.328 against 0.159. Vowel and doubled-letter
  changes cost a lot under edit distance but are free under the key.
- Character n-grams beat edit distance on near variants (distance 1). They are the weakest
  method on distant ones (distance 3+).
- 85.1% of variants share the key, but top-1 is only 71.0%. This gap suggests that several
  common forms often share one key. Breaking those ties needs sentence context, which is the
  next step.

**Limitations.**

- This is a closed-vocabulary test: the correct form is always among the candidates.
- Each word is scored on its own, without the sentence it came from.
- There is one dataset.
- The phonetic rules were written by hand for Roman Urdu, before this run.

## Learned normaliser: ByT5-small (GPU)

`gpu/byt5_normaliser.py` fine-tunes ByT5-small (byte-level, so no Roman Urdu vocabulary is needed) to map a variant to
its common spelling. Words are split 80/10/10 **by common spelling**, so every test word and all its variants are unseen
in training. At prediction time the first of 8 beam outputs that is a lexicon word is taken, and the phonetic ranking
fills the rest of the list. The phonetic method is scored on the same test words. Kaggle T4, about 17 minutes per run.

| Split seed | Test words / queries | Phonetic top-1 [95% CI] | ByT5 + lexicon top-1 [95% CI] | Top-5 (phonetic / ByT5) | ByT5 raw top beam |
|---|---|---|---|---|---|
| 0 | 480 / 1,082 | 0.710 [0.675, 0.744] | **0.811 [0.778, 0.841]** | 0.930 / 0.957 | 0.332 |
| 1 | 481 / 1,062 | 0.715 [0.681, 0.748] | **0.842 [0.813, 0.872]** | 0.938 / 0.958 | 0.347 |
| 2 | 480 / 1,074 | 0.695 [0.663, 0.726] | **0.840 [0.813, 0.867]** | 0.939 / 0.953 | 0.345 |
| Mean | | 0.706 | **0.831** | 0.936 / 0.956 | 0.341 |

By edit distance to the common form (mean of the three splits):

| | Distance 1 | Distance 2 | Distance 3+ |
|---|---|---|---|
| Phonetic | 0.835 | 0.543 | 0.303 |
| ByT5 + lexicon | 0.918 | 0.757 | 0.436 |

- **ByT5 with the lexicon beat the phonetic key on all three splits**, by 10.2, 12.7 and 14.5 points (mean +12.5), and
  the 95% intervals do not overlap on any split.
- **The gain is largest on distant spellings**: +0.21 at distance 2 and +0.13 at distance 3+, against +0.08 at
  distance 1.
- **The lexicon is essential.** The raw top beam was right only 33-35% of the time: the model learns useful candidates,
  but on unseen words its first guess is often a plausible spelling that is not the common one. For 18-20% of variants
  none of the 8 beams was a lexicon word, so the phonetic ranking decided.
- **Training needed only 2-3 epochs.** Validation loss was lowest at epoch 3, 2 and 2 and rose after that; the best
  checkpoint is the one evaluated.
- Model: [MHkhan50/roman-urdu-byt5-small-spelling-normaliser](https://huggingface.co/MHkhan50/roman-urdu-byt5-small-spelling-normaliser) (split seed 0). Local demo: `pip install gradio transformers torch && python hf/space/app.py`.

### Does a bigger model help? ByT5-base

Same splits, lexicon step and evaluation with `google/byt5-base` (about twice the parameters), batch 32, in two
settings: the small model's learning rate (3e-4, 4 epochs), and a lower one (1e-4, 2 epochs). Kaggle T4.

| Split seed | ByT5-small + lexicon | Base, lr 3e-4 | Base, lr 1e-4 [95% CI] |
|---|---|---|---|
| 0 | 0.811 | 0.760 | 0.820 [0.788, 0.850] |
| 1 | 0.842 | 0.779 | 0.836 [0.807, 0.865] |
| 2 | 0.840 | 0.783 | 0.842 [0.812, 0.867] |
| Mean | 0.831 | 0.774 | **0.833** |

- **With the small model's learning rate the larger model over-fitted** after one epoch and was 5.7 points worse.
- **With a lower learning rate it matched the small model** (mean 0.833 vs 0.831; per split +0.008, -0.006, +0.002)
  but did not beat it. Validation loss was still falling after two epochs, so longer training might add a little.
- **Twice the parameters bought no measurable gain here**, so the small model is the one released: it is faster and
  fits in a browser.

## Run
```bash
python3 -m pip install --user pandas openpyxl rapidfuzz
python3 -m pytest -q
python3 -m variantlab.cli --data path/to/RUWV_words.xlsx --out results
```
`scripts/run_ruwv.sh` finds the word-variation sheet in a downloaded Mendeley folder and runs everything.

## Limitations
One lexicon, built by one team; context-free (a word-level normaliser cannot tell *main* "I" from *main* as a spelling
of *mein* "in"); the lexicon defines the "common" spelling, which is a convention, not a rule of the language.

## Reference
Soomro, M. A., Memon, R. N., Chandio, A. A., Leghari, M., & Soomro, M. H. (2024). A dataset of Roman Urdu text with
spelling variations for sentence level sentiment analysis. *Data in Brief*, 57, 111170.
https://doi.org/10.1016/j.dib.2024.111170

## Datasets, models and demos

- RUWV-NSR word variations (Kaggle): <https://www.kaggle.com/datasets/muzammalhussain11/ruwv-nsr-word-variations>
- Demo (Hugging Face Space): <https://huggingface.co/spaces/MHkhan50/roman-urdu-spelling-normaliser>

## Licence and citation
Code: MIT. See `CITATION.cff`. The RUWV-NSR data keep their own licence.

## Authors

**Muzammal Hussain**

Software engineer, data scientist and AI researcher based in Glasgow, United Kingdom (ORCID: [0009-0001-2570-5686](https://orcid.org/0009-0001-2570-5686)).
