# Roman Urdu Variant Normalisation

**How well do simple normalisers map Roman Urdu spelling variants to one common spelling?**

Version `0.2.0` · Python 3.9+ · CPU only · optional `rapidfuzz` for speed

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
To be filled from `results/summary.md` after the run on RUWV-NSR.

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

## Licence and citation
Code: MIT. See `CITATION.cff`. The RUWV-NSR data keep their own licence.
