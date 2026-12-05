from pathlib import Path

import pytest

from variantlab.data import gold, load_pairs_csv
from variantlab.evaluate import evaluate, markdown
from variantlab.normalise import Normaliser, levenshtein, phonetic_key

DATA = Path(__file__).parents[1] / "data" / "variant_pairs.csv"


def test_levenshtein_and_key():
    assert levenshtein("kitab", "kitaab") == 1
    assert phonetic_key("bohat") == phonetic_key("bhot") == phonetic_key("bohut")
    assert phonetic_key("achha") == phonetic_key("acha")
    assert phonetic_key("shukriya") == phonetic_key("shukria")


def test_normaliser_methods():
    n = Normaliser(["achha", "bohat", "shukriya", "zindagi"])
    assert n.predict("edit", "acha")[0] == "achha"
    assert n.predict("phonetic", "bhot")[0] == "bohat"
    assert n.predict("ngram", "zindagee")[0] == "zindagi"
    assert n.predict("identity", "bhot") == []
    with pytest.raises(ValueError):
        n.predict("bad", "x")


def test_fixture_evaluation():
    pairs = load_pairs_csv(DATA)
    g, lex = gold(pairs)
    assert "bohat" in lex and g["bhot"] == {"bohat"}
    s = evaluate(pairs, n_boot=50, log=lambda *_: None)
    assert s["queries"] == len([v for v, c in pairs if v != c])
    assert s["methods"]["identity"]["top1"] == 0.0
    assert 0 < s["methods"]["phonetic"]["top1"] <= 1
    assert "Phonetic key" in markdown({k: v for k, v in s.items() if k != "_rows"})


def test_ambiguous_variant_accepts_either_word():
    s = evaluate([("main", "mein"), ("main", "main"), ("mein", "mein"), ("mai", "mein")], n_boot=0, log=lambda *_: None)
    assert s["collisions"] == 0      # "main" is a common form itself, so it is not a query
