import numpy as np

import run_u_confirm as u

LEFT = [("a", "k1", frozenset({"deep", "join"})), ("b", "k2", frozenset({"deep", "rare"})), ("c", "k3", frozenset({"deep", "other"}))]


def test_tfidf_by_hand():
    out = u.profile(LEFT, [("q", None, frozenset({"deep", "rare", "unseen"}))], {"q": {"b"}}, "tfidf")
    deep, rare, unseen = 1.0, np.log(4 / 2) + 1, np.log(4) + 1
    want = (deep**2 + rare**2) / np.sqrt(deep**2 + rare**2) / np.sqrt(deep**2 + rare**2 + unseen**2)
    assert out["rank"][0] == 0 and np.isclose(out["truth"][0], want) and not out["exact"][0]


def test_exact_key_and_missing_partner():
    out = u.profile(LEFT, [("q", "k1", LEFT[0][2]), ("r", None, frozenset({"nothing"}))], {"q": {"a"}}, "tfidf")
    assert out["exact"].tolist() == [True, False] and out["exact_ok"][0] and out["rank"][1] == -1 and out["scan_calls"][0] == 0


def test_trigrams_forgive_a_typo():
    words, grams = (u.profile(LEFT, [("q", None, frozenset({"rares"})), ("r", None, frozenset({"deep"}))], {"q": {"b"}}, s) for s in ("tfidf", "trigram"))
    assert words["rank"][0] == -1 and grams["rank"][0] == 0
