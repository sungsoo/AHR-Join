"""Unit tests of experiment 12: keys, scores, call counts, and the split."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_v_confirm as v  # noqa: E402


def test_proposals_start_with_the_rarest_word():
    index = {"a": [0, 1, 2, 3], "b": [1, 2], "c": [3], "d": [4, 5, 6]}
    assert v.proposals({"a", "b", "c", "d"}, index) == [3, 1, 2]          # "a" is too frequent; the list stops at three
    assert v.proposals({"a", "z"}, index) == []


def test_scores_are_bounded_and_one_for_equal_records():
    left = [("l0", None, frozenset({"canon", "s90"})), ("l1", None, frozenset({"nikon", "d40", "kit"}))]; vec = np.random.default_rng(0).normal(size=(2, 512)).astype(np.float32)
    s, contained = v.Scorer(left, vec).base([("r", None, frozenset({"canon", "s90"}))], vec[:1])
    for name, x in s.items():
        assert abs(x[0, 0] - 1) < 1e-5 and (x <= 1 + 1e-5).all() and x[0, 0] > x[0, 1], name
    assert contained[0].tolist() == [1, 0]


def toy(rank, asked=0):
    n = len(rank); rank = np.array(rank); return {"c|rare|exact": np.zeros(n, bool), "c|rare|right": np.zeros(n, bool), "c|rare|positive": rank >= 0, "c|rare|asked": np.full(n, asked),
                                                  "c|rare|s|rank": rank, "c|rare|s|truth": np.where(rank >= 0, .5, np.nan), "c|rare|s|n0": np.full(n, 9), "c|rare|s|n1": np.full(n, 8)}


def test_calls_count_key_questions_and_stop_at_the_partner():
    r = v.evaluate((toy([0, 4, -1], asked=2), "c", "rare", "s", 0))
    assert r["scan"] == (2 + 1) + (2 + 5) + (2 + 9) and r["fixed"]["3"] == [.5, (2 + 1) + (2 + 3) + (2 + 3)] and r["status"] == "exhaustive"


def test_good_ranking_gives_equal_policies(monkeypatch):
    monkeypatch.setattr(v, "REPS", 20); r = v.evaluate((toy([0] * 500 + [-1] * 100), "c", "rare", "s", 0))
    assert r["ahr"]["recall"] == 1 and r["paired"]["ratio"][0] == 1 and r["ahr"]["wrong"] == 0
