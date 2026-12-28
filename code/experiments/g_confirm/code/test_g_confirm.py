import numpy as np
import analyze_g_confirm as an
import run_g_confirm as g


def test_targets_follow_equation_one():
    # an overall target of .99 with 4,000 exact links and 1,000 residual queries permits a residual recall of .95
    assert abs(g.rr.slack_target(4000, 1000, .99) - .95) < 1e-12 and abs(g.rr.slack_target(9000, 1000, .95) - .5) < 1e-12


def test_verdict_needs_the_whole_interval():
    j = np.arange(20) * 1e-3
    x = an.verdicts({"H1": (1.25, {"a": 1.5 + j}), "H2": (.05, {"a": .051 + j / 10, "b": .06 + j}), "H3": (1.25, {"A": 1.4 + j, "B": 1.24 + j})})
    assert x["supported"] == {"H1": True, "H2": True, "H3": False}
    assert set(x["estimates"]["H3"]) == {"A", "B"} and "mean" in x["estimates"]["H1"]
