"""REQ-3 남은 비교 코드의 단위 검사(인공 자료, 도구 설치 불필요)."""
import copy
import sys
import tomllib
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "c1_confirm" / "code")]
import analyze_b_confirm as an  # noqa: E402
import b_policies as bp  # noqa: E402
import run_b_confirm as rn  # noqa: E402
from test_c1_confirm import fake_profile  # noqa: E402

PLAN = tomllib.loads((HERE.parent / "plan.toml").read_text(encoding="utf-8"))


def fake_pairs(n_exact=400, n_true=250, n_none=150, seed=0):
    prof = fake_profile(n_exact, n_true, n_none, seed)
    n = n_exact + n_true + n_none
    q, sim, lab = [], [], []
    for i in range(n):
        s = np.array([1.0, .3, .05]) if prof["exact"][i] else np.r_[prof["scores"][i], .05]
        y = np.zeros(len(s), bool)
        if prof["exact"][i]:
            y[0] = True
        elif prof["rank"][i] >= 0:
            y[prof["rank"][i]] = True
        q += [i] * len(s); sim += s.tolist(); lab += y.tolist()
    fam = np.where(prof["positive"], "tautomer", "negative")
    return rn.Pairs(rn.rk.KWorkload(prof), np.array(q), np.arange(len(q)), np.array(sim), np.array(lab), n,
                    prof["exact"], prof["exact_ok"], fam)


def slow_supg(a, lab, S, m, coef, target=.95):
    """원문 Algorithm 4를 임계값마다 정의대로 계산한 느린 구현."""
    o, pr = lab[S] * m, a[S]
    if o.sum() == 0:
        return len(a)

    def tau(g):
        good = [t for t in np.unique(a) if o[pr >= t].sum() / o.sum() >= g - 1e-12]
        return max(good) if good else min(a)

    t = tau(target)
    z1, z2 = o * (pr >= t), o * (pr < t)
    ub = z1.mean() + coef * z1.std() / np.sqrt(len(S)); lb = z2.mean() - coef * z2.std() / np.sqrt(len(S))
    lb = max(lb, 0)
    return int((a >= tau(ub / (ub + lb))).sum())


class Supg(unittest.TestCase):
    def test_matches_definition(self):
        r = np.random.default_rng(0)
        for _ in range(150):
            a = np.sort(np.round(r.random(300), 2))[::-1]  # 동점을 많이 만든다
            lab = r.random(300) < a ** 2
            S, m = bp.supg_sample(a, 80, r)
            for c in bp.COEF.values():
                self.assertEqual(bp.supg_count(a, lab[S], S, m, c), slow_supg(a, lab, S, m, c))

    def test_coefficients(self):
        self.assertAlmostEqual(bp.COEF["paper"] ** 2, 2 * np.log(40)); self.assertAlmostEqual(bp.COEF["official"] ** 2, 2 * np.log(20))

    def test_weights_are_unbiased(self):
        r = np.random.default_rng(1); a = np.sort(r.random(500))[::-1]; lab = r.random(500) < a
        S, m = bp.supg_sample(a, 200000, r)
        self.assertAlmostEqual((lab[S] * m).mean(), lab.mean(), delta=.005)

    def test_no_positive_selects_all(self):
        S, m = bp.supg_sample(np.linspace(1, .1, 50), 20, np.random.default_rng(0))
        self.assertEqual(bp.supg_count(np.linspace(1, .1, 50), np.zeros(20, bool), S, m, 2.), 50)

    def test_recall_guarantee(self):
        r = np.random.default_rng(3); a = np.sort(r.random(4000))[::-1]; lab = r.random(4000) < a ** 3
        miss = 0
        for _ in range(400):
            S, m = bp.supg_sample(a, 1000, r); c = bp.supg_count(a, lab[S], S, m, bp.COEF["paper"])
            miss += lab[:c].sum() / lab.sum() < .95
        self.assertLessEqual(miss / 400, .05 + 3 * np.sqrt(.05 * .95 / 400))


class Verification(unittest.TestCase):
    def test_verify_selected_by_hand(self):
        q = np.array([0, 0, 0, 1, 1, 2]); j = np.array([0, 1, 2, 0, 1, 0]); lab = np.array([0, 1, 0, 1, 0, 0], bool)
        first = np.array([1, 0, bp.NEVER]); sel = np.array([1, 1, 1, 1, 1, 1], bool); none = np.zeros(6, bool)
        got, ask, _ = bp.verify_selected(q, j, lab, first, 3, sel, none)
        self.assertEqual((got.tolist(), ask), ([True, True, False], 4))          # 0번 2회, 1번 1회, 2번 1회
        known = np.array([1, 0, 0, 1, 0, 0], bool)
        got, ask, done = bp.verify_selected(q, j, lab, first, 3, sel, known)
        self.assertEqual((got.tolist(), ask, done.tolist()), ([True, True, False], 2, [False, True, False]))

    def test_budgeted_verify_against_loop(self):
        r = np.random.default_rng(0)
        for _ in range(100):
            q = np.repeat(np.arange(12), 5); lab = np.zeros(60, bool)
            for i in range(0, 12, 2):
                lab[i * 5 + r.integers(5)] = True
            s, tie = np.round(r.random(60), 1), r.random(60); B = int(r.integers(0, 70))
            got, calls = np.zeros(12, bool), 0
            for i in np.lexsort((-tie, -s)):
                if got[q[i]]:
                    continue
                if calls == B:
                    break
                calls += 1; got[q[i]] |= lab[i]
            g, c = bp.budgeted_verify(q, lab, s, tie, B, 12)
            self.assertEqual((g.tolist(), c), (got.tolist(), calls))

    def test_label_until(self):
        k, c = bp.label_until(np.array([3, 4, 5]), 2, np.array([2, 0, 1]), 11)
        self.assertEqual((k.tolist(), c), ([2, 0], 10))
        self.assertEqual(bp.label_until(np.array([9]), 2, np.array([0]), 5)[1], 2)

    def test_f1_threshold_against_brute_force(self):
        r = np.random.default_rng(2)
        for _ in range(100):
            s = np.round(r.random(30), 1); y = r.random(30) < s; pos = int(y.sum()) + 3
            f = {t: 2 * y[s >= t].sum() / ((s >= t).sum() + pos) for t in np.unique(s)}
            self.assertEqual(bp.f1_threshold(s, y, pos), max(t for t in f if f[t] >= max(f.values()) - 1e-12))

    def test_best_candidate(self):
        b = bp.best_candidate(np.array([0, 0, 0, 1]), np.array([.5, .9, .9, .1]), np.array([.9, .2, .3, .1]))
        self.assertEqual(b.tolist(), [2, 3])


class Runner(unittest.TestCase):
    def setUp(self):
        self.p = fake_pairs(); self.w = self.p.w
        self.d = self.w.draw(np.random.default_rng(0), 100); self.a = rn.ahr_run(self.w, self.d, .95)

    def test_ahr_equals_previous_runner(self):
        m = self.w.measure_k(rn.T0, self.a["verify_limit"], self.d)
        for x, y in (("final", "final_residual_recall"), ("heldout", "heldout_final_residual_recall"),
                     ("calibration", "calibration_calls"), ("execution", "execution_calls"), ("total", "total_calls")):
            self.assertAlmostEqual(self.a[x], m[y])

    def test_requests_do_not_leak(self):
        rq = rn.tool_requests(self.p, self.a, np.random.default_rng(0))
        for f in rq.values():
            self.assertFalse(set(self.p.q[f["train"]]) & set(self.p.q[f["score"]]))
        al = rq["alone"]
        self.assertFalse((al["threshold_queries"] & al["test_queries"]).any())
        self.assertLessEqual(al["label_cost"], self.a["total"])
        self.assertFalse(al["test_queries"][self.w.res[self.d]].any())

    def test_perfect_and_reversed_tool(self):
        p, a = self.p, self.a; rq = rn.tool_requests(p, a, np.random.default_rng(0)); i, k = rq["verify"]["score"], rq["alone"]["score"]
        good, bad = rn.eval_verify(p, a, i, p.lab[i] * 1.), rn.eval_verify(p, a, i, -1. * p.lab[i])
        self.assertEqual(good["heldout_final_recall"], 1.); self.assertLess(bad["heldout_final_recall"], .9)
        self.assertTrue(good["within_budget"] and bad["within_budget"])
        g = rn.eval_alone(p, a, rq["alone"], k, p.lab[k] * 1.)
        self.assertEqual((g["precision"], g["recall"], g["false_link_rate"]), (1., 1., 0.))

    def test_compare_structure(self):
        def scorer(p, req):
            s = {(t, r, f): p.sim[rq[f]["score"]] for r, _, rq in req for f in ("verify", "alone") for t in rn.TOOLS}
            return s, {t: {"all_scored": True, "max_similarity_error": 0.} for t in rn.TOOLS}
        o = rn.compare(self.p, 1, 20, 5, scorer)
        self.assertEqual(set(o["methods"]), {f"{n}{v}" for n in self.p.scopes for v in ("", "_official")} | {"slack_e2e"})
        self.assertAlmostEqual(o["verify"]["splink"]["diff"], o["verify"]["tanimoto"]["diff"])  # 같은 순서면 같은 결과
        self.assertEqual(o["e2e_select"]["received_residual_recall"] >= o["e2e_select"]["final"], True)

    def test_same_scope_when_nothing_is_exact(self):
        p = fake_pairs(n_exact=0); r = lambda n: rn.supg_run(p, n, 400, np.random.default_rng(5))[n]
        self.assertEqual(r("supg_all"), r("supg_residual_score"))                 # 음성 대조: 정확 식별이 없으면 같다


def fake_results(d1=.06, h2=.02, h3=.0, h4=.0, h5=.05, below=0., cert=1., err=0., budget=True, sd=.004):
    r = np.random.default_rng(0); out = []
    e = lambda v: float(v + r.normal(0, sd))
    for _ in range(80):
        c = lambda: {"certified_rate": cert, "methods": {"supg_all": {"below_target": below}},
                     "pairs": {"supg_all": {"diff": e(d1)}, "supg_residual_score": {"cost_increase": e(h2)},
                               "supg_residual_rank": {"cost_increase": e(h2)}},
                     "verify": {"splink": {"diff": e(h3), "within_budget": budget}, "dedupe": {"diff": e(h4), "within_budget": True}},
                     "alone": {t: {"diff": e(h5), "within_budget": True} for t in ("splink", "dedupe")},
                     "tool_info": {"splink": {"all_scored": True, "max_similarity_error": 0.},
                                   "dedupe": {"all_scored": True, "max_similarity_error": err}}}
        out.append({"main": {d: c() for d in an.AB}})
    return out


class Judgement(unittest.TestCase):
    G = {"G1": True, "G2": True, "G4": True}

    def j(self, gates=None, **kw):
        return an.judge(fake_results(**kw), PLAN, gates or self.G)

    def test_each_branch(self):
        S = lambda **kw: self.j(**kw)["supported"]
        self.assertTrue(all(S().values()))
        for h, kw in (("H1", dict(d1=.04)), ("H2", dict(h2=.12)), ("H2", dict(h2=.0999)), ("H3", dict(h3=-.03)),
                      ("H4", dict(h4=-.0201)), ("H5", dict(h5=.01))):
            s = S(**kw); self.assertFalse(s[h], (h, kw)); self.assertEqual(sum(s.values()), 4)

    def test_gates_block_only_their_claims(self):
        for kw, blocked in ((dict(below=.06), {"H1"}), (dict(err=1e-3), {"H4", "H5"}), (dict(cert=.7), {"H3", "H4", "H5"}),
                            (dict(budget=False), {"H3", "H4", "H5"}), (dict(gates={**self.G, "G2": False}), {"H1", "H2"}),
                            (dict(gates={**self.G, "G1": False}), {"H1", "H2", "H3", "H4", "H5"})):
            o = self.j(**kw); self.assertEqual(set(o["blocked"]), blocked)
            self.assertEqual({h for h, v in o["supported"].items() if not v}, blocked)

    def test_conclusions(self):
        C = lambda h, **kw: self.j(**kw)["conclusion"][h]
        self.assertIn("비슷", C("H2")); self.assertEqual(C("H2", h2=-.05), "비용이 더 싸다고 쓴다.")
        self.assertTrue(C("H2", h2=.2).startswith("SUPG(잔여)가 더 싸다"))
        self.assertIn("도구가 낫다", C("H3", h3=-.05)); self.assertIn("구간만", C("H3", h3=-.01, sd=.05))
        self.assertIn("한정", C("H1", d1=.01)); self.assertIn("좁힌다", C("H5", h5=.0))

    def test_missing_seed(self):
        r = fake_results(); r[5]["main"][an.AB[0]]["pairs"] = {}
        o = an.judge(r, PLAN, self.G); self.assertEqual(o["missing"], ["H1", "H2"])


if __name__ == "__main__":
    unittest.main()
