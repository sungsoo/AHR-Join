"""REQ-3 보강 실험 코드의 단위 검사(인공 자료, 도구 설치 불필요)."""
import sys
import tomllib
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "b_confirm" / "code"), str(HERE.parents[1] / "c1_confirm" / "code")]
import analyze_b2_confirm as an  # noqa: E402
import b2_policies as b2  # noqa: E402
import b_policies as bp  # noqa: E402
import run_b2_confirm as r2  # noqa: E402
from test_b_confirm import fake_pairs  # noqa: E402

rn = r2.rn
PLAN = tomllib.loads((HERE.parent / "plan.toml").read_text(encoding="utf-8"))


def random_pairs(rng, n_query=40, ties=False):
    q = np.sort(rng.integers(0, n_query, 600))
    score = np.round(rng.random(len(q)), 1 if ties else 9)
    tie = rng.random(len(q))
    lab = np.zeros(len(q), bool)
    for i in rng.choice(n_query, n_query * 2 // 3, replace=False):  # 쿼리마다 짝은 많아야 하나
        m = np.flatnonzero(q == i)
        if len(m):
            lab[rng.choice(m)] = True
    return q, lab, score, tie


def slow_ranked(q, lab, score, tie, budget, n_query):
    """정의대로 한 쌍씩 도는 느린 구현."""
    per = {i: sorted(np.flatnonzero(q == i), key=lambda j: (-score[j], -tie[j], j)) for i in range(n_query)}
    rows = sorted(((k, -score[j], -tie[j], j) for v in per.values() for k, j in enumerate(v)))
    got, asked = np.zeros(n_query, bool), 0
    for _, _, _, j in rows:
        if got[q[j]]:
            continue
        if asked == budget:
            break
        asked += 1
        got[q[j]] = lab[j]
    return got, asked


class Allocation(unittest.TestCase):
    def test_rank_in_query(self):
        q, _, s, t = random_pairs(np.random.default_rng(1), ties=True)
        k = b2.rank_in_query(q, s, t)
        for i in np.unique(q):
            m = np.flatnonzero(q == i)
            want = sorted(m, key=lambda j: (-s[j], -t[j], j))
            self.assertEqual([int(k[j]) for j in want], list(range(len(m))))

    def test_matches_slow_reference(self):
        for seed in range(30):
            rng = np.random.default_rng(seed)
            q, lab, s, t = random_pairs(rng, ties=seed % 2 == 0)
            for budget in (0, 1, 17, 40, 95, 300, 10 ** 6):
                got, asked = b2.ranked_verify(q, lab, s, t, budget, 40)
                want, n = slow_ranked(q, lab, s, t, budget, 40)
                self.assertTrue(np.array_equal(got, want), (seed, budget)); self.assertEqual(asked, n)
                self.assertLessEqual(asked, budget)

    def test_exact_budget_equals_top_k(self):
        """예산이 쿼리마다 상위 K개를 확인하는 데 드는 호출 수와 같으면 결과도 상위 K개 확인과 같다."""
        for seed in range(10):
            q, lab, s, t = random_pairs(np.random.default_rng(100 + seed))
            k = b2.rank_in_query(q, s, t)
            first = np.full(40, b2.NEVER); first[q[lab]] = k[lab]
            for K in (1, 2, 3, 5, 10):
                need = int(((k < K) & (k <= first[q])).sum())
                got, asked = b2.ranked_verify(q, lab, s, t, need, 40)
                self.assertEqual(asked, need); self.assertTrue(np.array_equal(got, first < K))

    def test_global_order_is_the_adopted_rule(self):
        q, lab, s, t = random_pairs(np.random.default_rng(7), ties=True)
        for budget in (5, 60, 400):
            a = b2.verify_in_order(q, lab, np.lexsort((-t, -s)), budget, 40)
            b = bp.budgeted_verify(q, lab, s, t, budget, 40)
            self.assertTrue(np.array_equal(a[0], b[0])); self.assertEqual(a[1], b[1])


class Runner(unittest.TestCase):
    def setUp(self):
        self.p = fake_pairs(); w = self.p.w
        self.a = rn.ahr_run(w, w.draw(np.random.default_rng(0), 100), .95)
        self.i = rn.tool_requests(self.p, self.a, np.random.default_rng(0))["verify"]["score"]

    def test_eval_rank(self):
        p, a, i = self.p, self.a, self.i
        good, bad = r2.eval_rank(p, a, i, p.lab[i] * 1.), r2.eval_rank(p, a, i, -1. * p.lab[i])
        self.assertEqual((good["heldout_final_recall"], good["true_at_rank1"], good["true_mean_rank"]), (1., 1., 0.))
        self.assertLess(bad["heldout_final_recall"], good["heldout_final_recall"]); self.assertEqual(bad["true_at_rank1"], 0.)
        self.assertTrue(good["within_budget"] and bad["within_budget"]); self.assertLessEqual(bad["budget_used"], 1.)
        self.assertAlmostEqual(good["diff"], a["heldout"] - 1.)

    def test_compare_uses_first_five_draws_and_both_orders(self):
        seen = []

        def fake(python):
            def run(p, req):
                seen.extend(rep for rep, _, _ in req)
                return ({(t, rep): p.sim[rq["verify"]["score"]] for rep, _, rq in req for t in r2.TOOLS},
                        {t: {"all_scored": True, "max_similarity_error": 0.} for t in r2.TOOLS})
            return run
        old, r2.scorer = r2.scorer, fake
        try:
            o = r2.compare(self.p, 1, None)
        finally:
            r2.scorer = old
        self.assertEqual(seen, [0, 1, 2, 3, 4]); self.assertEqual(set(o["rank"]), set(r2.ORDERS)); self.assertEqual(set(o["global"]), set(r2.ORDERS))
        for g in ("rank", "global"):  # 같은 점수를 주면 도구와 유사도의 결과가 같다
            self.assertAlmostEqual(o[g]["splink"]["diff"], o[g]["tanimoto"]["diff"])
        w = self.p.w; rng = np.random.default_rng([1, 1])  # 보정 표본은 b_confirm과 같은 난수 순서
        first = rn.ahr_run(w, w.draw(rng, r2.N_CAL), r2.TARGET)
        self.assertEqual(sum(o["limits"].values()), round(o["certified_rate"] * r2.REPS)); self.assertIsNotNone(first)

    def test_same_as_adopted(self):
        o = {"global": {t: {"heldout_final_recall": .5, "diff": .1, "verify_calls": 10.} for t in r2.ORDERS},
             "e2e_select": {k: 1. for k in ("final", "heldout", "calibration", "execution")},
             "certified_rate": 1., "limits": {"5": 200}, "tool_reps": 5}
        old = {7: {"X": {"verify": o["global"], **{k: o[k] for k in ("e2e_select", "certified_rate", "limits", "tool_reps")}}}}
        self.assertEqual(r2.same_as_adopted(7, "X", o, old), [])
        o2 = {**o, "global": {**o["global"], "dedupe": {**o["global"]["dedupe"], "diff": .1001}}}
        self.assertEqual(r2.same_as_adopted(7, "X", o2, old), ["dedupe.diff"])


def fake_results(r1=.01, r2_=.1, r3=-.005, cert=1., err=0., budget=True, sd=.01, n=40):
    r = np.random.default_rng(0); out = []
    e = lambda v: float(v + r.normal(0, sd))
    for _ in range(n):
        c = lambda: {"certified_rate": cert,
                     "rank": {"splink": {"diff": e(r1), "within_budget": budget}, "dedupe": {"diff": e(r2_), "within_budget": True},
                              "tanimoto": {"diff": e(r3), "within_budget": True}},
                     "tool_info": {"splink": {"all_scored": True, "max_similarity_error": 0.},
                                   "dedupe": {"all_scored": True, "max_similarity_error": err}}}
        out.append({"main": {d: c() for d in an.AB}})
    return out


class Judgement(unittest.TestCase):
    G = {"G1": True, "G2": True, "G3": True}

    def j(self, gates=None, **kw):
        return an.judge(fake_results(**kw), PLAN, gates or self.G)

    def test_each_branch(self):
        S = lambda **kw: self.j(**kw)["supported"]
        self.assertTrue(all(S().values()))
        for h, kw in (("R1", dict(r1=-.03)), ("R1", dict(r1=-.0201)), ("R1", dict(r1=-.016)), ("R2", dict(r2_=-.05)), ("R3", dict(r3=-.025))):
            s = S(**kw); self.assertFalse(s[h], (h, kw)); self.assertEqual(sum(s.values()), 2)
        self.assertTrue(S(r1=-.005)["R1"])

    def test_gates_block_only_their_claims(self):
        every = {"R1", "R2", "R3"}
        for kw, blocked in ((dict(err=1e-3), {"R2"}), (dict(cert=.7), every), (dict(budget=False), every),
                            (dict(gates={**self.G, "G3": False}), {"R1", "R2"}), (dict(gates={**self.G, "G2": False}), every),
                            (dict(gates={**self.G, "G1": False}), every)):
            o = self.j(**kw); self.assertEqual(set(o["blocked"]), blocked)
            self.assertEqual({h for h, v in o["supported"].items() if not v}, blocked)

    def test_conclusions(self):
        C = lambda h, **kw: self.j(**kw)["conclusion"][h]
        self.assertIn("더 찾는다고는 쓰지 않는다", C("R1")); self.assertIn("더 찾는다고도 쓸 수 있다", C("R2"))
        self.assertIn("도구가 낫다", C("R1", r1=-.05)); self.assertIn("구간만", C("R1", r1=0., sd=.1))  # 평균은 범위 안이지만 구간이 넓어 판정이 안 되는 경우
        self.assertIn("조금 덜 찾는다", C("R3")); self.assertNotIn("조금 덜", C("R3", r3=.004))
        self.assertTrue(C("R3", r3=-.04).startswith("보증 때문에"))

    def test_holm_levels_and_missing_seed(self):
        o = self.j(); self.assertEqual(sorted(v["level"] for v in o["holm"].values()), [.05 / 3, .025, .05])
        r = fake_results(); r[5]["main"][an.AB[0]]["rank"]["dedupe"] = {}
        o = an.judge(r, PLAN, self.G); self.assertEqual(o["missing"], ["R2"]); self.assertFalse(o["supported"]["R2"])


if __name__ == "__main__":
    unittest.main()
