"""REQ-10 확인 실험 코드의 단위 검사(인공 자료)."""
import copy
import sys
import tomllib
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "c1_confirm" / "code")]
import analyze_k_confirm as an  # noqa: E402
import run_k_confirm as rn  # noqa: E402
from confirm_policies import FINE, FLOOR, select_cp  # noqa: E402
from k_policies import LADDER, T0, select_k_bargain, select_k_cp, select_t_topk  # noqa: E402
from test_c1_confirm import fake_profile  # noqa: E402

PLAN = tomllib.loads((HERE.parent / "plan.toml").read_text(encoding="utf-8"))


class Policies(unittest.TestCase):
    def test_ladder_matches_plan(self):
        self.assertEqual((LADDER, T0), ((0, 50, 20, 10, 5, 3, 2, 1), .11)); self.assertGreater(T0, FLOOR)

    def test_select_k(self):
        s = np.full(100, .5)
        self.assertEqual(select_k_cp(s, np.full(100, 4), .95), 5)               # 5위(0부터 4)는 K=5에서 성공
        self.assertEqual(select_k_cp(s, np.r_[np.zeros(99, int), 60], .95), 1)  # 실패 1개까지 인증
        self.assertEqual(select_k_cp(s, np.r_[np.zeros(98, int), 60, 60], .95), 0)
        self.assertIsNone(select_k_cp(np.r_[s[:98], .105, .105], np.zeros(100, int), .95))
        self.assertIsNone(select_k_cp(s[:40], np.zeros(40, int), .95))

    def test_no_limit_equals_survival(self):
        r = np.random.default_rng(0)
        for _ in range(50):
            s = np.where(r.random(100) < .98, r.uniform(.2, 1, 100), .105)
            self.assertEqual(select_t_topk(s, r.integers(0, 90, 100), 0, .95), select_cp(s, FINE, .95))

    def test_false_certification(self):
        r = np.random.default_rng(2); reps = 3000; bad = np.zeros(2)
        for _ in range(reps):
            rank = np.where(r.random(100) < .949, 0, 4)                          # K=3의 참값은 .949
            for i, f in enumerate((select_k_cp, select_k_bargain)):
                k = f(np.full(100, .5), rank, .95); bad[i] += k in (1, 2, 3)
        self.assertLessEqual(bad.max() / reps, .05 + 3 * np.sqrt(.05 * .95 / reps))


class Runner(unittest.TestCase):
    def setUp(self):
        self.w = rn.KWorkload(fake_profile(500, 200, 100)); self.d = self.w.draw(np.random.default_rng(0), 50)

    def test_measure_by_hand(self):
        w = self.w; rest = set(range(w.n_res)) - set(self.d.tolist())
        for t, k in ((.4, 3), (.11, 1), (.11, 0), (.2, 5)):
            calls = hit = 0
            for i in range(w.n_res):
                c = w.scores[i][w.scores[i] >= t]; c = c if k == 0 else c[:k]
                f = next((j + 1 for j, v in enumerate(c) if v == w.truth[i]), 0)
                hit += f > 0; calls += (f or len(c)) if i in rest else 0
            m = w.measure_k(t, k, self.d)
            self.assertAlmostEqual(m["final_residual_recall"], hit / 200)
            self.assertAlmostEqual(m["overall_final_recall"], (500 + hit) / 700)
            self.assertEqual(m["execution_calls"], calls)

    def test_k3_equals_previous_runner(self):
        a, b = self.w.measure_k(.3, 3, self.d), self.w.measure(.3, self.d)
        for x, y in (("survival", "residual_recall"), ("overall_final_recall", "final_recall"),
                     ("execution_calls", "execution_calls"), ("cost_ratio", "cost_ratio"), ("precision", "precision")):
            self.assertAlmostEqual(a[x], b[y])

    def test_methods_structure_and_negative_control(self):
        o = rn.methods(self.w, self.w, np.random.default_rng(1), 100, 20, True)
        self.assertEqual(o["_same_threshold_no_limit"], 1.0)
        self.assertEqual(set(o["_pairs"]), set(o) - {"e2e_select", "_pairs", "_slack_goal", "_same_threshold_no_limit"})
        self.assertEqual(sum(o["e2e_select"]["limits"].values()), round(20 * o["e2e_select"]["certified_rate"]))
        self.assertEqual(o["survival_fixed/3"], o["survival_k3"])

    def test_paired_uses_only_jointly_certified(self):
        r = lambda f, c: {"final_residual_recall": f, "total_calls": c}
        p = rn.paired([r(.98, 110), None, r(.96, 100)], [r(.90, 100), r(.9, 1), None])
        self.assertAlmostEqual(p["diff"], .08); self.assertAlmostEqual(p["cost_increase"], .10)
        self.assertAlmostEqual(p["both_certified"], 1 / 3)


def fake_results(d1=.06, fin=.97, cost=.3, inc=.03, d4=.08, cert=1., below=0.):
    r = np.random.default_rng(0); out = []
    for _ in range(40):
        e = lambda v: float(v + r.normal(0, .003))
        cell = {"e2e_select": {"certified_final_below": below, "certified_rate": cert, "final_residual_recall": e(fin),
                               "cost_ratio": e(cost)}, "slack_e2e": {"certified_overall_below": 0.},
                "_same_threshold_no_limit": 1.,
                "_pairs": {"survival_k3": {"diff": e(d1), "cost_increase": e(inc)}, "slack_e2e": {"diff": e(d4)}}}
        out.append({"main": {k: copy.deepcopy(cell) for k in an.AB}})
    return out


class Judgement(unittest.TestCase):
    def j(self, engine=True, **kw):
        return an.judge(fake_results(**kw), PLAN, engine)

    def test_each_branch(self):
        S = lambda **kw: self.j(**kw)["supported"]
        self.assertEqual(S(), dict(H1=True, H2=True, H3=True, H4=True))
        self.assertFalse(S(d1=.015)["H1"]); self.assertFalse(S(fin=.945)["H1"]); self.assertFalse(S(cost=.55)["H2"])
        self.assertFalse(S(inc=.15)["H3"]); self.assertFalse(S(inc=.0999)["H3"]); self.assertFalse(S(d4=.03)["H4"])

    def test_conclusions(self):
        C = lambda **kw: self.j(**kw)["conclusion"][0]
        for key, kw in (("기본값으로 하고", {}), ("추가 비용을 앞에", dict(inc=.3)), ("절반 이하인 조건", dict(cost=.6)),
                        ("넣지 않는다", dict(d1=.01)), ("판정 보류", dict(cert=.5)), ("판정 보류", dict(below=.2)),
                        ("G5", dict(engine=False))):
            self.assertIn(key, C(**kw))

    def test_seed_that_always_refused_blocks_the_claim(self):
        r = fake_results(); r[3]["main"][an.A]["_pairs"]["survival_k3"]["diff"] = None
        o = an.judge(r, PLAN, True)
        self.assertEqual(o["missing"], ["H1"]); self.assertFalse(o["supported"]["H1"]); self.assertTrue(o["supported"]["H2"])


if __name__ == "__main__":
    unittest.main()
