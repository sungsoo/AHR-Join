"""확인 실험 코드의 단위 검사. 인공 자료만 쓴다."""
import copy
import sys
import tomllib
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analyze_c1_confirm as an  # noqa: E402
import run_c1_confirm as rn  # noqa: E402
from confirm_policies import COARSE, FINE, FLOOR, cp_table, select_bargain, select_cp, slack_target  # noqa: E402

PLAN = tomllib.loads((HERE.parent / "plan.toml").read_text(encoding="utf-8"))


def fake_profile(n_exact, n_true, n_none, seed=0):
    r = np.random.default_rng(seed); n = n_exact + n_true + n_none
    ex = np.arange(n) < n_exact; pos = np.arange(n) < n_exact + n_true
    truth = np.where(ex | ~pos, np.nan, r.uniform(.12, .98, n))
    scores, rank, scan = [], [], []
    for i in range(n):
        o = np.sort(r.uniform(.05, .5, 6))[::-1]
        if ex[i]:
            scores.append(np.array([])); rank.append(-1); scan.append(0); continue
        s = o if np.isnan(truth[i]) else np.sort(np.append(o, truth[i]))[::-1]
        k = -1 if np.isnan(truth[i]) else int(np.flatnonzero(s == truth[i])[0])
        scores.append(s[s >= FLOOR]); rank.append(k); scan.append(k + 1 if k >= 0 else int((s >= FLOOR).sum()))
    return dict(exact=ex, exact_ok=ex.copy(), positive=pos, truth=truth, rank=np.array(rank), scan_calls=np.array(scan),
                conn_calls=np.zeros(n, int), scores=scores, keys=[str(i) for i in range(n)])


class Policies(unittest.TestCase):
    def test_grids(self):
        self.assertEqual((len(FINE), FINE[0], FINE[-1]), (89, .99, .11))
        self.assertTrue(min(FINE) > FLOOR and min(COARSE) > FLOOR)

    def test_cp_values(self):
        self.assertAlmostEqual(cp_table(59, .95)[59], .05 ** (1 / 59))
        self.assertLess(cp_table(58, .95)[58], .95); self.assertGreater(cp_table(59, .95)[59], .95)
        self.assertGreater(cp_table(100, .95)[99], .95); self.assertLess(cp_table(100, .95)[98], .95)

    def test_slack_targets_match_plan(self):
        self.assertEqual([round(slack_target(e, 430), 3) for e in (0, 250, 1000, 2250)], [.95, .921, .834, .688])

    def test_slack_target_keeps_overall_recall(self):
        for e, t, none in ((250, 250, 180), (2250, 250, 180), (10, 40, 0)):
            self.assertGreaterEqual((e + slack_target(e, t + none) * t) / (e + t), .95 - 1e-12)

    def test_selection_and_refusal(self):
        s = np.r_[np.full(99, .6), .12]
        self.assertEqual(select_cp(s, FINE, .95), .6)
        self.assertIsNone(select_cp(np.full(40, .9), FINE, .95))       # 표본 부족이면 거부
        self.assertIsNone(select_cp(np.r_[np.full(90, .9), np.full(10, .10)], FINE, .95))
        self.assertEqual(select_cp(np.r_[np.full(90, .9), np.full(10, .3)], FINE, .80), .9)

    def test_all_scope_equals_padding_with_ones(self):
        s = np.random.default_rng(1).uniform(.1, 1, 100)
        for proc in ("fixed_sequence", "bonferroni"):
            self.assertEqual(select_cp(s, COARSE, .8, procedure=proc, exact=150),
                             select_cp(np.r_[s, np.ones(150)], COARSE, .8, procedure=proc))

    def test_bargain_matches_scalar_formula(self):
        r = np.random.default_rng(3); x = (r.random(80) < .9).astype(float); m, d = .7, .05
        for variant in ("paper", "official"):
            logk, best, sm, sv, var = 0., -9e9, 0., 0., .25
            for i, v in enumerate(x, 1):
                den = i * np.log(i + 1) if variant == "paper" else len(x)
                lam = min(np.sqrt(2 * np.log(2 / d) / (den * var)), .75 / m)
                logk += np.log(1 + lam * (v - m)); best = max(best, logk)
                sm += v; mu = (.5 + sm) / (i + 1); sv += (v - mu) ** 2; var = (.25 + sv) / (i + 1)
            from confirm_policies import betting_passes
            self.assertEqual(bool(betting_passes(x[:, None], m, d, variant)[0]), bool(best >= np.log(1 / d)))

    def test_false_certification_rate(self):
        """경계 바로 아래의 재현율을 인증하는 비율이 .05 이하(모의실험 오차 허용)."""
        r = np.random.default_rng(7); reps = 3000
        bad = {"cp": 0, "bargain": 0}
        for _ in range(reps):
            s = np.where(r.random(100) < .949, .5, .2)             # t > .2의 참 재현율은 .949
            bad["cp"] += (select_cp(s, FINE, .95) or 0) > .2
            bad["bargain"] += (select_bargain(s, FINE, .95) or 0) > .2
        for k, v in bad.items():
            self.assertLessEqual(v / reps, .05 + 3 * np.sqrt(.05 * .95 / reps), k)


class Runner(unittest.TestCase):
    def setUp(self):
        self.w = rn.Workload(fake_profile(500, 200, 100))

    def test_draw_stops_at_n_true(self):
        d = self.w.draw(np.random.default_rng(0), 100)
        self.assertEqual(int(self.w.has[d].sum()), 100); self.assertTrue(self.w.has[d[-1]])
        self.assertEqual(len(set(d)), len(d))

    def test_measure_by_hand(self):
        d = self.w.draw(np.random.default_rng(0), 50); m = self.w.measure(.4, d)
        calls = hit = surv = 0; rest = set(range(self.w.n_res)) - set(d.tolist())
        for i in range(self.w.n_res):
            c = self.w.scores[i][self.w.scores[i] >= .4][:3]; t = self.w.truth[i]
            f = next((k + 1 for k, v in enumerate(c) if v == t), 0)
            surv += bool(t >= .4); hit += f > 0
            calls += (f or len(c)) if i in rest else 0
        self.assertAlmostEqual(m["residual_recall"], surv / 200)
        self.assertAlmostEqual(m["overall_recall"], (500 + surv) / 700)
        self.assertAlmostEqual(m["final_recall"], (500 + hit) / 700)
        self.assertEqual(m["execution_calls"], calls)

    def test_no_exact_means_same_threshold(self):
        w = rn.Workload(fake_profile(0, 250, 180))
        for g in (FINE, COARSE):
            self.assertEqual(rn.main_methods(w, w, np.random.default_rng(1), 100, g, 30, True)["_same_threshold_rate"], 1.0)

    def test_factorial_runs_all_four(self):
        out = rn.factorial(rn.Workload(fake_profile(250, 250, 180)), np.random.default_rng(1), 10)
        self.assertEqual(set(out), {"all_bonferroni", "all_fixed", "res_bonferroni", "res_fixed"})

    def test_lock_matches(self):
        self.assertEqual(rn.verify_lock()[0], PLAN)
        self.assertFalse(set(rn.PILOT_SEEDS) & set(PLAN["seeds"]["values"]))


def fake_results(d1=(.10, .10), slack=.85, inc=.10, cost=.2, dq=0., cert=1., shift=.1, bad=0.):
    r = np.random.default_rng(5); per = []
    for sd in PLAN["seeds"]["values"]:
        e = lambda s=.004: float(r.normal(0, s))
        main = {}
        for ds, d in {"A_top20": d1[0], "B_rank21_60": d1[1], "A_pi50": .02, "A_pi90": .02 + inc, "A_pi00": 0}.items():
            main[f"{ds}/fine"] = {
                "ahr_residual": dict(certified_rate=cert, certified_residual_below=bad, cost_ratio=cost + e(), residual_recall=.98),
                "slack_bas": dict(certified_overall_below=0., residual_recall=slack + e()),
                "_pairs": {"slack_bas": {"diff": d + e()}, "bargain_residual": {"diff": dq + e()}}, "_same_threshold_rate": 1.0}
        per.append({"seed": sd, "main": main, "shift": {"A_to_B/fine": {"_pairs": {"slack_bas": {"diff": shift}}}}})
    return per


class Judgement(unittest.TestCase):
    """PLAN_KO.md 7절의 각 줄이 그 조건에서만 나오는지 본다."""

    def first(self, **k):
        return an.judge(fake_results(**k), PLAN)["conclusion"]

    def test_each_row(self):
        self.assertIn("유지", self.first(dq=.1)[0]); self.assertNotIn("쓰지 않는다", self.first(dq=.1)[0])
        self.assertIn("쓰지 않는다", self.first(inc=.01)[0])
        self.assertIn("절반 이하인 조건", self.first(cost=.7)[0])
        self.assertIn("A_top20", self.first(d1=(.10, .01))[0])
        self.assertIn("이동 조건", self.first(d1=(.01, .01))[0])
        self.assertIn("C1을 빼고", self.first(d1=(.01, .01), shift=.01)[0])
        self.assertIn("C1을 빼고", self.first(slack=.97, shift=.01)[0])
        self.assertIn("G4", self.first(cert=.5)[0]); self.assertIn("G1", self.first(bad=.2)[0])
        self.assertEqual(len(self.first(dq=0.)), 2); self.assertEqual(len(self.first(dq=.1)), 1)

    def test_missing_is_not_supported(self):
        per = copy.deepcopy(fake_results()); per[0]["main"]["A_top20/fine"]["_pairs"]["slack_bas"]["diff"] = None
        self.assertFalse(an.judge(per, PLAN)["supported"]["H1"])

    def test_holm(self):
        h = an.holm_levels({"a": .012, "b": .02, "c": .03, "d": .001}, .05)
        self.assertEqual([h[k]["rejected"] for k in "dabc"], [True, True, True, True])
        self.assertFalse(an.holm_levels({"a": .03, "b": .04}, .05)["b"]["rejected"])


if __name__ == "__main__":
    unittest.main(verbosity=1)
