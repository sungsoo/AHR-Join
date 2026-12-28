"""Numbers and tables of experiment 15 (Proposition 3, BARGAIN, a perfect score, a fixed label budget). Called by make_ins_numbers.build(); reads only result files."""
from __future__ import annotations

import math

import numpy as np
from scipy.stats import binom

from ins_numbers_round25 import KEYS, PAIRS, SCORES, WORD

M_, V_, P_ = "z_confirm/methods.json", "z_confirm/judgement.json", "y_confirm/policies.json"
SUPG, BAR, ALL = "SUPG, similarity, public code, {}, {}", "BARGAIN, {}, {}", (*SCORES, ("perfect", "Per", "perfect"))


def tolerated(m):
    c = -1
    while binom.cdf(c + 1, m, .05) <= .05:
        c += 1
    return c


def hypotheses(R, load, dec, pct):
    J = load(R, V_); f = [x for v in J["H3"]["low"].values() for x in v]; r = J["H5"]["rise"].values(); c = J["H6"]["ratio"].values()
    text = {"H1": ("Proposition 3 gives the share of runs in which the threshold of the exact test, overall target, falls short on the residual: mean difference at most .04, largest at most .12 where there are 200 runs", f"mean {dec(J['H1']['mean'])}, of {J['H1']['comparisons']} comparisons, largest {dec.up(J['H1']['largest'])} in those with 200 runs"),
            "H2": ("BARGAIN with an overall target falls short on the residual in more than half of the runs, in at least two thirds of the cases with $\\pi\\ge.6$", f"{len(J['H2']['short_in_more_than_half'])} of {J['H2']['cases']}"),
            "H3": ("With a perfect score, SUPG and BARGAIN with an overall target each fall short in more than half of the runs in every setting with $\\pi\\ge.6$", f"{sum(x > .5 for x in f)} of {len(f)}, {pct(min(f))} to {pct(max(f))}"),
            "H4": ("Aimed at the residual, BARGAIN and SUPG fall short in at most 10\\% of the runs in every case", f"{J['H4']['cases']} cases, at most {pct.up(J['H4']['largest'])}"),
            "H5": ("With one label budget for both keys, the further key raises the share of short runs of SUPG by at least 20 points in at least 6 of 10 combinations", f"{sum(x >= .20 for x in r)} of {len(r)}"),
            "H6": ("\\sys needs fewer calls than BARGAIN on the residual in at least two thirds of the cases", f"{sum(x > 1 for x in c)} of {len(c)}")}
    return [f"15 & {h} & {t} & {x} & {'supported' if J[h]['supported'] else 'not supported'}" + r" \\" for h, (t, x) in text.items()], sum(not J[h]["supported"] for h in text), len(text)


def add_all(R, o, T, load, dec, pct, intc):
    Z = {(z["workload"], z["key"], z["score"]): z for z in load(R, M_)["rows"]}; J = load(R, V_); P = {(z["workload"], z["key"], z["score"]): z for z in load(R, P_)["rows"]}; ks = [k for k in Z if Z[k]["status"] == "sampled"]; real = [k for k in ks if k[2] != "perfect"]
    g = lambda k, name, f="low": Z[k]["rows"][name][f]; bare = lambda x: pct(x).replace(r"\%", ""); span = lambda v, f=bare, d="--": f(min(v)) if f(min(v)) == f(max(v)) else f"{f(min(v))}{d}{f(max(v))}"
    for m, X in ((59, "Small"), (200, "Mid")):                                      # the formula itself, for large T
        for pi, Y in ((.4, "Weak"), (.85, "Strong")):
            o.add(f"ZForm{X}{Y}", dec(float(binom.cdf(tolerated(m), m, .05 * (1 - pi))), 2), "Proposition 3")
    o.add("ZDiffMean", dec(J["H1"]["mean"]), V_); o.add("ZDiffMax", dec.up(J["H1"]["largest"]), V_); o.add("ZComparisons", str(J["H1"]["comparisons"]), V_); o.add("ZCases", str(len(real)), M_)
    strong = [k for k in real if Z[k]["pi"] >= .60]; o.add("ZStrong", str(len(strong)), M_); o.add("ZStrongBar", str(len(J["H2"]["short_in_more_than_half"])), V_)
    for X, name in (("BarOver", BAR.format("overall", "own")), ("BarRes", BAR.format("residual", "own")), ("SupgOver", SUPG.format("overall", "own")), ("SupgRes", SUPG.format("residual", "own")), ("BarTriple", BAR.format("overall", "triple")), ("RankOver", "SUPG, rank, formulas, overall, own"),
                    ("RankRes", "SUPG, rank, formulas, residual, own"), ("RankCode", "SUPG, rank, public code, overall, own"), ("FormHalf", "SUPG, similarity, formulas, residual, half"), ("FormRes", "SUPG, similarity, formulas, residual, own"), ("CodeHalf", SUPG.format("residual", "half"))):
        v = [g(k, name) for k in real]; c = [g(k, name, "calls") / P[k]["policies"]["residual0.95"]["calls"] for k in real]; s = [g(k, name, "calls") / Z[k]["scan"] for k in real]
        o.add(f"Z{X}Unsafe", str(sum(x > .05 for x in v)), M_); o.add(f"Z{X}Worst", pct.up(max(v), 1).replace(".0", ""), M_); o.add(f"Z{X}Versus", dec(np.median(c), 2), M_); o.add(f"Z{X}Scan", dec(np.median(s), 2), M_); o.add(f"Z{X}Cheaper", str(sum(x < 1 for x in c)), M_)
    o.add("ZOverallMissed", pct(max(g(k, n, "overall_missed") for k in ks for n in (BAR.format("overall", "own"), SUPG.format("overall", "own"))), 1), M_)
    r = [q for q in J["H5"]["rise"].values()]; o.add("ZRiseMin", f"{100 * min(r):.0f}", V_); o.add("ZRiseMax", f"{100 * max(r):.0f}", V_); o.add("ZRiseCount", WORD[sum(x >= .20 for x in r)], V_)
    c = list(J["H6"]["ratio"].values()); o.add("ZBarMore", str(sum(x > 1 for x in c)), V_)
    y = load(R, "y_confirm/supg.json")["rows"]; y = {(z["workload"], z["key"], z["score"]): z for z in y}; a = lambda k, n, f: P[k]["policies"][n].get(f)
    o.add("ZStrongAhr", dec(np.median([a(k, "residual0.95", "calls") / P[k]["scan"] for k in strong]), 2), P_); o.add("ZStrongTriple", str(sum(a(k, "overall0.95, sample x3", "low") > .05 for k in strong)), P_)
    o.add("ZStrongOver", str(sum(a(k, "overall0.95", "low") > .05 for k in strong)), P_); o.add("ZStrongSupg", str(sum(y[k]["overall, public code"]["low"] > .05 for k in strong)), "y_confirm/supg.json")
    # ---- main table: the target against the method
    T["tab_methods"] = []
    for N, c, lab in PAIRS:
        for k, K, kn in KEYS:
            h = [(c, k, s[0]) for s in SCORES if (c, k, s[0]) in ks]; f = (c, k, "perfect")
            if not h:
                continue
            col = lambda goal, name, keys=h: span([g(q, name.format(goal, "own")) for q in keys]); pi = float(np.mean([Z[q]["pi"] for q in h])); m = [g(q, BAR.format("overall", "own"), "sampled_partners") for q in h]; pr = [g(q, "exact test, overall, own", "predicted_low") for q in h]
            T["tab_methods"].append(f"{lab if k == 'name' else ''} & {kn} & {dec(pi, 2)} & {span(m, lambda x: intc(round(x)))} & {span(pr)} & {col('overall', BAR)} & {col('overall', SUPG)} & {bare(g(f, BAR.format('overall', 'own')))} & {bare(g(f, SUPG.format('overall', 'own')))} & {col('residual', BAR)} & {col('residual', SUPG)} & "
                                    + span([P[q]["policies"]["residual0.95"]["low"] for q in h]) + r" \\")
            for X, name in (("Bar", BAR), ("Supg", SUPG)):
                o.add(f"Z{N}{K}{X}Low", span([g(q, name.format("overall", "own")) for q in h], pct, " to "), M_); o.add(f"Z{N}{K}{X}Perfect", pct(g(f, name.format("overall", "own"))), M_); o.add(f"Z{N}{K}{X}PerfectRes", dec(g(f, name.format("overall", "own"), "recall")), M_); o.add(f"Z{N}{K}{X}PerfectAll", dec(g(f, name.format("overall", "own"), "overall")), M_)
                o.add(f"Z{N}{K}{X}Fixed", span([g(q, SUPG.format("overall", "fixed")) for q in h], pct, " to "), M_)
            for X, name in (("RankLow", "SUPG, rank, formulas, overall, own"), ("RankCodeLow", "SUPG, rank, public code, overall, own"), ("BarTripleLow", BAR.format("overall", "triple"))):
                o.add(f"Z{N}{K}{X}", span([g(q, name) for q in h], pct, " to "), M_)
            o.add(f"Z{N}{K}RankAll", span([g(q, "SUPG, rank, formulas, overall, own", "overall") for q in h], dec, " to "), M_); q = [g(z, "SUPG, rank, formulas, overall, own", "calls") / g(z, SUPG.format("overall", "own"), "calls") for z in h]; o.add(f"Z{N}{K}RankMore", span(q, lambda x: dec(x, 2), " to "), M_)
    # ---- supplement
    T["tab_z"] = []
    for N, c, lab in PAIRS:
        T["tab_z"].append(rf"\multicolumn{{17}}{{@{{}}l}}{{{lab}}} \\")
        for k, _, kn in KEYS:
            for s, _, sn in ALL:
                q = (c, k, s)
                if q not in ks:
                    if s == "jaccard":
                        T["tab_z"].append(rf"{kn} & all & \multicolumn{{15}}{{c}}{{complete scan: at most 100 partners}} \\")
                    continue
                cost = lambda name: dec(g(q, name, "calls") / Z[q]["scan"], 2); B = lambda goal, b: BAR.format(goal, b); rank = "SUPG, rank, formulas, {}, own"; ex = "exact test, overall, {}"
                T["tab_z"].append(f"{kn} & {sn.replace('embedding', 'embed.')} & {intc(round(g(q, B('overall', 'own'), 'sampled_partners')))} & {bare(g(q, ex.format('own'), 'predicted_low'))} & {bare(g(q, ex.format('own'), 'threshold_low'))} & {bare(g(q, ex.format('triple'), 'predicted_low'))} & {bare(g(q, ex.format('triple'), 'threshold_low'))} & "
                                  f"{bare(g(q, B('overall', 'own')))} & {cost(B('overall', 'own'))} & {bare(g(q, B('overall', 'triple')))} & {bare(g(q, SUPG.format('overall', 'fixed')))} & " + (f"{bare(g(q, rank.format('overall')))} & {cost(rank.format('overall'))}" if s != "perfect" else "-- & --")
                                  + f" & {bare(g(q, B('residual', 'own')))} & {cost(B('residual', 'own'))} & {bare(g(q, 'SUPG, similarity, formulas, residual, half'))} & {cost('SUPG, similarity, formulas, residual, half')}" + r" \\")
        T["tab_z"].append(r"\addlinespace")
    T["tab_z"].pop()
