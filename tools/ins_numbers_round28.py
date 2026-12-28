"""Numbers and tables asked for by the reviews of round 28: the dense variant of BARGAIN, partners below the floor, the price of the further key, one cut with an oracle that errs. Called by make_ins_numbers.build(); reads only result files."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ins_numbers_round25 import KEYS, PAIRS, SCORES, WORD

C_, M_, P_, S_, Z_, D_, E_, F_ = "q_confirm/cuts.json", "q_confirm/more.json", "y_confirm/policies.json", "y_confirm/supg.json", "z_confirm/methods.json", "z_confirm/dense.json", "q_confirm/errors.json", "y_confirm/profiles.npz"
ONE, OWN = "cut, mixed", "BARGAIN, residual, own"


def add_all(R, o, T, load, dec, pct, intc):
    by = lambda f: {(z["workload"], z["key"], z["score"]): z for z in load(R, f)["rows"]}; C, M, P, Z, D = by(C_), by(M_), by(P_), by(Z_), by(D_); ks = [k for k in M if M[k]["status"] == "sampled"]; one = lambda k: M[k]["rows"][ONE]["calls"]; bare = lambda x, n=0: pct(x, n).replace(r"\%", "")
    # ---- Proposition 3: the comparisons with few runs
    g = [(abs(v["threshold_low"] - v["predicted_low"]), v["runs"]) for z in Z.values() if z["status"] == "sampled" for n, v in z["rows"].items() if n in ("exact test, overall, own", "exact test, overall, triple")]; few = [x for x, r in g if r < 200]
    o.add("ZDiffFew", dec.up(max(few)), Z_); o.add("ZDiffFewCount", WORD[len(few)], Z_); o.add("ZDiffManyCount", str(len(g) - len(few)), Z_); assert abs(max(x for x, r in g if r == 200) - load(R, "z_confirm/judgement.json")["H1"]["largest"]) < 1e-12
    # ---- BARGAIN on the residual again in experiment 16, SUPG on the residual again in experiment 15
    b = sorted(((C[k]["rows"]["BARGAIN, score, x1"]["low"], C[k]["rows"]["BARGAIN, score, x1"]["runs"], k) for k in ks), reverse=True); o.add("RBarWorst", pct(b[0][0], 1), C_); o.add("RBarCount", str(round(b[0][0] * b[0][1])), C_); o.add("RBarRuns", str(b[0][1]), C_); o.add("RBarNext", pct(b[1][0]), C_); o.add("RBarThird", pct(b[2][0], 1), C_); assert b[0][2] == ("DBLP-Scholar", "rare", "neural") and b[1][0] <= .05
    a = [(v["low"] * v["runs"], v["runs"]) for k in ks for n, v in C[k]["rows"].items() if n.startswith("BARGAIN")]; o.add("RBarAllShort", intc(sum(x for x, _ in a)), C_); o.add("RBarAllRuns", intc(sum(n for _, n in a)), C_)
    s = [Z[k]["rows"]["SUPG, similarity, public code, residual, own"]["low"] for k in ks]; o.add("RSupgAgain", pct.up(max(s)), Z_); assert sum(x > .05 for x in s) == 0
    # ---- where the saving over BARGAIN comes from
    e = [one(k) / Z[k]["rows"]["exact test, residual, own"]["calls"] for k in ks]; o.add("RExactRatio", dec(np.median(e), 2), Z_); o.add("RExactCheaper", str(sum(x < 1 for x in e)), Z_)
    X1 = "BARGAIN, score, x1"; rest = [k for k in ks if C[k]["rows"][X1]["all_pairs"] <= .5]; o.add("RBarEvery", str(len(ks) - len(rest)), C_); o.add("RBarRest", str(len(rest)), C_); v = [one(k) / C[k]["rows"][X1]["calls"] for k in rest]; o.add("RBarRestRatio", dec(np.median(v), 2), C_); o.add("RBarRestCheaper", str(sum(x < 1 for x in v)), C_)
    # ---- BARGAIN with beta = .02
    d = lambda k, w="residual": D[k]["rows"][w]; c = [d(k)["calls"] / D[k]["scan"] for k in ks]; safe = [k for k in ks if d(k)["low"] <= .05]
    o.add("RDenseUnsafe", str(len(ks) - len(safe)), D_); o.add("RDenseMedian", dec(np.median(c), 2), D_); o.add("RDenseBoth", WORD[sum(one(k) > d(k)["calls"] for k in safe)] if sum(one(k) > d(k)["calls"] for k in safe) in WORD else str(sum(one(k) > d(k)["calls"] for k in safe)), D_); o.add("RDenseInside", pct.up(max(d(k, "overall")["short_in_region"] for k in ks), 1), D_); o.add("RDenseInsideRes", pct.up(max(d(k)["short_in_region"] for k in ks), 1), D_)
    o.add("RDenseOver", str(sum(d(k, "overall")["low"] > .05 for k in ks)), D_); o.add("RDenseShare", dec(min(d(k)["partners_in_region"] for k in ks), 2), D_); o.add("RDenseOverMiss", str(sum(d(k, "overall")["overall_missed"] > .05 for k in ks)), D_)
    for w, lab, after in (("residual", "BARGAIN, residual, $\\beta=.02$", "BARGAIN, residual"), ("overall", "BARGAIN, whole result, $\\beta=.02$", "BARGAIN, whole result")):
        q = [d(k, w) for k in ks]; r = [x["calls"] / D[k]["scan"] for x, k in zip(q, ks)]; y = [x["calls"] / P[k]["policies"]["residual0.95"]["calls"] for x, k in zip(q, ks)]
        i = next(i for i, x in enumerate(T["tab_policies"]) if x.startswith(after + " &")); T["tab_policies"].insert(i + 1, f"{lab} & {sum(x['low'] > .05 for x in q)} & {pct.up(max(x['low'] for x in q), 1).replace('.0', '')} & {dec(min(x['p05'] for x in q))} & 0 & {dec(np.median(r), 2)} & {dec(max(r), 2)} & {dec(np.median(y), 2)}" + r" \\")
    # ---- partners below the floor
    every = {k: M[k]["rows"][ONE]["recall"] * P[k]["partners"] / (P[k]["partners"] + P[k]["below_z0"]) for k in ks}; low = {k: P[k]["below_z0"] / (P[k]["partners"] + P[k]["below_z0"]) for k in ks}
    close = sorted(x for x in every.values() if x < .95)[-1]; o.add("RFloorClose", dec(close, 4), M_); o.add("RFloorClosePrint", dec(close), M_); assert dec(close) == ".950" and every["DBLP-Scholar", "rare", "learned"] == close; o.add("RFloorCases", WORD[sum(x < .95 for x in every.values())], M_); o.add("RFloorLowest", dec(min(every.values())), M_); o.add("RFloorShare", pct(max(low.values())), P_); o.add("RFloorImpossible", WORD[sum(x > .05 for x in low.values())], P_)
    # ---- what the further key costs and brings
    calls = lambda q: one(q) if q in ks else M[q]["scan"]; W = np.load(Path(R) / F_); gone = lambda q: int((W[f"{q[0]}|{q[1]}|exact"].astype(bool) & ~W[f"{q[0]}|{q[1]}|right"].astype(bool) & W[f"{q[0]}|{q[1]}|positive"].astype(bool)).sum())      # partners lost to a wrong link of a strict key
    rec = lambda q: (P[q]["right"] + (M[q]["rows"][ONE]["recall"] if q in ks else 1.) * P[q]["partners"]) / (P[q]["right"] + P[q]["partners"] + P[q]["below_z0"] + gone(q))
    o.add("RKeyGone", WORD[max(gone((c, "rare", "tfidf")) for _, c, _ in PAIRS)], F_); pairs = [(c, s[0]) for _, c, _ in PAIRS for s in SCORES]; ratio = {(c, s): calls((c, "rare", s)) / calls((c, "name", s)) for c, s in pairs}; ds = [v for (c, _), v in ratio.items() if c == "DBLP-Scholar"]
    o.add("RKeyDearer", str(sum(v > 1 for v in ratio.values())), M_); o.add("RKeyAll", str(len(ratio)), M_); o.add("RKeyDsMin", f"{min(ds):.1f}", M_); o.add("RKeyDsMax", f"{max(ds):.1f}", M_)
    asked = lambda c: int(W[f"{c}|rare|asked"].sum()); right = lambda c, k: int((W[f"{c}|{k}|exact"] & W[f"{c}|{k}|right"]).sum())
    o.add("RKeyDsAsked", intc(asked("DBLP-Scholar")), F_); o.add("RKeyDsLinks", intc(int(W["DBLP-Scholar|rare|exact"].sum() - W["DBLP-Scholar|name|exact"].sum())), F_); o.add("RKeyDsFirst", intc(int(W["DBLP-Scholar|name|exact"].sum())), F_); o.add("RKeyDsTotal", intc(int(W["DBLP-Scholar|rare|exact"].sum())), F_)
    for K, k in (("First", "name"), ("Rare", "rare")):
        o.add(f"RKeyDsRecall{K}", dec(rec(("DBLP-Scholar", k, "tfidf"))), M_); o.add(f"RKeyDsCalls{K}", intc(calls(("DBLP-Scholar", k, "tfidf"))), M_)
    T["tab_two_keys"] = []
    for _, c, lab in PAIRS:
        for i, (s, _, sn) in enumerate(SCORES):
            a, b = (c, "name", s), (c, "rare", s); T["tab_two_keys"].append(f"{lab if i == 0 else ''} & {sn} & {dec(P[a]['pi'], 2)} & {dec(P[b]['pi'], 2)} & {intc(asked(c)) if i == 0 else ''} & {intc(calls(a))} & {intc(calls(b))}{'' if b in ks else '$^*$'} & {ratio[c, s]:.2f} & {dec(rec(a))} & {dec(rec(b))}" + r" \\")
        T["tab_two_keys"].append(r"\addlinespace")
    T["tab_two_keys"].pop()
    T["tab_outside"] = []
    for _, c, lab in PAIRS:
        T["tab_outside"].append(rf"\multicolumn{{12}}{{@{{}}l}}{{{lab}}} \\")
        for k, _, kn in KEYS:
            for s, _, sn in SCORES:
                q = (c, k, s)
                if q in ks:
                    v, w = d(q), d(q, "overall"); T["tab_outside"].append(f"{kn} & {sn} & {intc(P[q]['partners'])} & {intc(P[q]['below_z0'])} & {dec(every[q])} & {dec(cost := one(q) / M[q]['scan'], 2)} & {dec(v['partners_in_region'], 2)} & {bare(v['short_in_region'], 1)} & {bare(v['low'], 1)} & {dec(v['recall'])} & {dec(v['calls'] / D[q]['scan'], 2)} & {bare(w['low'], 1)}" + r" \\")
        T["tab_outside"].append(r"\addlinespace")
    T["tab_outside"].pop()
    # ---- one cut with an oracle that errs
    E = {(r["workload"], r["key"]): r for r in load(R, E_)["rows"] if r["status"] == "sampled"}; get = lambda c, k, rule, fp, fn: next(q for q in E[c, k]["rows"] if (q["rule"], q["fp"], q["fn"]) == (rule, fp, fn))
    v = [get(*k, "cut", 0, .05) for k in E]; o.add("RErrNoLowMin", pct(min(q["low"] for q in v)), E_); o.add("RErrNoLowMax", pct(max(q["low"] for q in v)), E_); o.add("RErrNoRecMin", dec(min(q["recall"] for q in v)), E_); o.add("RErrNoRecMax", dec(max(q["recall"] for q in v)), E_)
    o.add("RErrTwoMax", pct.up(max(get(*k, "cut", 0, .02)["low"] for k in E)), E_); o.add("RErrOneMax", pct.up(max(get(*k, "cut", 0, .01)["low"] for k in E)), E_)
    assert all(x["wrong"] / (1 - x["wrong"]) * x["recall"] <= 1.02 * x["fp"] * r["scan"] / r["partners"] for r in E.values() for x in r["rows"] if x["fp"] and not x["fn"] and x["certified"])      # wrong links per partner stay below pQ/N in every row (2% for the simulation)
    q = get("DBLP-Scholar", "rare", "cut", .001, 0); n = get("DBLP-Scholar", "rare", "cut", 0, 0); sc = E["DBLP-Scholar", "rare"]["scan"]; o.add("RErrYesWrong", pct(q["wrong"]), E_); o.add("RErrYesCost", dec(q["calls"] / sc, 2), E_); o.add("RErrYesBase", dec(n["calls"] / sc, 2), E_); o.add("RErrYesList", pct(get("DBLP-Scholar", "rare", "list", .001, 0)["certified"]), E_)
    q = get("DBLP-Scholar", "rare", "cut", .0001, 0); o.add("RErrPerScan", intc((sc - asked("DBLP-Scholar")) / E["DBLP-Scholar", "rare"]["partners"]), E_); o.add("RErrPer", intc(sc / E["DBLP-Scholar", "rare"]["partners"]).replace(",", "{,}"), E_); y = get("Abt-Buy", "rare", "cut", .01, 0); o.add("RErrYesLow", pct(y["low"]), E_); o.add("RErrYesLowList", pct(get("Abt-Buy", "rare", "list", .01, 0)["low"]), E_); o.add("RErrOneCount", WORD[sum(get(*k, "cut", 0, .01)["low"] > .05 for k in E)], E_); o.add("RErrCases", WORD[len(E)], E_); o.add("RErrTinyWrong", pct(q["wrong"]), E_); o.add("RErrTinyCost", dec(q["calls"] / sc, 2), E_)
    rates = [(0, 0), (1e-4, 0), (1e-3, 0), (1e-2, 0), (0, .01), (0, .02), (0, .05), (1e-3, .01)]; T["tab_cut_errors"] = []
    for _, c, lab in PAIRS:
        for k, _, kn in KEYS:
            if (c, k) in E:
                T["tab_cut_errors"].append(rf"\multicolumn{{11}}{{@{{}}l}}{{{lab}, {kn} key, {intc(E[c, k]['partners'])} partners, {E[c, k]['mean_list']:.0f} candidates per query, {intc(E[c, k]['scan'] / E[c, k]['partners'])} per partner}} \\")
                for fp, fn in rates:
                    a, b = get(c, k, "cut", fp, fn), get(c, k, "list", fp, fn); f = lambda q: f"{bare(q['certified'])} & {dec(q['recall'])} & {bare(q['low'], 1)} & {bare(q['wrong'], 1)} & {dec(q['calls'] / E[c, k]['scan'], 2)}" if q["certified"] else "0 & -- & -- & -- & --"
                    T["tab_cut_errors"].append(f"{100 * fp:g} / {100 * fn:g} & {f(a)} & {f(b)}" + r" \\")
                T["tab_cut_errors"].append(r"\addlinespace")
    T["tab_cut_errors"].pop()
    for N, n in (("Eight", "overall0.98"), ("Nine", "overall0.99")):
        o.add(f"RPriced{N}", str(sum(P[k]["policies"][n]["certified"] > 0 for k in ks)), P_)
    # ---- checks
    e = load(R, "q_confirm/engine_check.json"); assert e["all_match"]; o.add("RCutChecks", WORD.get(len(e["runs"]), str(len(e["runs"]))) if isinstance(WORD, dict) else WORD[len(e["runs"])], "q_confirm/engine_check.json"); s = load(R, "z_confirm/supg_check.json"); assert s["samples"] == s["same"]; o.add("RSupgChecks", intc(s["samples"]), "z_confirm/supg_check.json"); o.add("RSupgInformative", str(s["samples"] - sum(r["selects_all"] for r in s["rows"])), "z_confirm/supg_check.json")
