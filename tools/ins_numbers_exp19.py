"""Experiment 19: one score keeps the lists of candidates short, another orders the pairs. Called by make_ins_numbers after ins_numbers_round38; reads only result files."""
from __future__ import annotations

import numpy as np
from scipy.stats import binom, hypergeom

from ins_numbers_round25 import SCORES, WORD

O_, J_, A_, E_, N_, RC, L_, B_, S_, F_, U_ = "o_confirm/orders.json", "o_confirm/judgement.json", "o_confirm/adaptive.json", "o_confirm/engine_check.json", "o_confirm/notes.json", "h_confirm/residual_costs.json", "l_confirm/models.json", "o_confirm/below.json", "o_confirm/same_candidates.json", "o_confirm/fewest.json", "o_confirm/raised.json"
ROWS = (("google_further", "Amazon-Google", "rare", "Amazon--G.", "further"), ("scholar_further", "DBLP-Scholar", "rare", "DBLP--Sch.", "further"), ("google_first", "Amazon-Google", "name", "Amazon--G.", "first"), ("scholar_free", "DBLP-Scholar", "free", "DBLP--Sch.", "free"), ("scholar_free_half", "DBLP-Scholar, second half", "free", "second half", "free"),
        ("scholar_first", "DBLP-Scholar", "name", "DBLP--Sch.", "first"), ("acm_first", "DBLP-ACM", "name", "DBLP--ACM", "first"), ("abt_further", "Abt-Buy", "rare", "Abt--Buy", "further"), ("abt_first", "Abt-Buy", "name", "Abt--Buy", "first")); TWO = "trigram"
ORDER = ("learned", "trigram", "trigram, score alone", "tfidf", "jaccard", "neural", "three strings"); PUB = [f"{m}, {g}" for g in ("overall", "residual") for m in ("SUPG", "BARGAIN-U", "BARGAIN-A")]


def hypotheses(R, load, dec, pct):
    J = load(R, J_); r2 = lambda x: dec(x, 2); span = lambda v, f: f(min(v)) if f(min(v)) == f(max(v)) else f"{f(min(v))} to {f(max(v))}"; q = J["H2"]["ratio to one score, ratio to the scan"].values(); a, c = J["H6"]["BARGAIN-A"], J["H6"]["one cut"]
    t = {"H1": ("One cut with the learned score for the candidates and trigrams for the order falls short in at most 5\\% of the runs in each of nine cases", f"at most {pct.up(max(J['H1']['short'].values()), 1)}"),
         "H2": ("Behind the free keys, on all queries and on the second half, it asks at most .6 of the questions of one cut with the learned score for both jobs and at most .3 of a scan", f"{span([x[0] for x in q], r2)}; {span([x[1] for x in q], r2)} of a scan"),
         "H3": ("It is cheaper than one cut with the learned score for both jobs in at least 5 of 7 other tasks", f"{sum(x < 1 for x in J['H3']['ratio'].values())} of 7 (ratios {span(J['H3']['ratio'].values(), r2)})"),
         "H4": ("On the second half trigrams order as well as Llama~3.1 8B: at most as many questions", f"{J['H4']['questions']:,.0f} against {J['H4']['order of the model']:,.0f}".replace(",", "{,}")),
         "H5": ("With the two scores and an overall target SUPG, BARGAIN-U and BARGAIN-A each fall short in more than half of the runs behind the free keys", span(J["H5"]["short"].values(), pct)),
         "H6": ("Aimed at the residual behind the free keys, BARGAIN-A asks fewer questions than one cut and falls short in at most 5\\% of the runs", f"{a[0]:,.0f} against {c:,.0f}; {pct(a[1])} short".replace(",", "{,}")),
         "H7": ("Aimed at the residual, BARGAIN-A falls short in more than 5\\% of the runs in at least 2 of 7 other tasks", f"{sum(x > .05 for x in J['H7']['short'].values())} of 7; at most {pct.up(max(J['H7']['short'].values()))}")}
    return [f"19 & {k} & {x} & {y} & {'supported' if J[k]['supported'] else 'not supported'}" + r" \\" for k, (x, y) in t.items()], sum(not J[k]["supported"] for k in t), len(t)


def add_all(R, o, T, load, dec, pct, intc):
    r2 = lambda x: dec(float(x), 2); num = lambda n: WORD[n] if n < len(WORD) else str(n); span = lambda v, f: f(min(v)) if f(min(v)) == f(max(v)) else f"{f(min(v))} to {f(max(v))}"; bare = lambda x, nd=0: pct(x, nd).replace(r"\%", ""); up = lambda x, nd=0: pct.up(x, nd).replace(r"\%", ""); small = lambda x: "$<$.01" if x < .005 else r2(x)
    D = {r["case"]: r for r in load(R, O_)["rows"]}; C = {(z["workload"], z["key"], z["score"]): z for z in load(R, RC)["rows"]}; sc = [s[0] for s in SCORES]; cut = lambda c, s=TWO: D[c]["one cut"][s]; pub = lambda c, m: D[c]["published"][m]; assert set(D) == {r[0] for r in ROWS} and not any(t in T for t in ("tab_two_below", "tab_same_candidates", "tab_candidates", "tab_two_orders", "tab_two_methods", "tab_two_adaptive", "tab_two_budgets"))
    # ---- the best single score of every case, from the runs of the tables before
    M = {(z["workload"], z["key"], z["score"]): z for z in load(R, "q_confirm/more.json")["rows"]}; H = {(z["workload"], z["score"]): z for z in load(R, "h_confirm/cuts.json")["rows"]}; m = "cut, mixed"; single, scan = {}, {}
    for c, w, k, *_ in ROWS:
        use = [s for s in sc if (w, k, s) in C and C[w, k, s]["status"] == "sampled"]; single[c] = min((H[w, s] if k == "free" else M[w, k, s])["rows"][m]["calls"] for s in use); scan[c] = min(C[w, k, s]["scan"] for s in use)
    eight = [r[0] for r in ROWS if r[0] != "scholar_free_half"]; seven = [c for c in eight if c != "scholar_free"]; f, g = "scholar_free", "scholar_free_half"; ratio = {c: cut(c)["calls"] / single[c] for c in D}; share = {c: cut(c)["calls"] / scan[c] for c in D}
    o.add("TsWorst", pct.up(max(cut(c)["low"] for c in D), 1), O_); o.add("TsAllWorst", pct.up(max(cut(c, s)["low"] for c in D for s in ORDER), 1), O_); o.add("TsAll", str(len(D) * len(ORDER)), O_); o.add("TsCases", num(len(D)), O_)
    for X, c in (("Free", f), ("Half", g)):
        o.add(f"Ts{X}Calls", intc(cut(c)["calls"]), O_); o.add(f"Ts{X}Scan", r2(share[c]), O_); o.add(f"Ts{X}Pct", pct(share[c]), O_); o.add(f"Ts{X}One", intc(cut(c, "learned")["calls"]), O_); o.add(f"Ts{X}Ratio", r2(cut(c)["calls"] / cut(c, "learned")["calls"]), O_); o.add(f"Ts{X}Best", r2(ratio[c]), O_); o.add(f"Ts{X}Low", pct(cut(c)["low"], 1), O_)
        o.add(f"Ts{X}Alone", intc(cut(c, "trigram, score alone")["calls"]), O_); o.add(f"Ts{X}Strings", span([cut(c, s)["calls"] for s in ("trigram", "tfidf", "jaccard", "three strings")], intc), O_); o.add(f"Ts{X}Neural", intc(cut(c, "neural")["calls"]), O_)
    o.add("TsSevenPct", span([share[c] for c in seven], pct), O_); o.add("TsSevenScan", span([share[c] for c in seven], r2), O_); o.add("TsBest", span([ratio[c] for c in eight], r2), O_); win = [c for c in eight if ratio[c] < 1]; o.add("TsWins", num(len(win)), O_); assert set(eight) - set(win) == {"abt_first", "abt_further"}; o.add("TsWinsRatio", span([ratio[c] for c in win], r2), O_); o.add("TsAbtRatio", span([ratio[c] for c in ("abt_first", "abt_further")], r2), O_); o.add("TsAbtScan", span([share[c] for c in ("abt_first", "abt_further")], r2), O_); o.add("TsSevenOne", span([cut(c)["calls"] / cut(c, "learned")["calls"] for c in seven], r2), O_); o.add("TsPubScan", span([share[c] for c in eight if not c.startswith("abt")], r2), O_)
    o.add("TsSelected", pct.up(max(cut(c)["selected_low"] for c in D), 1), O_)
    # ---- the published methods with the same candidates and the same order
    for M_, X in (("SUPG", "Supg"), ("BARGAIN-U", "BarU"), ("BARGAIN-A", "BarA")):
        for t, Y in (("overall", "Over"), ("residual", "Res")):
            v = {c: pub(c, f"{M_}, {t}") for c in D}; o.add(f"Ts{X}{Y}Low", pct(v[f]["low"], 1 if (100 * v[f]["low"]) % 1 else 0), O_); o.add(f"Ts{X}{Y}Calls", intc(v[f]["calls"]), O_); o.add(f"Ts{X}{Y}Worst", pct.up(max(z["low"] for z in v.values()), 1), O_); o.add(f"Ts{X}{Y}Unsafe", num(sum(z["low"] > .05 for z in v.values())), O_); o.add(f"Ts{X}{Y}Cheaper", num(sum(v[c]["calls"] < cut(c)["calls"] for c in D)), O_)
            o.add(f"Ts{X}{Y}Total", span([z["overall"] for z in (v[f], v[g])], r2), O_)
    v = [pub(f, f"{x}, overall")["low"] for x in ("SUPG", "BARGAIN-U", "BARGAIN-A")]; o.add("TsOverLow", span(v, pct), O_); n = [sum(pub(c, f"{x}, overall")["low"] > .05 for c in D) for x in ("SUPG", "BARGAIN-U", "BARGAIN-A")]; o.add("TsOverUnsafe", f"{num(min(n))} or {num(max(n))}" if min(n) != max(n) else num(n[0]), O_); assert max(n) - min(n) <= 1
    a = {c: pub(c, "BARGAIN-A, residual")["calls"] / cut(c)["calls"] for c in D}; o.add("TsBarARatio", span([x for x in a.values() if x < 1], r2), O_); o.add("TsBarARatioDear", span([x for x in a.values() if x >= 1], r2), O_)
    # ---- BARGAIN-A with other orders and budgets
    Z = {(z["case"], z["order"]): z for z in load(R, A_)["rows"]}; od = ("trigram", "tfidf", "jaccard", "neural", "learned"); lab = {s: n_ for s, _, n_ in SCORES}; bad = {s: sum(Z[c, s]["rows"]["1"]["low"] > .05 for c in D) for s in od}
    o.add("TsAdaCombos", str(len(Z)), A_); o.add("TsAdaUnsafe", str(sum(bad.values())), A_)
    for s, X in zip(od, ("Tri", "Tf", "Jac", "Neu", "Lea")):
        o.add(f"TsAda{X}", num(bad[s]), A_)
    t = [(c, b) for c in D for b in Z[c, TWO]["rows"] if Z[c, TWO]["rows"][b]["low"] > .05]; assert {c for c, _ in t} == {"google_further"}; o.add("TsAdaBudget", span([Z[c, TWO]["rows"][b]["low"] for c, b in t], lambda x: pct(x, 1)), A_)
    name = lambda r: f"{r[3]}, {r[4]}"
    T["tab_two_orders"] = [f"{name(r)} & {intc(D[r[0]]['partners'])} & {intc(D[r[0]]['scan'])} & " + " & ".join(r2(cut(r[0], s)["calls"] / D[r[0]]["scan"]) for s in ORDER) + f" & {bare(cut(r[0])['low'], 1)} & {bare(max(cut(r[0], s)['low'] for s in ORDER), 1)} & {intc(cut(r[0])['calls'])} & {intc(single[r[0]])}" + r" \\" for r in ROWS]
    T["tab_two_methods"] = [f"{name(r)} & " + " & ".join(f"{bare(pub(r[0], p)['low'], 1)} & {r2(pub(r[0], p)['calls'] / D[r[0]]['scan'])}" for p in PUB) + f" & {bare(cut(r[0])['low'], 1)} & {r2(cut(r[0])['calls'] / D[r[0]]['scan'])}" + r" \\" for r in ROWS]
    T["tab_two_adaptive"] = [f"{name(r)} & " + " & ".join(f"{bare(Z[r[0], s]['rows']['1']['low'], 1)} & {r2(Z[r[0], s]['rows']['1']['calls'] / D[r[0]]['scan'])}" for s in od) + r" \\" for r in ROWS]
    T["tab_two_budgets"] = [f"{name(r)} & {intc(D[r[0]]['budget'])} & " + " & ".join(f"{bare(z['low'], 1)} & {r2(z['calls'] / D[r[0]]['scan'])}" for z in Z[r[0], TWO]["rows"].values()) + f" & {r2(Z[r[0], TWO]['rows']['1']['partners_in_region'])}" + r" \\" for r in ROWS]; del lab
    # ---- checks
    e = load(R, E_); assert e["all_match"]; o.add("TsEngine", num(len(e["runs"])), E_); z = next(x for x in e["runs"] if x["case"] == f); o.add("TsEngineSec", intc(z["join_seconds"]), E_); o.add("TsEngineCalls", intc(z["engine"]["calibration"] + z["engine"]["execution"]), E_); old = {a_: b for a_, b, _ in o.rows}; o.add("TsCutChecks", num(WORD.index(old["RnCutChecks"]) + len(e["runs"])) if old["RnCutChecks"] in WORD else str(int(old["RnCutChecks"]) + len(e["runs"])), E_)
    n = load(R, N_); i = n["independent program"]; o.add("TsIndep", span([x["questions"] for x in i], intc), N_); o.add("TsIndepRuns", num(len(i)), N_); o.add("TsDraws", " and ".join(intc(x["questions"]) for x in n["draws"].values()), N_); o.add("TsDrawsNum", intc(n["draws"]["runner"]["repeats"]), N_); o.add("TsIndepLow", span([x["short"] for x in i], lambda x: pct(x, 1)), N_)
    # ---- the language models against string orders on the same candidates
    L = {x["case"]: x for x in load(R, L_)["rows"]}; ms = ("qwen2.5:7b-instruct", "llama3.1:8b"); st = ("jaccard", "tfidf", "trigram"); SC = {(x["case"], x["candidates"].startswith("of experiment 18")): x for x in load(R, S_)["rows"]}; assert len(SC) == 4 and all(x["runs"] == 2000 for x in SC.values()); quest = lambda x, z: x["orders"][z]["calls"]; best = lambda x, less=0: min(quest(x, z) for z in st) - less; rat = {(c, z): quest(SC[c, True], z) / best(SC[c, True]) for c in ("scholar", "acm", "abt") for z in ms}
    o.add("TsMlSame", span(list(rat.values()), r2), S_); o.add("TsMlSameMed", r2(np.median(list(rat.values()))), S_); key_ = C["Abt-Buy", "rare", "tfidf"]["key_questions"]; two_ = lambda v: " and ".join(r2(x) for x in sorted(v))
    for c, X in (("scholar", "Sch"), ("acm", "Acm"), ("abt", "Abt")):
        o.add(f"TsMl{X}", two_([rat[c, z] for z in ms]), S_); o.add(f"TsMlQwen{X}", r2(rat[c, ms[0]]), S_); o.add(f"TsMlLlama{X}", r2(rat[c, ms[1]]), S_)
    x = SC["abt", True]; o.add("TsMlAbtRes", two_([(quest(x, z) - key_) / best(x, key_) for z in ms]), S_); o.add("TsMlAcmShort", two_([quest(SC["acm", False], z) / best(SC["acm", False]) for z in ms]), S_); o.add("TsMlSameLow", pct.up(max(z["low"] for x in SC.values() for z in x["orders"].values()), 1), S_); o.add("TsMlLlama", intc(quest(SC["scholar", True], ms[1])), S_); o.add("TsMlSchString", intc(best(SC["scholar", True])), S_)
    lab2 = {("scholar", True): "DBLP--Sch., free (half) & learned", ("acm", True): "DBLP--ACM, first & words", ("acm", False): "DBLP--ACM, first & learned", ("abt", True): "Abt--Buy, further & words"}; assert set(lab2) == set(SC); T["tab_same_candidates"] = [f"{lab2[k]} & {intc(SC[k]['pairs'])} & {intc(SC[k]['partners'])} & " + " & ".join(intc(quest(SC[k], z)) for z in (*st, *ms)) + " & " + " & ".join(r2(quest(SC[k], z) / best(SC[k])) for z in ms) + r" \\" for k in lab2]
    # ---- all residual partners, the queries opened and the spread of the costs with two scores
    BL = {x["case"]: x for x in load(R, B_)["rows"]}; assert set(BL) == set(D); t2, t1 = (lambda c: BL[c]["two scores"]), (lambda c: BL[c]["learned score alone"]); op = lambda z: z["records"] / z["scan_records"]; sch = [f, "scholar_first", "scholar_further"]; rest = [c for c in eight if c not in sch]
    for X, c in (("Free", f), ("Half", g)):
        o.add(f"Ts{X}Every", pct(t2(c)["low_all"]), B_); o.add(f"Ts{X}EveryTheory", pct(BL[c]["formula"]["low_all"]), B_); o.add(f"Ts{X}Spread", f"{intc(t2(c)['calls_p05'])} to {intc(t2(c)['calls_p95'])}", B_); o.add(f"Ts{X}SpreadOne", f"{intc(t1(c)['calls_p05'])} to {intc(t1(c)['calls_p95'])}", B_); o.add(f"Ts{X}RecAll", r2(t2(c)["recall_all"]), B_); o.add(f"Ts{X}EveryOne", pct(t1(c)["low_all"], 1), B_)
    o.add("TsFreeAllPart", intc(BL[f]["partners"] + BL[f]["below"]), B_); assert intc(BL[f]["below"]) == {a_: b for a_, b, _ in o.rows}["RnFreeBelow"]; o.add("TsSevenEvery", span([t2(c)["low_all"] for c in seven], pct), B_); o.add("TsTheoryWorst", pct.up(max(x["formula"]["low"] for x in BL.values()), 1), B_); o.add("TsEveryGap", pct.up(max(abs(x["formula"]["low_all"] - x["two scores"]["low_all"]) for x in BL.values()), 1), B_); o.add("TsRecSch", span([op(t2(c)) for c in sch], pct), B_); o.add("TsRecSchTwo", span([op(t2(c)) for c in sch], r2), B_); o.add("TsRecRest", span([op(t2(c)) for c in rest], r2), B_); o.add("TsRecRestPct", span([op(t2(c)) for c in rest], pct), B_)
    T["tab_two_below"] = [f"{name(r)} & {intc(BL[r[0]]['partners'])} & {intc(BL[r[0]]['below'])} & {bare(t2(r[0])['low'], 1)} & {bare(BL[r[0]]['formula']['low'], 1)} & {bare(t2(r[0])['low_all'], 1)} & {bare(BL[r[0]]['formula']['low_all'], 1)} & {bare(t1(r[0])['low_all'], 1)} & {r2(t2(r[0])['recall_all'])} & {r2(op(t2(r[0])))} & {r2(op(t1(r[0])))} & {intc(cut(r[0])['calls'])} & {intc(t2(r[0])['calls_p05'])}--{intc(t2(r[0])['calls_p95'])}" + r" \\" for r in ROWS]
    # ---- the score with the fewest candidates selects
    FW = load(R, F_); fr = {x["case"]: x for x in FW["runs"]}; assert set(fr) == {"abt_first", "abt_further"} and {x["case"]: x["fewest"] for x in FW["counts"]} == {c: "tfidf" if c in fr else "learned" for c in D}; o.add("TsFewRatio", two_([fr[c]["calls"] / single[c] for c in fr]), F_); o.add("TsFewLow", pct.up(max(x["low"] for x in fr.values()), 1), F_); o.add("TsFewCalls", " and ".join(intc(fr[c]["calls"]) for c in ("abt_first", "abt_further")), F_); o.add("TsFewEvery", " and ".join(pct(fr[c]["low_all"]) for c in ("abt_first", "abt_further")), F_); o.add("TsFewScan", two_([fr[c]["calls"] / scan[c] for c in fr]), F_)
    lab3 = {r[0]: name(r) for r in ROWS}; T["tab_candidates"] = [f"{lab3[x['case']]} & " + " & ".join(intc(x["pairs above the floor"][z]) for z in ("jaccard", "tfidf", "trigram", "neural", "learned")) + r" \\" for r in ROWS for x in FW["counts"] if x["case"] == r[0]]
    # ---- the rule for the selecting score: the learned one if it leaves fewer candidates than the trigrams that order, else the trigrams for both jobs
    n_ = {x["case"]: x["pairs above the floor"] for x in FW["counts"]}; abt = ("abt_first", "abt_further"); assert {c for c in D if n_[c]["learned"] >= n_[c][TWO]} == set(abt); keys = {"abt_first": "name", "abt_further": "rare"}; tri = {c: C["Abt-Buy", k, TWO] for c, k in keys.items()}
    assert all(M["Abt-Buy", k, TWO]["rows"][m]["calls"] == single[c] for c, k in keys.items()); o.add("TsTriCalls", " and ".join(intc(single[c]) for c in abt), "q_confirm/more.json"); o.add("TsTriEvery", " and ".join(pct(tri[c]["low_every"], 1) for c in abt), RC); o.add("TsTriBelow", intc(max(z["below_z0"] for z in tri.values())), RC); assert len({z["below_z0"] for z in tri.values()}) == 1
    o.add("TsFewBelow", intc(max(x["all residual partners"] - x["partners"] for x in fr.values())), F_); assert len({x["all residual partners"] - x["partners"] for x in fr.values()}) == 1
    u_ = "scholar_further"; assert n_[u_]["learned"] < n_[u_][TWO]; o.add("TsRuleBelow", intc(BL[u_]["below"]), B_); o.add("TsRuleAll", intc(BL[u_]["partners"] + BL[u_]["below"]), B_); o.add("TsRuleEvery", pct(t2(u_)["low_all"]), B_)
    # ---- a higher target covers the partners below the floor, too
    U = {x["case"]: x for x in load(R, U_)["rows"]}; assert set(U) == set(D) and all(U[c]["below"] == BL[c]["below"] and U[c]["partners"] == BL[c]["partners"] for c in U); hi, lo = "raised target", "target .95"; more = [U[c][hi]["calls"] / U[c][lo]["calls"] - 1 for c in eight]
    o.add("TsUpCalls", intc(U[f][hi]["calls"]), U_); o.add("TsUpScan", r2(U[f][hi]["calls"] / D[f]["scan"]), U_); o.add("TsUpLow", pct(U[f][hi]["low_all"], 1), U_); o.add("TsUpWorst", pct.up(max(x[hi]["low_all"] for x in U.values()), 1), U_); o.add("TsUpMore", span(more, pct), U_); link = lambda c: (lambda z: int(z["asked"].sum()) + int(z["key_calls"]))(np.load(R / f"o_confirm/pairs_{c}.npz")); o.add("TsUpApprox", span([(U[c][hi]["calls"] - link(c)) / (U[c][lo]["calls"] - link(c)) - 1 for c in eight], pct), U_ + " and o_confirm/pairs_*.npz"); o.add("TsUpTarget", dec(U[f]["target"], 3), U_); o.add("TsUpShare", pct(U[f]["share"], 1), U_); o.add("TsUpShares", span([U[c]["share"] for c in eight], lambda x: pct(x, 1)), U_); o.add("TsUpSampleMax", intc(max(U[c]["sample"] for c in eight)), U_); o.add("TsUpSamples", span([U[c]["sample"] for c in eight], intc), U_); assert all(x["tolerated"] == 0 for c, x in U.items() if x["share"] > .015)
    T["tab_two_raised"] = [f"{name(r)} & {intc(U[r[0]]['partners'])} & {intc(U[r[0]]['below'])} & {dec(U[r[0]]['target'], 3)} & {intc(U[r[0]]['sample'])} & {U[r[0]]['tolerated']} & {bare(U[r[0]][lo]['low_all'], 1)} & {bare(U[r[0]][hi]['low_all'], 1)} & {intc(U[r[0]][lo]['calls'])} & {intc(U[r[0]][hi]['calls'])} & {r2(U[r[0]][lo]['calls'] / scan[r[0]])} & {r2(U[r[0]][hi]['calls'] / scan[r[0]])}" + r" \\" for r in ROWS]
    # ---- how many queries a check below the floor needs: none found shows at level .05 that at most a share d of all partners lies there
    l, w_ = C["DBLP-Scholar", "free", "learned"], C["DBLP-Scholar", "free", "tfidf"]; every = l["partners"] + l["below_z0"]; rest_ = l["residual"] - l["partners"]; left = next(v["left"] for z in load(R, "n_confirm/n_confirm.json")["pairs"] if z["pair"] == "DBLP-Scholar" for v in z.values() if isinstance(v, dict) and "left" in v); need = {}
    for X, d in (("Five", .05), ("Two", .02), ("One", .01)):
        k = int(d * every) + 1; need[X] = next(n for n in range(100, 60000, 10) if hypergeom.pmf(0, rest_, k, n) <= .05); o.add(f"TsCheck{X}", intc(round(need[X], -2)), RC)
    # what such a check finds here, where some partners do lie below the floor: the exact 95% bound for their number, and whether the bound for the share leaves a target below 1
    above_, under_ = l["partners"], l["below_z0"]
    def bound(n, x):
        lo_, hi_ = x, rest_ - n + x
        while lo_ < hi_:
            mid = (lo_ + hi_ + 1) // 2; lo_, hi_ = (mid, hi_) if hypergeom.cdf(x, rest_, mid, n) > .05 else (lo_, mid - 1)
        return lo_
    for X in ("Two", "One"):
        n_ = need[X]; o.add(f"TsCheckUse{X}", pct(sum(hypergeom.pmf(x, rest_, under_, n_) for x in range(under_ + 1) if bound(n_, x) / (above_ + bound(n_, x)) < .05)), RC)
    o.add("TsCheckNone", pct(hypergeom.pmf(0, rest_, under_, need["Two"])), RC); few = next(k for k in range(1, 999) if .98 ** k <= .05); o.add("TsCheckPartners", intc(few), RC); o.add("TsCheckDirect", intc(round(few * l["residual"] / every, -2)), RC)
    direct = hypergeom(every, under_, few); o.add("TsCheckDirectNone", pct(direct.pmf(0)), RC); o.add("TsCheckDirectUse", pct(sum(direct.pmf(x) for x in range(under_ + 1) if binom.cdf(x, few, .05) <= .05)), RC)  # the exact 95% bound for the share is below 5%
    o.add("TsCheckLeft", intc(left), "n_confirm/n_confirm.json"); o.add("TsCheckMillion", f"{need['Two'] * left / 1e6:.0f}", RC); o.add("TsElusion", dec(l["below_z0"] / rest_, 4), RC); o.add("TsWordCalls", intc(H["DBLP-Scholar", "tfidf"]["rows"][m]["calls"]), "h_confirm/cuts.json"); o.add("TsWordEvery", pct(w_["low_every"], 1), RC); o.add("TsFreeRepeat", pct(l["low"], 1), RC); assert l["low"] == max(C["DBLP-Scholar", "free", s]["low"] for s in sc)
    alone = [abs(t1(c)["low_all"] - t2(c)["low_all"]) for c in seven]; o.add("TsAloneGap", pct.up(max(alone), 1), B_); o.add("TsAloneEvery", span([t1(c)["low_all"] for c in seven], pct), B_)
    # ---- the eight tasks, the second half apart
    e8 = {c: pub(c, "BARGAIN-A, residual")["calls"] / cut(c)["calls"] for c in eight}; o.add("TsEightACheaper", num(sum(x < 1 for x in e8.values())), O_); o.add("TsEightARatio", span([x for x in e8.values() if x < 1], r2), O_); o.add("TsEightADear", span([x for x in e8.values() if x >= 1], r2), O_); o.add("TsFreeA", intc(pub(f, "BARGAIN-A, residual")["calls"]), O_)
    u8 = [pub(c, "BARGAIN-U, residual")["calls"] / cut(c)["calls"] for c in eight]; o.add("TsEightU", span(u8, r2), O_); o.add("TsEightUMed", r2(np.median(u8)), O_); assert min(u8) > 1; Z8 = [z for (c, _), z in Z.items() if c in eight]; o.add("TsEightAda", str(len(Z8)), A_); o.add("TsEightAdaUnsafe", num(sum(z["rows"]["1"]["low"] > .05 for z in Z8)) , A_)
    n8 = [sum(pub(c, f"{x}, overall")["low"] > .05 for c in eight) for x in ("SUPG", "BARGAIN-U", "BARGAIN-A")]; o.add("TsEightOver", num(n8[0]) if len(set(n8)) == 1 else f"{num(min(n8))} or {num(max(n8))}", O_); o.add("TsEightOverA", num(n8[2]), O_); o.add("TsEightResA", num(sum(pub(c, "BARGAIN-A, residual")["low"] > .05 for c in eight)), O_); clear = [c for c in eight if ratio[c] < .95]; tie = [c for c in eight if .95 <= ratio[c] <= 1]; assert tie == ["acm_first"]; o.add("TsClear", num(len(clear)), O_); o.add("TsClearRatio", span([ratio[c] for c in clear], r2), O_); low = [z["low"] for c in eight for b, z in Z[c, TWO]["rows"].items() if b in ("0.25", "0.5")]; o.add("TsAdaHalfBudget", pct.up(max(low)), A_)
    # ---- Table 1 of the paper: a column for the two scores; Table 4: the join with two scores
    col = {("SUPG", 1): "SUPG, overall", ("BARGAIN-U", 1): "BARGAIN-U, overall", ("BARGAIN-A", 1): "BARGAIN-A, overall", ("SUPG", 2): "SUPG, residual", ("BARGAIN-U", 2): "BARGAIN-U, residual", ("BARGAIN-A", 2): "BARGAIN-A, residual"}; seen, new = {}, []
    for x in T["tab_free"]:
        if "&" not in x:
            new.append(x.replace("multicolumn{12}", "multicolumn{14}")); continue
        c = x[:x.rindex(r"\\")].rstrip().split(" & "); h = c[0].replace(r"\quad", "").strip()
        if h.startswith("Partners"):
            add = r"\multicolumn{2}{c}{the same}"
        elif h.startswith("Scan"):
            add = r"\multicolumn{2}{c}{the same}"
        else:
            seen[h] = seen.get(h, 0) + 1; z = cut(f) if h.startswith(r"\sys") else pub(f, col[h, seen[h]]); add = f"{up(z['low'])} & {small(z['calls'] / D[f]['scan'])}"
        new.append(" & ".join([*c[:-1], add, c[-1]]) + r" \\")
    fq = [cut(f)["calls"] if x == "two" else H["DBLP-Scholar", x]["rows"][m]["calls"] for x in (*sc, "two")]; new.append(r"\quad \sys, questions & " + " & ".join(r"\multicolumn{2}{c}{" + intc(q) + "}" for q in fq) + r" & -- \\")
    assert seen == {"SUPG": 2, "BARGAIN-U": 2, "BARGAIN-A": 2, r"\sys, one cut": 1}, seen; T["tab_free"] = new; at = {(n_, k): c for c, _, _, n_, k in ROWS}; new = []
    resid = {}
    for c in eight:
        w, k = next((r[1], r[2]) for r in ROWS if r[0] == c); z = [C[w, k, s] for s in sc if (w, k, s) in C and C[w, k, s]["status"] == "sampled"]; q = {x["key_questions"] for x in z}; assert len(q) == 1; resid[c] = (cut(c)["calls"] - q.pop()) / min(x["scan_residual"] for x in z)
    for x in T["tab_saving"]:
        c = [t.strip() for t in x.replace(r"\\", "").split("&")]; k = at[c[0], c[1]]; assert c[4] == intc(scan[k]) and c[5] == intc(single[k]), (x, scan[k], single[k]); new.append(" & ".join([*c[:5], c[6], r2(share[k]), c[7], r2(resid[k]), c[8], r2(op(t2(k)))]) + r" \\")
    big = [c for c in eight if c not in ("acm_first", "abt_first", "abt_further")]; o.add("TsManyRes", span([resid[c] for c in big], r2), O_); o.add("TsFewRes", span([resid[c] for c in eight if c not in big], r2), O_); o.add("TsPartnerRange", f"{intc(min(D[c]['partners'] for c in big))} to {intc(max(D[c]['partners'] for c in big))}", O_); o.add("TsPartSmall", " and ".join(intc(D[c]["partners"]) for c in ("google_further", "scholar_further")), O_); o.add("TsPartMid", intc(D["google_first"]["partners"]), O_); o.add("TsResMid", r2(resid["google_first"]), O_); o.add("TsPartLarge", " and ".join(intc(D[c]["partners"]) for c in (f, "scholar_first")), O_); o.add("TsResSmall", " and ".join(r2(resid[c]) for c in ("google_further", "scholar_further")), O_); o.add("TsResLarge", " and ".join(r2(resid[c]) for c in (f, "scholar_first")), O_)
    T["tab_saving"] = new
