"""Experiments 17 (free keys, a large natural residual) and 18 (language models as verifier and as order), asked for by the editorial screening of round 37. Called by make_ins_numbers; reads only result files."""
from __future__ import annotations

import numpy as np

from ins_numbers_round25 import SCORES, WORD

K_, C_, N_, J_ = "h_confirm/keys.json", "h_confirm/cuts.json", "h_confirm/methods.json", "h_confirm/judgement.json"
L_, V_ = "l_confirm/models.json", "l_confirm/judgement.json"
ALL, HALF, ONE = "DBLP-Scholar", "DBLP-Scholar, second half", "cut, mixed"
MODEL = (("qwen2.5:7b-instruct", "Qwen", "Qwen2.5 7B"), ("llama3.1:8b", "Llama", "Llama 3.1 8B"), ("both say yes", "Both", "both say yes"), ("one says yes", "Either", "one says yes")); CASE = (("scholar", "Ds", "DBLP--Sch."), ("acm", "Da", "DBLP--ACM"), ("abt", "Ab", "Abt--Buy"))


def hypotheses(R, load, dec, pct):
    J, V = load(R, J_), load(R, V_); span = lambda v, f, d=" to ": f(min(v)) if f(min(v)) == f(max(v)) else f"{f(min(v))}{d}{f(max(v))}"; r2 = lambda x: dec(x, 2)
    a, b = J["H1"]["short"].values(), J["H1"]["overall target missed"].values(); w = J["H5"]["cheaper"]
    t17 = {"H1": ("Free keys on DBLP--Scholar, all queries: with an overall target SUPG and BARGAIN each fall short on the residual in more than half of the runs for each of the five scores, and miss the overall target in at most 5\\% of the runs", f"{span(a, pct)} short; target missed in at most {pct.up(max(b))}"),
           "H2": ("The same with a perfect score", span(J["H2"]["short"].values(), pct)), "H3": ("One cut falls short in at most 5\\% of the runs for each of the five scores, on all queries and on the second half", f"at most {pct.up(max(J['H3']['short'].values()), 1)}"),
           "H4": ("One cut needs at most half of the questions of a scan for at least 4 of 5 scores, median at most .25", f"{sum(x <= .5 for x in J['H4']['of a scan'].values())} of 5, median {r2(J['H4']['median'])}"),
           "H5": ("One cut needs fewer questions than BARGAIN on the residual for at least 4 of 5 scores with its own budget and for at least 3 of 5 with each of five budgets", f"{w['1']} of 5; with each budget {min(w.values())} to {max(w.values())}"),
           "H6": ("The whole join needs fewer questions with the free keys than with title and year alone for at least 4 of 5 scores", f"{sum(x < 1 for x in J['H6']['ratio'].values())} of 5 (ratios {span(J['H6']['ratio'].values(), r2)})")}
    s, l = zip(*V["H1"]["short, wrong links"].values()); r = V["H4"]["ratio"].values()
    t18 = {"H1": ("With each of two language models as the verifier and in each of three cases, more than 5\\% of the runs fall short or more than 5\\% of the links for the residual are wrong", f"short {span(s, pct)}, wrong links {span(l, pct)}"),
           "H2": ("If both models must say yes, more than half of the runs still fall short in each case", span(V["H2"]["short"].values(), pct)), "H3": ("With the model as the order and a right verifier at most 5\\% of the runs fall short in each of six combinations", f"at most {pct.up(max(V['H3']['short'].values()), 1)}"),
           "H4": ("The order of the model needs fewer questions to the verifier than the similarity in at least 5 of 6 combinations, median ratio at most .8", f"{sum(x < 1 for x in r)} of 6, median {r2(V['H4']['median'])}"),
           "H5": ("With the order of the model and an overall target SUPG and BARGAIN each fall short in more than half of the runs on DBLP--Scholar and on DBLP--ACM", span(V["H5"]["short"].values(), pct))}
    rows = [f"{p} & {k} & {t} & {x} & {'supported' if j[k]['supported'] else 'not supported'}" + r" \\" for p, j, T in ((17, J, t17), (18, V, t18)) for k, (t, x) in T.items()]
    return rows, sum(not j[k]["supported"] for j, T in ((J, t17), (V, t18)) for k in T), len(rows)


def add_all(R, o, T, load, dec, pct, intc):
    r2 = lambda x: dec(float(x), 2); span = lambda v, f, d=" to ", up=None: f"{f(min(v))}{d}{(up or f)(max(v))}" if f(min(v)) != (up or f)(max(v)) else f(min(v)); bare = lambda x: pct(x).replace(r"\%", "")
    C, N = ({(z["workload"], z["score"]): z for z in load(R, f)["rows"]} for f in (C_, N_)); sc = [s[0] for s in SCORES]; assert set(sc) == {s for w, s in C if w == ALL}
    # ---- experiment 17: the keys
    keys = {z["workload"]: z for z in load(R, K_)["rows"]}; k = keys[ALL]; st = k["steps"]; links, wrong = sum(s["links"] for s in st), sum(s["wrong"] for s in st); both = sum(s["wrong, reference lists another partner"] for s in st)
    o.add("FkLinks", intc(links), K_); o.add("FkWrong", intc(wrong), K_); o.add("FkWrongPct", pct(wrong / links, 1), K_); o.add("FkWrongOther", intc(both), K_); o.add("FkFirst", pct(st[0]["share so far"]), K_); o.add("FkPiPct", pct(st[-1]["share so far"]), K_); o.add("FkLeft", intc(st[-1]["left so far"]), K_); o.add("FkQueries", intc(k["queries"]), K_)
    for w, X in (("DBLP-ACM", "Da"), ("Amazon-Google", "Ag"), ("Abt-Buy", "Ab")):
        g = keys[w]["steps"]; o.add(f"FkOther{X}", f"{r2(g[0]['share so far'])} to {r2(g[-1]['share so far'])}", K_); o.add(f"FkOther{X}Left", intc(g[-1]["left so far"]), K_)
    T["tab_free_keys"] = []
    for c, lab in ((ALL, "DBLP--Scholar"), ("DBLP-ACM", "DBLP--ACM"), ("Amazon-Google", "Amazon--Google"), ("Abt-Buy", "Abt--Buy")):
        for i, s in enumerate(keys[c]["steps"]):
            T["tab_free_keys"].append(f"{lab if not i else ''} & {s['key']} & {intc(s['links'])} & {intc(s['wrong'])} & {intc(s['wrong, reference lists another partner'])} & {dec(s['share so far'])} & {intc(s['left so far'])}" + r" \\")
        T["tab_free_keys"].append(r"\addlinespace")
    T["tab_free_keys"].pop()
    # ---- experiment 17: the policies
    for W, X in ((ALL, "Fk"), (HALF, "Fh")):
        c = [C[W, s] for s in sc]; n = [N[W, s] for s in sc]; p = N[W, "perfect"]["rows"]
        o.add(f"{X}Pi", span([z["pi"] for z in c], r2), C_); o.add(f"{X}Partner", span([z["partners"] for z in c], intc), C_); o.add(f"{X}Below", span([z["below"] for z in c], intc), C_)
        for m, Y in (("SUPG, overall", "Supg"), ("BARGAIN, overall", "Bar"), ("exact test, overall", "Exact"), ("SUPG, residual", "SupgRes")):
            v = [z["rows"][m] for z in n]; o.add(f"{X}{Y}Low", span([z["low"] for z in v], pct), N_); o.add(f"{X}{Y}Rec", span([z["recall"] for z in v], pct), N_); o.add(f"{X}{Y}Over", span([z["overall"] for z in v], r2), N_); o.add(f"{X}{Y}Miss", pct.up(max(z["overall_missed"] for z in v)), N_)
            o.add(f"{X}{Y}Scan", span([z["calls"] / q["scan"] for z, q in zip(v, n)], r2), N_); o.add(f"{X}{Y}All", span([z["all_pairs"] for z in v], pct), N_)
            if m in p:
                o.add(f"{X}{Y}PerfLow", pct(p[m]["low"]), N_); o.add(f"{X}{Y}PerfRec", pct(p[m]["recall"]), N_)
        v = [z["rows"][m] for z in n for m in ("SUPG, overall", "BARGAIN, overall")]; o.add(f"{X}TwoLow", span([z["low"] for z in v], pct), N_); o.add(f"{X}TwoLowMin", pct(min(z["low"] for z in v)), N_); o.add(f"{X}TwoRec", span([z["recall"] for z in v], pct), N_); o.add(f"{X}TwoOver", span([z["overall"] for z in v], r2), N_); o.add(f"{X}TwoMiss", pct.up(max(z["overall_missed"] for z in v)), N_)
        o.add(f"{X}Edge", span([.95 + .05 * z["pi"] for z in c], r2), C_); d = [abs(z["rows"]["exact test, overall"]["selected_low"] - z["rows"]["exact test, overall"]["predicted_low"]) for z in (*n, N[W, "perfect"])]; o.add(f"{X}Theory", dec(max(d)), N_); o.add(f"{X}Pred", span([z["rows"]["exact test, overall"]["predicted_low"] for z in n], pct), N_)
        q = [z["rows"][ONE] for z in c]; r = [a["calls"] / z["scan"] for a, z in zip(q, c)]; o.add(f"{X}CutWorst", pct.up(max(a["low"] for a in q), 1), C_); o.add(f"{X}CutScan", span(r, r2), C_); o.add(f"{X}CutMedian", r2(np.median(r)), C_); o.add(f"{X}CutMedianPct", pct(float(np.median(r))), C_); o.add(f"{X}CutRec", span([a["recall"] for a in q], pct), C_)
        lead = [f"BARGAIN, x{f}" for f in ("0.25", "0.5", "1", "2", "4")]; b = [z["rows"][lead[2]] for z in c]; o.add(f"{X}BarResScan", span([a["calls"] / z["scan"] for a, z in zip(b, c)], r2), C_); o.add(f"{X}BarResWorst", pct.up(max(z["rows"][m]["low"] for z in c for m in lead), 1), C_); g = [a["calls"] / x["calls"] for a, x in zip(q, b)]
        o.add(f"{X}CutBar", span(g, r2), C_); o.add(f"{X}CutBarMedian", r2(np.median(g)), C_); w = [sum(z["rows"][ONE]["calls"] < z["rows"][m]["calls"] for z in c) for m in lead]; o.add(f"{X}CutBarWins", WORD[w[2]], C_); o.add(f"{X}CutBarMin", WORD[min(w)], C_); best = [a["calls"] / min(z["rows"][m]["calls"] for m in lead) for a, z in zip(q, c)]; o.add(f"{X}CutBest", span(best, r2), C_)
        cheap = min(sc, key=lambda s: C[W, s]["rows"][ONE]["calls"]); z = C[W, cheap]; o.add(f"{X}CheapCut", intc(z["rows"][ONE]["calls"]), C_); o.add(f"{X}CheapScan", intc(min(C[W, s]["scan"] for s in sc)), C_); o.add(f"{X}CheapRatio", r2(z["rows"][ONE]["calls"] / min(C[W, s]["scan"] for s in sc)), C_)
        for s, S, _ in SCORES:
            z = C[W, s]; o.add(f"{X}{S}Cut", intc(z["rows"][ONE]["calls"]), C_); o.add(f"{X}{S}Scan", intc(z["scan"]), C_); o.add(f"{X}{S}Partner", intc(z["partners"]), C_); o.add(f"{X}{S}CutScan", r2(z["rows"][ONE]["calls"] / z["scan"]), C_); o.add(f"{X}{S}BarCalls", intc(z["rows"][lead[2]]["calls"]), C_)
    M = {z["score"]: z["rows"][ONE]["calls"] for z in load(R, "q_confirm/more.json")["rows"] if z["workload"] == ALL and z["key"] == "name"}; v = [C[ALL, s]["rows"][ONE]["calls"] / M[s] for s in sc]; o.add("FkWhole", span(v, r2), C_); o.add("FkWholeWins", WORD[sum(x < 1 for x in v)], C_)
    T["tab_free"], T["tab_free_full"] = [], []
    for W, part in ((ALL, "all queries"), (HALF, "second half")):
        for i, (s, _, sn) in enumerate(SCORES):
            c, n = C[W, s], N[W, s]["rows"]; one, bar = c["rows"][ONE], c["rows"]["BARGAIN, x1"]; cell = lambda z: f"{dec(z['recall'], 2)} & {bare(z['low'])}"; cost = lambda z: r2(z["calls"] / c["scan"])
            if W == ALL:
                T["tab_free"].append(f"{sn} & {intc(c['partners'])} & {intc(c['scan'])} & {cell(n['SUPG, overall'])} & {cell(n['BARGAIN, overall'])} & {cost(n['SUPG, residual'])} & {cost(bar)} & {dec(one['recall'], 2)} & {dec(100 * one['low'], 1)} & {cost(one)}" + r" \\")
            T["tab_free_full"].append(f"{part if not i else ''} & {sn} & {intc(c['partners'])} & {c['below']} & {cell(n['SUPG, overall'])} & {cell(n['BARGAIN, overall'])} & {cell(n['exact test, overall'])} & {bare(n['exact test, overall']['selected_low'])} & {bare(n['exact test, overall']['predicted_low'])} & {cost(n['SUPG, overall'])} & {cost(n['BARGAIN, overall'])}" + r" \\")
        p = N[W, "perfect"]["rows"]; e = p["exact test, overall"]
        if W == ALL:
            T["tab_free"].append(f"perfect & {intc(N[W, 'perfect']['partners'])} & -- & {cell(p['SUPG, overall'])} & {cell(p['BARGAIN, overall'])} & -- & -- & -- & -- & --" + r" \\")
        T["tab_free_full"].append(f" & perfect & {intc(N[W, 'perfect']['partners'])} & -- & {cell(p['SUPG, overall'])} & {cell(p['BARGAIN, overall'])} & {cell(e)} & {bare(e['selected_low'])} & {bare(e['predicted_low'])} & -- & --" + r" \\"); T["tab_free_full"].append(r"\addlinespace")
    T["tab_free_full"].pop(); T["tab_free_cost"] = []
    for W, part in ((ALL, "all queries"), (HALF, "second half")):
        for i, (s, _, sn) in enumerate(SCORES):
            c = C[W, s]; f = lambda z: f"{dec(100 * z['low'], 1)} & {r2(z['calls'] / c['scan'])}"; T["tab_free_cost"].append(f"{part if not i else ''} & {sn} & " + " & ".join(f(c["rows"][m]) for m in (ONE, "cut, score", "list", "BARGAIN, x1", "BARGAIN, x2", "BARGAIN, x4")) + f" & {f(N[W, s]['rows']['SUPG, residual'])}" + r" \\")
        T["tab_free_cost"].append(r"\addlinespace")
    T["tab_free_cost"].pop(); assert all(round(C[W, s]["rows"][m]["calls"] / C[W, s]["scan"], 2) == 1 and C[W, s]["rows"][m]["low"] == 0 for W in (ALL, HALF) for s in sc for m in ("BARGAIN, x0.25", "BARGAIN, x0.5"))
    P1 = {z["score"]: z for z in load(R, "y_confirm/policies.json")["rows"] if z["workload"] == ALL and z["key"] == "name"}; o.add("FkFirstPartner", span([P1[s]["partners"] for s in sc], intc), "y_confirm/policies.json"); o.add("FkScanFirst", span([C[ALL, s]["scan"] / P1[s]["scan"] for s in sc], r2), C_)
    # ---- experiment 18
    L = {z["case"]: z for z in load(R, L_)["rows"]}; V = load(R, V_); T["tab_models"], T["tab_models_full"] = [], []; pairs = sum(z["pairs"] for z in L.values()); o.add("MlQuestions", intc(pairs), L_)
    for t, X, lab in CASE:
        z = L[t]; own = z["order: similarity"]; o.add(f"Ml{X}Partner", intc(z["partners"]), L_); o.add(f"Ml{X}Pairs", intc(z["pairs"]), L_); o.add(f"Ml{X}Scan", intc(z["scan"]), L_); o.add(f"Ml{X}Sim", intc(own["calls"]), L_)
        for i, (m, Y, name) in enumerate(MODEL):
            v = z["models"][m]["verifier"]; P = f"Ml{X}{Y}"; o.add(P + "No", pct(v["overlooked, hard"], 0 if v["overlooked, hard"] >= .1 else 1), L_); o.add(P + "Yes", pct(v["false yes"], 2), L_); o.add(P + "Rec", pct(v["recall"]), L_); o.add(P + "Low", pct(v["low"]), L_); o.add(P + "Wrong", pct(v["wrong"]), L_)
            a = z["models"][m].get("order"); head = f"{lab if not i else ''} & {name}"; cells = f"{dec(100 * v['overlooked, hard'], 1)} & {dec(100 * v['false yes'], 2)} & {r2(v['recall'])} & {bare(v['wrong'])}"
            if a:
                o.add(P + "Order", intc(a["calls"]), L_); o.add(P + "Ratio", r2(a["calls"] / own["calls"]), L_); o.add(P + "OrderLow", pct(a["low"], 1), L_)
                T["tab_models"].append(f"{head} & {intc(z['partners'])} & {cells} & {dec(a['recall'], 2)} & {dec(100 * a['low'], 1)} & {intc(a['calls'])} & {intc(own['calls'])} & {r2(a['calls'] / own['calls'])}" + r" \\")
            q = z["models"][m]; more = f"{r2(a['calls'] / own['calls'])} & " + " & ".join(f"{bare(q[n]['low'])} & {r2(q[n]['calls'] / z['scan'])}" for n in ("SUPG, overall", "BARGAIN, overall", "BARGAIN, residual")) if a else "-- & -- & -- & -- & -- & -- & --"
            T["tab_models_full"].append(f"{head} & {dec(100 * v['overlooked, easy'], 1) if t != 'abt' else '--'} & {cells} & {r2(v['calls'] / z['scan'])} & {more}" + r" \\")
        T["tab_models"].append(r"\addlinespace"); T["tab_models_full"].append(r"\addlinespace")
    T["tab_models"].pop(); T["tab_models_full"].pop(); two = [L[t]["models"][m] for t, _, _ in CASE for m, *_ in MODEL[:2]]; ver = [z["verifier"] for z in two]
    o.add("MlNo", span([v["overlooked, hard"] for v in ver], pct), L_); o.add("MlRec", span([v["recall"] for v in ver], pct), L_); o.add("MlWrong", span([v["wrong"] for v in ver], pct), L_); o.add("MlYes", span([v["false yes"] for v in ver], lambda x: pct(x, 2)), L_); o.add("MlOrderWorst", pct.up(max(z["order"]["low"] for z in two), 1), L_); r = list(V["H4"]["ratio"].values())
    o.add("MlRatio", span(r, r2), V_); o.add("MlRatioMedian", r2(np.median(r)), V_); o.add("MlRatioWins", WORD[sum(x < 1 for x in r)], V_); o.add("MlSaved", pct(1 - float(np.median(r))), V_); v = V["H5"]["short"].values(); o.add("MlOverLow", span(v, pct), V_); both = [L[t]["models"]["both say yes"]["verifier"] for t, *_ in CASE]; o.add("MlBothRec", span([v["recall"] for v in both], pct), L_); o.add("MlBothWrong", span([v["wrong"] for v in both], pct), L_); o.add("MlYesShort", span([v["false yes"] for v in ver], lambda x: pct(x, 1)), L_); o.add("MlBothLow", span([v["low"] for v in both], pct), L_)
    for m, Y, _ in MODEL[:2]:
        v = [L[t]["models"][m]["verifier"] for t, *_ in CASE]; o.add(f"Ml{Y}No", span([x["overlooked, hard"] for x in v], pct), L_); o.add(f"Ml{Y}Rec", span([x["recall"] for x in v], pct), L_); o.add(f"Ml{Y}Wrong", span([x["wrong"] for x in v], pct), L_)
    count = lambda m: sum(z["models"][m]["verifier"]["false yes, count"] for z in L.values()); o.add("MlQwenFalse", intc(count(MODEL[0][0])), L_); o.add("MlBothFalse", intc(count("both say yes")), L_)
    H5 = {tuple(k.split(", ")): x for k, x in V["H5"]["short"].items()}; odd = ("scholar", MODEL[0][0], "SUPG"); o.add("MlOverBar", span([x for k, x in H5.items() if k[2] == "BARGAIN"], pct), V_); o.add("MlOverSupg", span([x for k, x in H5.items() if k[2] == "SUPG" and k != odd], pct), V_); o.add("MlOddLow", pct(H5[odd], 1), V_)
    o.add("MlOddScan", r2(L["scholar"]["models"][MODEL[0][0]]["SUPG, overall"]["calls"] / L["scholar"]["scan"]), L_); assert sum(x <= .5 for x in H5.values()) == 2
    zero, other, gone, hits = 0, 0, 0, 0
    for t, *_ in CASE:
        q = np.load(R / f"l_confirm/questions_{t}.npz"); p = np.load(R / f"l_confirm/answers_qwen2.5_7b-instruct_{t}.npz")["p"][:, 0] == 0; h = ~q["easy"]; zero += int(p[h & ~q["partner"]].sum()); other += int((h & ~q["partner"]).sum()); gone += int(p[h & q["partner"]].sum()); hits += int((h & q["partner"]).sum())
    A_ = "l_confirm/answers_qwen2.5_7b-instruct_*.npz"; o.add("MlZeroOther", pct(zero / other), A_); o.add("MlZeroPartner", intc(gone), A_); o.add("MlZeroOf", intc(hits), A_)
    base = {z["case"]: z["order: similarity"]["calls"] for z in L.values()}; I = [z["here"]["calls"] / base[z["case"]] for z in load(R, "l_confirm/independent_check_ties.json")["rows"] if z["role"] == "order"]; o.add("MlTiesRatio", span(I, r2), "l_confirm/independent_check_ties.json"); o.add("MlTiesMedian", r2(np.median(I)), "l_confirm/independent_check_ties.json")
    # ---- numbers of older experiments that the text now names, and one more row in the table of targets
    Z = {(z["workload"], z["key"], z["score"]): z for z in load(R, "z_confirm/methods.json")["rows"]}; o.add("BarDaResFirst", span([Z["DBLP-ACM", "name", s]["rows"]["BARGAIN, overall, own"]["recall"] for s in sc], r2), "z_confirm/methods.json")
    top = lambda v: bare(min(v)) if bare(min(v)) == pct.up(max(v)).replace(r"\%", "") else f"{bare(min(v))}--{pct.up(max(v)).replace(chr(92) + '%', '')}"; n, c = [N[ALL, s]["rows"] for s in sc], [C[ALL, s] for s in sc]; p = N[ALL, "perfect"]["rows"]; low = lambda m: top([z[m]["low"] for z in n]); own = lambda m: top([z["rows"][m]["low"] for z in c])
    draws = [z["budget"] * (z["right"] + z["partners"]) / (z["pairs"] + links) for z in c]; row = f" & free & {r2(np.mean([z['pi'] for z in c]))} & {intc(min(draws))}--{intc(max(draws))} & {top([z['exact test, overall']['predicted_low'] for z in n])} & {low('BARGAIN, overall')} & {low('SUPG, overall')} & {bare(p['BARGAIN, overall']['low'])} & {bare(p['SUPG, overall']['low'])} & {own('BARGAIN, x1')} & {low('SUPG, residual')} & {own('list')} & {own(ONE)}" + r" \\"
    i = next(i for i, x in enumerate(T["tab_methods"]) if x.startswith("DBLP--Sch.")); T["tab_methods"].insert(i + 1, row)
    o.free = [(s[2], C[ALL, s[0]]["pi"], N[ALL, s[0]]["rows"]["SUPG, overall"]["overall"], N[ALL, s[0]]["rows"]["SUPG, overall"]["low"], C[ALL, s[0]]["rows"][ONE]["low"]) for s in SCORES]
    # ---- the table of advice
    P = {(z["workload"], z["key"], z["score"]): z for z in load(R, "y_confirm/policies.json")["rows"]}; S = {(z["workload"], z["key"], z["score"]): z for z in load(R, "y_confirm/supg.json")["rows"]}; Q = {(z["workload"], z["key"], z["score"]): z for z in load(R, "q_confirm/more.json")["rows"]}; names = {s: n for s, _, n in SCORES}; T["tab_advice"] = []
    for lab, c, k, s, best in (("DBLP--Sch.", ALL, "free", "tfidf", "one cut"), ("DBLP--Sch.", ALL, "free", "learned", "one cut"), ("DBLP--Sch.", ALL, "rare", "learned", "scan: little to save"), ("DBLP--ACM", "DBLP-ACM", "name", "tfidf", "scan: few questions"), ("Amazon--G.", "Amazon-Google", "rare", "trigram", "one cut"), ("Amazon--G.", "Amazon-Google", "rare", "learned", "list, one cut")):
        if k == "free":
            z, m = C[c, s], N[c, s]["rows"]; v = z["partners"], m["SUPG, overall"]["low"], m["BARGAIN, overall"]["low"], z["scan"], z["rows"]["list"]["calls"], z["rows"][ONE]["calls"]
        else:
            z = P[c, k, s]; v = z["partners"], S[c, k, s]["overall, public code"]["low"], Z[c, k, s]["rows"]["BARGAIN, overall, own"]["low"], z["scan"], z["policies"]["residual0.95"]["calls"], Q[c, k, s]["rows"][ONE]["calls"]
        cheapest = min(("scan", v[3]), ("list", v[4]), ("one cut", v[5]), key=lambda x: x[1])[0]; assert cheapest in best or best.startswith("scan")
        T["tab_advice"].append(f"{lab}, {names[s]} & {dict(free='free', rare='further', name='first')[k]} & {intc(v[0])} & {pct(v[1])} & {pct(v[2])} & {intc(v[3])} & {intc(v[4])} & {intc(v[5])} & {best}" + r" \\")
    # ---- mean recall behind Fig. 2 and Section 5.2: both methods with an overall target, every score
    T["tab_recall_all"] = []; label = {"DBLP-ACM": "DBLP--ACM", ALL: "DBLP--Sch.", "Amazon-Google": "Amazon--G.", "Abt-Buy": "Abt--Buy"}
    for w in ("Amazon-Google", "DBLP-ACM", ALL, "Abt-Buy"):
        for k in ("name", "rare"):
            v = [(S.get((w, k, s)), Z.get((w, k, s))) for s in sc]
            if not all(a and b and "overall, public code" in a for a, b in v):
                continue
            a, b = [x["overall, public code"] for x, _ in v], [x["rows"]["BARGAIN, overall, own"] for _, x in v]; f = lambda x: f"{dec(x['recall'], 2)} ({bare(x['low'])})"
            T["tab_recall_all"].append(f"{label[w]} & {'first' if k == 'name' else 'further'} & SUPG & " + " & ".join(map(f, a)) + r" \\"); T["tab_recall_all"].append(" & & BARGAIN & " + " & ".join(map(f, b)) + r" \\")
        T["tab_recall_all"].append(r"\addlinespace")
    T["tab_recall_all"].pop()
