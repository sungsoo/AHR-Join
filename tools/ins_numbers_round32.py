"""Numbers asked for by the reviews of round 32. Called by make_ins_numbers; reads only result files."""
from __future__ import annotations

import numpy as np

from ins_numbers_round25 import PAIRS, SCORES, WORD

M_, C_, Z_, S_, P_ = "q_confirm/more.json", "q_confirm/cuts.json", "z_confirm/methods.json", "y_confirm/supg.json", "y_confirm/policies.json"
H_, E_ = "q_confirm/same_records.json", "q_confirm/every_partner.json"
B = "BARGAIN, score, x"


def add_all(R, o, T, load, dec, pct, intc):
    by = lambda f: {(z["workload"], z["key"], z["score"]): z for z in load(R, f)["rows"]}; M, C, Z, S, P = by(M_), by(C_), by(Z_), by(S_), by(P_); ks = [k for k in M if M[k]["status"] == "sampled"]; med = lambda v: dec(float(np.median(v)), 2)
    span = lambda v, f, d=" to ", up=None: f"{f(min(v))}{d}{(up or f)(max(v))}"; one = lambda k: M[k]["rows"]["cut, mixed"]["calls"]
    # ---- each method with the cheapest score for each pair and key
    short = {c: n.replace("Scholar", "Sch.").replace("Google", "G.") for _, c, n in PAIRS}; T["tab_cheapest"] = []; ratio = {"Scan": [], "Bar": [], "Best": []}; win, dear = {}, []
    for s in dict.fromkeys(k[:2] for k in ks):
        v = [k for k in ks if k[:2] == s]; win[s] = min(v, key=one)[2]; a, b, c = min(map(one, v)), min(M[k]["scan"] for k in v), min(C[k]["rows"][B + "1"]["calls"] for k in v); d = min(C[k]["rows"][B + x]["calls"] for k in v for x in ("0.25", "0.5", "1", "2", "4")); u = min(S[k]["residual, public code"]["calls"] for k in v); w = min(M[k]["rows"]["list"]["calls"] for k in v); assert a < min(b, c, d, u); dear.append(a > w)
        for n, x in (("Scan", b), ("Bar", c), ("Best", d)):
            ratio[n].append(a / x)
        T["tab_cheapest"].append(f"{short[s[0]]}, {'first' if s[1] == 'name' else 'further'} & {dec(float(np.mean([M[k]['pi'] for k in v])), 2)} & {intc(a)} & {intc(w)} & {intc(b)} & {intc(c)} & {intc(d)} & {intc(u)} & {dec(a / b, 2)} & {dec(a / c, 2)} & {dec(a / d, 2)}" + r" \\")
    for n, v in ratio.items():
        assert max(v) < 1; o.add(f"CC{n}", med(v), M_); o.add(f"CC{n}Min", dec(min(v), 2), M_); o.add(f"CC{n}Max", dec(max(v), 2), M_)
    o.add("CCListWins", WORD[sum(dear)], M_); o.add("CCScanPct", pct(float(np.median(ratio["Scan"]))), M_); o.add("CCSettings", WORD[len(ratio["Scan"])], M_)
    pick = [min((k for k in ks if k[:2] == s), key=lambda k: C[k]["pairs"]) for s in dict.fromkeys(k[:2] for k in ks)]; same = med([one(k) / M[k]["scan"] for k in pick]); assert same == med(ratio["Scan"]); o.add("CCPicked", same, C_)
    N_ = "z_confirm/negative_bounds.json"; q = [z for z in load(R, N_)["rows"] if z["status"] == "sampled"]; n0, n1 = ([z for z in q if z[x] > .05] for x in ("low_zero", "low_all")); assert len(q) == len(ks); o.add("NegZero", str(len(n0)), N_); o.add("NegAll", str(len(n1)), N_); o.add("NegAllAb", str(sum(z["workload"] == "Abt-Buy" for z in n1)), N_); o.add("NegAllWorst", pct.up(max(z["low_all"] for z in q)), N_); assert not any(z["low_all_or_zero"] > .05 for z in q); o.add("NegBothWorst", pct.up(max(z["low_all_or_zero"] for z in q), 1), N_); o.add("NegAbZero", pct(min(z["exactly_zero"] for z in q if z["workload"] == "Abt-Buy")), N_); assert {(z["workload"], z["key"], z["score"]) for z in n1} <= {(z["workload"], z["key"], z["score"]) for z in n0}
    # ---- strong keys, other label budgets, versions of SUPG
    st = [k for k in ks if P[k]["pi"] >= .6]; o.add("StrongCut", med([one(k) / M[k]["scan"] for k in st]), M_); o.add("StrongCases", str(len(st)), P_)
    rel = lambda x: [C[k]["rows"][B + x]["calls"] / C[k]["scan"] for k in ks]; o.add("BarBudgetMin", min(med(rel(x)) for x in ("0.25", "0.5", "1", "2", "4")), C_); o.add("BarBudgetMax", max(med(rel(x)) for x in ("0.25", "0.5", "1", "2", "4")), C_)
    every = lambda n: sum(Z[k]["rows"][n]["all_pairs"] > .5 for k in ks); o.add("SupgEvery", str(every("SUPG, similarity, public code, residual, own")), Z_)
    f = "SUPG, similarity, formulas, overall, own"; v = [Z["DBLP-ACM", "name", s[0]]["rows"][f]["low"] for s in SCORES]; o.add("DaFormLow", span(v, pct), Z_)
    lst = lambda k: P[k]["policies"]["residual0.95"]["calls"]; rows = lambda D, get: [(get(D[k]), k) for k in ks]
    for lab, after, D, get in (("SUPG residual, formulas", "SUPG, residual", Z, lambda z: z["rows"]["SUPG, similarity, formulas, residual, own"]), ("BARGAIN residual, $2\\times$ labels", "BARGAIN, residual", C, lambda z: z["rows"][B + "2"])):
        q = rows(D, get); r = [x["calls"] / P[k]["scan"] for x, k in q]; y = [x["calls"] / lst(k) for x, k in q]
        for t in ("tab_policies", "tab_policies_full"):
            i = next(i for i, x in enumerate(T[t]) if x.startswith(after + " &")); T[t].insert(i + 1, f"{lab} & {sum(x['low'] > .05 for x, _ in q)} & {pct.up(max(x['low'] for x, _ in q), 1).replace('.0', '')} & {dec(min(x['p05'] for x, _ in q))} & 0 & {med(r)} & {dec(max(r), 2)} & {med(y)}" + r" \\")
    c = lambda g: [P[k]["policies"][g] for k in ks]; o.add("RefListShort", WORD[sum(x["low"] + 1 - x["certified"] > .05 for x in c("residual0.95"))], P_); o.add("RefEightShort", str(sum(x["low"] + 1 - x["certified"] > .05 for x in c("overall0.98"))), P_)
    o.add("CertEight", str(sum(x["certified"] > 0 for x in c("overall0.98"))), P_); o.add("CertNine", str(sum(x["certified"] > 0 for x in c("overall0.99"))), P_)
    # ---- label budgets of the two keys
    for N, w in (("Ds", "DBLP-Scholar"), ("Ag", "Amazon-Google")):
        v = [Z[w, "rare", s[0]]["budget"] / Z[w, "rare", s[0]]["first_key_budget"] for s in SCORES]; o.add(f"Budget{N}", span(v, lambda x: f"{x:.1f}"), Z_)
    # ---- the same records behind both keys
    H = {(z["workload"], z["score"]): z for z in load(R, H_)["rows"]}; T["tab_same"] = []
    for N, w in (("Ds", "DBLP-Scholar"), ("Ag", "Amazon-Google"), ("Ab", "Abt-Buy"), ("Da", "DBLP-ACM")):
        z = [H[w, s[0]] for s in SCORES]; o.add(f"Same{N}Partner", span([x["partners_further"] for x in z], intc), H_)
        for m, name in (("Supg", "SUPG, overall"), ("Bar", "BARGAIN, overall"), ("Cut", "one cut"), ("SupgRes", "SUPG, residual"), ("BarRes", "BARGAIN, residual")):
            q = [x["rows"][name] for x in z]; o.add(f"Same{N}{m}Low", span([x["low_hard"] for x in q], pct), H_); o.add(f"Same{N}{m}Rec", span([x["recall_hard"] for x in q], lambda x: dec(x, 2)), H_)
        for s in SCORES:
            x = H[w, s[0]]; k = (w, "rare", s[0]); r = x["rows"]; g = lambda n: f"{dec(r[n]['recall_hard'])} & {100 * r[n]['low_hard']:.0f}"; fur = lambda t: f"{dec(t['recall'])} & {100 * t['low']:.0f}" if t else "-- & --"; ok = k in ks
            T["tab_same"].append(f"{short[w] if s is SCORES[0] else ''} & {s[2]} & {x['partners_further']} & {g('SUPG, overall')} & {fur(S[k]['overall, public code'] if ok else None)} & {g('BARGAIN, overall')} & {fur(Z[k]['rows']['BARGAIN, overall, own'] if ok else None)} & {g('one cut')} & {fur(M[k]['rows']['cut, mixed'] if ok else None)}" + r" \\")
        T["tab_same"].append(r"\addlinespace")
    T["tab_same"].pop()
    # ---- every residual partner, also below the floor; the price of the target alone
    E = by(E_); e = [E[k] for k in ks]; low = [z["rows"]["residual"]["low_every"] for z in e]; o.add("EveryUnsafe", str(sum(x > .05 for x in low)), E_); scan = {k for k, z in zip(ks, e) if z["scan_recall_every"] < .95}; o.add("EveryLeastSupg", str(sum(S[k]["overall, public code"]["low"] > .05 or k in scan for k in ks)), E_); o.add("EveryLeastBar", str(sum(Z[k]["rows"]["BARGAIN, overall, own"]["low"] > .05 or k in scan for k in ks)), E_); o.add("EveryScan", WORD[sum(z["scan_recall_every"] < .95 for z in e)], E_); o.add("EveryShareMax", pct(max(z["below_z0"] / (z["partners"] + z["below_z0"]) for z in e)), E_)
    a, b = ([z["rows"][g]["calls"] / z["scan"] for z in e] for g in ("residual", "overall")); o.add("PriceRes", med(a), E_); o.add("PriceOver", med(b), E_); o.add("PriceRatio", med([x / y for x, y in zip(a, b)]), E_); o.add("PriceRatioMax", f"{max(x / y for x, y in zip(a, b)):.1f}", E_); o.add("PriceOverUnsafe", str(sum(z["rows"]["overall"]["low"] > .05 for z in e)), E_)
    T["tab_every"] = [f"{short[z['workload']] if s0 else ''} & {'first' if z['key'] == 'name' else 'further'} & {dict((x[0], x[2]) for x in SCORES)[z['score']]} & {intc(z['partners'])} & {intc(z['below_z0'])} & {dec(z['scan_recall_every'])} & {100 * z['rows']['residual']['low_every']:.1f} & {dec(z['rows']['residual']['calls'] / z['scan'], 2)} & {100 * z['rows']['overall']['low']:.1f} & {dec(z['rows']['overall']['calls'] / z['scan'], 2)}" + r" \\" for z, s0 in ((z, i == 0 or e[i - 1]["workload"] != z["workload"]) for i, z in enumerate(e))]
    # ---- abstract: mean recall on DBLP--ACM behind title and year, both published methods
    v = [f(("DBLP-ACM", "name", s[0])) for s in SCORES for f in (lambda k: S[k]["overall, public code"]["recall"], lambda k: Z[k]["rows"]["BARGAIN, overall, own"]["recall"])]; o.add("TwoDaRecMin", pct(min(v)), Z_); o.add("TwoDaRecMax", pct(max(v)), S_)
    v = [S["DBLP-Scholar", "rare", s[0]]["overall, public code"]["recall"] for s in SCORES]; o.add("RareSupgRec", span(v, lambda x: dec(x, 2)), S_)
    q = [k for k in st if E[k]["rows"]]; o.add("PriceStrong", med([E[k]["rows"]["residual"]["calls"] / E[k]["rows"]["overall"]["calls"] for k in q]), E_)
    # ---- numbers of older plans that the text now names
    val = {n: v for n, v, _ in o.rows}; f = lambda n: float(val[n].replace(",", "")); r = [f(f"SF{p}FloorLowCalls") / f(f"SF{p}BaseCalls") for p in ("Da", "Ds", "Ag")]; o.add("FloorCost", f"{min(r):.1f} to {max(r):.1f}", "s_confirm/natural.json"); o.add("FloorGain", str(int(max(f(f"SF{p}BaseBelow") - f(f"SF{p}FloorLowBelow") for p in ("Da", "Ds", "Ag")))), "s_confirm/natural.json")
    o.add("FloorAbCost", pct(f("SFAbFloorLowCalls") / f("SFAbBaseCalls") - 1), "s_confirm/natural.json"); o.add("FloorAbGain", str(int(f("SFAbBaseBelow") - f("SFAbFloorLowBelow"))), "s_confirm/natural.json"); o.add("SkDearer", pct(f("SkCalls") / f("SkOwnCalls") - 1), "delivered/scholar_key.json")
    j = load(R, "n_confirm/judgement.json")["estimates"]["H3"]; o.add("HypHalf", dec(max(x["mean"] for x in j.values()), 2), "n_confirm/judgement.json"); j = load(R, "v_confirm/judgement.json")["estimates"]["H2"]; o.add("HypMore", dec(max(x["mean"] for x in j.values())), "v_confirm/judgement.json")
    o.add("QuantileChange", dec.up(max(x["largest_change"] for x in load(R, "y_confirm/quantile_check.json").values())), "y_confirm/quantile_check.json")
