"""Numbers asked for by the reviews of round 38: what one cut saves, the adaptive variant of BARGAIN, SUPG with more budgets, partners below the floor behind the free keys. Called last by make_ins_numbers; reads only result files."""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

import numpy as np

from ins_numbers_round25 import SCORES, WORD

RC, VA, NO, EN, RU = "h_confirm/residual_costs.json", "h_confirm/variants.json", "h_confirm/notes.json", "h_confirm/engine_large.json", "l_confirm/rules.json"
ALL, HALF = "DBLP-Scholar", "DBLP-Scholar, second half"; NAMES = {"Amazon-Google": "Amazon--G.", "DBLP-ACM": "DBLP--ACM", ALL: "DBLP--Sch.", "Abt-Buy": "Abt--Buy", HALF: "second half"}; KEY = {"name": "first", "rare": "further", "free": "free"}
A = "BARGAIN .02, {}, x{}"


def add_all(R, o, T, load, dec, pct, intc):
    r2 = lambda x: dec(float(x), 2); bare = lambda x, nd=0: pct(x, nd).replace(r"\%", ""); by = lambda f: {(z["workload"], z["key"], z["score"]): z for z in load(R, f)["rows"]}; sc = [s[0] for s in SCORES]; nm = {s: n for s, _, n in SCORES} | {"perfect": "perfect"}
    span = lambda v, f, d=" to ", up=None: f"{f(min(v))}{d}{(up or f)(max(v))}" if f(min(v)) != (up or f)(max(v)) else f(min(v)); top = lambda v: bare(min(v)) if bare(min(v)) == pct.up(max(v)).replace(r"\%", "") else f"{bare(min(v))}--{pct.up(max(v)).replace(chr(92) + '%', '')}"; num = lambda n: WORD.get(n, str(n)) if isinstance(WORD, dict) else (WORD[n] if n < len(WORD) else str(n))
    new_ = ("tab_saving", "tab_saving_all", "tab_adaptive", "tab_adaptive_all", "tab_supg_five", "tab_delivered", "tab_model_rules"); assert not any(t in T for t in new_)                   # no older table may be overwritten
    C, V, D, M = by(RC), by(VA), by("z_confirm/dense.json"), by("q_confirm/more.json"); H = {z["score"]: z for z in load(R, "h_confirm/cuts.json")["rows"] if z["workload"] == ALL}; N = {z["score"]: z for z in load(R, "h_confirm/methods.json")["rows"] if z["workload"] == ALL}; cut = "cut, mixed"
    nat = [k for k in C if k[1] != "free" and C[k]["status"] == "sampled"]; sets = list(dict.fromkeys(k[:2] for k in nat)); assert len(nat) == 35 and len(sets) == 7
    H2 = {z["score"]: z for z in load(R, "h_confirm/cuts.json")["rows"] if z["workload"] == HALF}                      # costs from the runs of the tables before; the new runs give only the queries opened and the shares below the floor
    for k in [*nat, *(q for q in C if q[1] == "free")]:
        q = M[k]["rows"][cut]["calls"] if k[1] != "free" else (H if k[0] == ALL else H2)[k[2]]["rows"][cut]["calls"]; assert abs(q / C[k]["calls"] - 1) < .09, k; C[k] = C[k] | {"calls": q, "calls_residual": q - C[k]["key_questions"]}
    # ---- what one cut saves: the cheapest score for the scan and for one cut in every case
    rows = []
    for w, k in [*sets, (ALL, "free")]:
        z = [C[w, k, s] for s in sc if (w, k, s) in nat or k == "free"]; a, b = min(z, key=lambda q: q["calls"]), min(z, key=lambda q: q["scan"]); c, d = min(z, key=lambda q: q["calls_residual"]), min(z, key=lambda q: q["scan_residual"]); u = min(z, key=lambda q: q["records"])
        rows.append((d["scan_residual"] / d["partners"], NAMES[w], KEY[k], span([q["partners"] for q in z], intc, "--"), b["scan"], a["calls"], a["calls"] / b["scan"], c["calls_residual"] / d["scan_residual"], a["records"] / a["scan_records"], k))
    rows.sort(key=lambda x: -x[0]); T["tab_saving"] = [f"{n} & {k} & {p} & {intc(q) if q >= 9.5 else f'{q:.1f}'} & {intc(s)} & {intc(c)} & {r2(x)} & {r2(y)} & {r2(z)}" + r" \\" for q, n, k, p, s, c, x, y, z, _ in rows]
    seven = [x for x in rows if x[-1] != "free"]; free = next(x for x in rows if x[-1] == "free"); old = dict((n, v) for n, v, _ in o.rows); assert (r2(np.median([x[6] for x in seven])), r2(min(x[6] for x in seven)), r2(max(x[6] for x in seven))) == (old["CCScan"], old["CCScanMin"], old["CCScanMax"]), [x[1:] for x in seven]
    o.add("RnSevenScan", span([x[6] for x in seven], r2), RC); o.add("RnSevenPct", f"{bare(min(x[6] for x in seven))}\\% to {bare(max(x[6] for x in seven))}\\%", RC); o.add("RnSevenRes", span([x[7] for x in seven], r2), RC); o.add("RnSevenResMed", r2(np.median([x[7] for x in seven])), RC); o.add("RnFreePct", pct(free[6]), RC); o.add("RnFreeScan", r2(free[6]), RC); assert r2(free[6]) == r2(H["learned"]["rows"][cut]["calls"] / H["learned"]["scan"])
    many, few = [x for x in rows if x[0] >= 10], [x for x in rows if x[0] < 10]; o.add("RnManyRes", span([x[7] for x in many], r2), RC); o.add("RnFewRes", span([x[7] for x in few], r2), RC); o.add("RnManyPer", f"{intc(min(x[0] for x in many))} to {intc(max(x[0] for x in many))}", RC); o.add("RnFewPer", f"{min(x[0] for x in few):.1f} to {max(x[0] for x in few):.1f}", RC); assert max(x[7] for x in many) < min(x[7] for x in few)
    o.add("RnRecords", span([x[8] for x in rows], r2), RC); o.add("RnRecordsFree", r2(free[8]), RC); q = [C[k]["records"] / C[k]["scan_records"] for k in [*nat, *(k for k in C if k[1] == "free")]]; o.add("RnRecordsAll", span(q, r2), RC); o.add("RnRecordsMed", r2(np.median(q)), RC)
    v = [C[k]["calls_residual"] / C[k]["scan_residual"] for k in nat]; o.add("RnAllResMed", r2(np.median(v)), RC)
    dear = [s for s in sc if s != "learned" and H[s]["rows"][cut]["calls"] > H["learned"]["scan"]]; assert len(dear) == 4; o.add("RnOthersMin", intc(min(H[s]["rows"][cut]["calls"] for s in dear)), "h_confirm/cuts.json"); lea = N["learned"]["rows"]; o.add("RnOverCost", span([lea[m]["calls"] / H["learned"]["scan"] for m in ("SUPG, overall", "BARGAIN, overall")], r2), "h_confirm/methods.json"); f = [H["learned"]["rows"][cut]["calls"] / lea[m]["calls"] for m in ("SUPG, overall", "BARGAIN, overall")]; o.add("RnSafePrice", f"{min(f):.1f} to {max(f):.1f}", "h_confirm/cuts.json")
    # ---- all residual partners, also those below the floor, behind the free keys; both rules for ties of partners
    fr = [C[ALL, "free", s] for s in sc]; o.add("RnFreeEvery", span([z["low_every"] for z in fr], lambda x: pct(x, 1)), RC); o.add("RnFreeEverySplit", span([z["low_every_split"] for z in fr], lambda x: pct(x, 1)), RC); o.add("RnFreeEveryUnsafe", num(sum(max(z["low_every"], z["low_every_split"]) > .05 for z in fr)), RC); l = C[ALL, "free", "learned"]; o.add("RnFreeEveryLea", pct(l["low_every"], 1), RC); o.add("RnFreeEveryLeaSplit", pct(l["low_every_split"], 1), RC)
    o.add("RnFreeBelow", intc(l["below_z0"]), RC); o.add("RnFreeResidual", intc(l["residual"]), RC); bad = .05 * (l["partners"] + l["below_z0"]) / l["residual"]; o.add("RnFloorCheck", intc(round(3 / bad, -2)), RC); T["tab_saving_all"] = []; last = None
    for k in [*nat, *((w, "free", s) for w in (ALL, HALF) for s in sc)]:
        z = C[k]; head = k[:2]; T["tab_saving_all"].append(f"{(NAMES[k[0]] + ', ' + KEY[k[1]]) if head != last else ''} & {nm[k[2]]} & {intc(z['partners'])} & {intc(z['below_z0'])} & {z['scan_residual'] / z['partners']:,.1f} & {r2(z['calls'] / z['scan'])} & {r2(z['calls_residual'] / z['scan_residual'])} & {r2(z['records'] / z['scan_records'])} & {bare(z['low'], 1)} & {bare(z['low_every'], 1)} & {bare(z['low_every_split'], 1)}".replace(",", "{,}") .replace("{,} f", ", f")+ r" \\"); last = head
    # ---- BARGAIN with an adaptive sample (beta = .02)
    five = [V[ALL, "free", s] for s in sc]; per = V[ALL, "free", "perfect"]
    for X, g in (("Over", "overall"), ("Res", "residual")):
        for b, B in (("0.01", "Tiny"), ("0.1", "Tenth"), ("1", "")):
            z = [q["rows"][A.format(g, b)] for q in five]; o.add(f"RnA{X}{B}Low", span([q["low"] for q in z], pct), VA); o.add(f"RnA{X}{B}Unsafe", num(sum(q["low"] > .05 for q in z)), VA); o.add(f"RnA{X}{B}PerfLow", pct(per["rows"][A.format(g, b)]["low"]), VA); o.add(f"RnA{X}{B}Scan", span([q["calls"] / c["scan"] for q, c in zip(z, five)], r2), VA)
        for s, S, _ in SCORES:
            q = V[ALL, "free", s]["rows"][A.format(g, "1")]; o.add(f"RnA{X}{S}Low", pct(q["low"]), VA); o.add(f"RnA{X}{S}Calls", intc(q["calls"]), VA); o.add(f"RnA{X}{S}Region", pct(q["partners_in_region"]), VA)
    o.add("RnARegionShort", pct.up(max(q["rows"][A.format(g, "1")]["short_in_region"] for q in five for g in ("overall", "residual")), 1), VA); st_ = [V[ALL, "free", s]["rows"] for s in ("jaccard", "tfidf", "trigram")]; o.add("RnAStringRegion", span([q[A.format("residual", "1")]["partners_in_region"] for q in st_], lambda x: pct(x, 1)), VA); o.add("RnAStringOver", pct.up(max(q[A.format("overall", "1")]["low"] for q in st_)), VA); o.add("RnAStringTenth", pct(max(q[A.format("overall", "0.1")]["low"] for q in st_)), VA)
    ok = [q for q in five if q["rows"][A.format("residual", "1")]["low"] <= .05]; o.add("RnASafe", num(len(ok)), VA); o.add("RnASafeCalls", span([q["rows"][A.format("residual", "1")]["calls"] for q in ok], intc), VA) if ok else None
    n35 = [k for k in V if k[1] != "free" and k[2] != "perfect" and V[k]["status"] == "sampled"]; assert len(n35) == 35 and set(n35) == set(nat); a = {k: D[k]["rows"]["residual"] for k in n35}; one = lambda k: M[k]["rows"][cut]["calls"]; safe = [k for k in n35 if a[k]["low"] <= .05]; cheap = [k for k in n35 if a[k]["calls"] < one(k)]
    o.add("RnADSafe", num(len(safe)), "z_confirm/dense.json"); o.add("RnADSafeCheaper", num(sum(k in cheap for k in safe)), "z_confirm/dense.json"); o.add("RnADCheaper", num(len(cheap)), "z_confirm/dense.json"); o.add("RnADMedian", r2(np.median([a[k]["calls"] / M[k]["scan"] for k in n35])), "z_confirm/dense.json"); o.add("RnADBest", r2(min(a[k]["calls"] / one(k) for k in safe)), "z_confirm/dense.json")
    o.add("RnADOverUnsafe", num(sum(D[k]["rows"]["overall"]["low"] > .05 for k in n35)), "z_confirm/dense.json"); o.add("RnADOverUnsafeTenth", num(sum(V[k]["rows"][A.format("overall", "0.1")]["low"] > .05 for k in n35)), VA)
    T["tab_adaptive"] = []; last = None
    for w in (ALL, HALF):
        for s in (*sc, "perfect"):
            z = V[w, "free", s]; q = z["rows"]; pair = lambda g, b: f"{bare(q[A.format(g, b)]['low'])} & " + (r2(q[A.format(g, b)]["calls"] / z["scan"]) if s != "perfect" else "--"); g1 = q[A.format("residual", "1")]
            T["tab_adaptive"].append(f"{('all queries' if w == ALL else 'second half') if w != last else ''} & {nm[s]} & " + " & ".join(pair(g, b) for g in ("overall", "residual") for b in ("0.01", "0.1", "1")) + f" & {intc(z['budget'])} & {intc(g1['labels_paid'])} & {r2(g1['partners_in_region'])}" + r" \\"); last = w
        T["tab_adaptive"].append(r"\addlinespace")
    late = {k: V[k]["rows"][A.format("residual", "1")] for k in n35}; ok2 = [k for k in n35 if late[k]["low"] <= .05]; o.add("RnANewUnsafe", num(35 - len(ok2)), VA); o.add("RnANewSafe", num(len(ok2)), VA); o.add("RnANewSafeCheaper", num(sum(late[k]["calls"] < one(k) for k in ok2)), VA); o.add("RnANewOver", num(sum(V[k]["rows"][A.format("overall", "1")]["low"] > .05 for k in n35)), VA)      # the new runs of the supplementary table, next to the earlier ones of dense.json
    T["tab_adaptive"].pop(); T["tab_adaptive_all"] = []; last = None
    for k in [q for h in sets for q in [(*h, s) for s in (*sc, "perfect")] if q in V and V[q]["status"] == "sampled"]:
        z = V[k]; q = z["rows"]; pair = lambda g, b: f"{bare(q[A.format(g, b)]['low'])} & " + (r2(q[A.format(g, b)]["calls"] / z["scan"]) if k[2] != "perfect" else "--"); T["tab_adaptive_all"].append(f"{(NAMES[k[0]] + ', ' + KEY[k[1]]) if k[:2] != last else ''} & {nm[k[2]]} & " + " & ".join(pair(g, b) for g in ("overall", "residual") for b in ("0.1", "1")) + f" & {r2(q[A.format('residual', '1')]['partners_in_region'])}" + r" \\"); last = k[:2]
    # ---- SUPG aimed at the residual, five label budgets
    F = ("0.25", "0.5", "1", "2", "4"); S = lambda k, f: V[k]["rows"][f"SUPG, residual, x{f}"]; T["tab_supg_five"] = []; last = None
    for k in [(w, "free", s) for w in (ALL, HALF) for s in sc] + n35:
        T["tab_supg_five"].append(f"{(NAMES[k[0]] + ', ' + KEY[k[1]]) if k[:2] != last else ''} & {nm[k[2]]} & " + " & ".join(f"{bare(S(k, f)['low'])} & {r2(S(k, f)['calls'] / V[k]['scan'])}" for f in F) + f" & {r2(C[k]['calls'] / C[k]['scan'])}" + r" \\"); last = k[:2]
    fk = [(ALL, "free", s) for s in sc]; best = {k: min((S(k, f)["calls"] for f in F)) for k in [*fk, *n35]}; o.add("RnSupgWins", num(sum(best[k] < C[k]["calls"] for k in n35)), VA); o.add("RnSupgFreeWins", num(sum(best[k] < C[k]["calls"] for k in fk)), VA); o.add("RnSupgBestRatio", r2(np.median([C[k]["calls"] / best[k] for k in n35])), VA); o.add("RnSupgFreeRatio", span([C[k]["calls"] / best[k] for k in fk], r2), VA); o.add("RnSupgEach", span([sum(C[k]["calls"] < S(k, f)["calls"] for k in n35) for f in F], str), VA); o.add("RnSupgFreeEach", span([sum(C[k]["calls"] < S(k, f)["calls"] for k in fk) for f in F], num), VA); o.add("RnSupgWorst", pct.up(max(S(k, f)["low"] for k in [*fk, *n35] for f in F), 1), VA); o.add("RnSupgFull", span([S(k, "1")["all_pairs"] for k in fk], pct), VA); o.add("RnSupgLeaBest", r2(best[ALL, "free", "learned"] / V[ALL, "free", "learned"]["scan"]), VA)
    # ---- Table 1 of the paper: methods as rows, scores as columns
    small = lambda x: "$<$.01" if x < .005 else r2(x)
    supg, bar = (lambda s, g: N[s]["rows"][f"SUPG, {g}"]), (lambda s, g: N[s]["rows"]["BARGAIN, overall"] if g == "overall" else H[s]["rows"]["BARGAIN, x1"]); ada = lambda s, g: V[ALL, "free", s]["rows"][A.format(g, "1")]; up = lambda x: pct.up(x).replace(r"\%", ""); cell = lambda z, s: f"{up(z['low'])} & {small(z['calls'] / H[s]['scan'])}"; two = lambda f: " & ".join(r"\multicolumn{2}{c}{" + f(s) + "}" for s in sc)
    T["tab_free"] = [f"Partners & {two(lambda s: intc(H[s]['partners']) + ' / ' + intc(H[s]['below']))} & {intc(N['perfect']['partners'])}" + r" \\", f"Scan, questions & {two(lambda s: f'{H[s]["scan"] / 1e6:.2f}~M' if H[s]['scan'] > 1e6 else intc(H[s]['scan']))} & --" + r" \\", r"\addlinespace", r"\multicolumn{12}{@{}l}{\emph{Target for the whole result}} \\"]
    line = lambda n, f, g, p: f"\\quad {n} & " + " & ".join(cell(f(s, g), s) for s in sc) + f" & {p}" + r" \\"; pf = lambda m: up(N["perfect"]["rows"][m]["low"])
    T["tab_free"] += [line("SUPG", supg, "overall", pf("SUPG, overall")), line("BARGAIN-U", bar, "overall", pf("BARGAIN, overall")), line("BARGAIN-A", ada, "overall", up(per["rows"][A.format("overall", "1")]["low"])), r"\addlinespace", r"\multicolumn{12}{@{}l}{\emph{Target for the residual}} \\", line("SUPG", supg, "residual", pf("SUPG, residual")), line("BARGAIN-U", bar, "residual", pf("BARGAIN, residual")), line("BARGAIN-A", ada, "residual", up(per["rows"][A.format("residual", "1")]["low"])), line("\\sys, one cut", lambda s, g: H[s]["rows"][cut], "", "--")]
    # ---- Table 2 of the paper: the adaptive variant beside the uniform one, without the list
    back = {v: k for k, v in NAMES.items()}; new, w = [], None
    for x in T["tab_methods"]:
        if "&" not in x:
            new.append(x); continue
        c = [t.strip() for t in x.replace(r"\\", "").split("&")]; w = back[c[0]] if c[0] else w; k = {v: q for q, v in KEY.items()}[c[1]]; five_ = [(w, k, s) for s in sc if (w, k, s) in V and V[w, k, s]["status"] == "sampled"]; g = (lambda q, t: V[q]["rows"][A.format(t, "1")]["low"]) if k == "free" else (lambda q, t: D[q]["rows"][t]["low"])
        new.append(" & ".join([*c[:5], c[5], top([g(q, "overall") for q in five_]), c[6], c[7], pct.up(V[w, k, "perfect"]["rows"][A.format("overall", "1")]["low"]).replace(r"\%", ""), c[8], c[9], top([g(q, "residual") for q in five_]), c[10], c[12]]) + r" \\")
    T["tab_methods"] = new
    # ---- Table 3 of the paper: names of the two variants, and the adaptive one from the full table
    ren = (("BARGAIN, residual, $\\beta=.02$", "BARGAIN-A, residual"), ("BARGAIN, whole result, $\\beta=.02$", "BARGAIN-A, whole result"), ("BARGAIN residual, $2\\times$ labels", "BARGAIN-U, residual, $2\\times$ labels"), ("BARGAIN, residual &", "BARGAIN-U, residual &"), ("BARGAIN, whole result &", "BARGAIN-U, whole result &"), ("SUPG residual, formulas", "SUPG, residual, asymptotic"))
    def rename(x):
        for a_, b_ in ren:
            x = x.replace(a_, b_)
        return x
    for t in ("tab_policies", "tab_policies_full"):
        T[t] = [rename(x) for x in T[t]]
    for g in ("residual", "whole result"):
        row = next(x for x in T["tab_policies_full"] if x.startswith(f"BARGAIN-A, {g}")); i = next(i for i, x in enumerate(T["tab_policies"]) if x.startswith(f"BARGAIN-U, {g} &")); T["tab_policies"].insert(i + 1, row)
    T["tab_policies"] = [x for x in T["tab_policies"] if not any(w in x for w in ("times$ labels", "asymptotic", "Overall .98", "Overall .99"))]                     # both stay in the full table
    # ---- the formula against the published methods
    Z = [z for z in load(R, "z_confirm/methods.json")["rows"] if z.get("rows")]; Zf = "z_confirm/methods.json"
    for X, m in (("Bar", "BARGAIN, overall, own"), ("Supg", "SUPG, similarity, public code, overall, own")):
        e = [z["rows"][m]["threshold_low"] - z["rows"]["exact test, overall, own"]["predicted_low"] for z in Z]; o.add(f"RnTheory{X}", dec(np.mean(np.abs(e))), Zf); o.add(f"RnTheory{X}Max", r2(np.max(np.abs(e))), Zf); assert sum(x > .02 for x in e) == 1
    o.add("RnTheoryCases", str(len(Z)), Zf)
    P = by("y_confirm/policies.json"); t = [k for k in nat if P[k]["policies"]["overall0.95, sample x3"]["low"] > .05]; assert set(t) == {(ALL, "name", "neural"), (ALL, "rare", "neural")}; o.add("RnTripleSafe", str(len(nat) - len(t)), "y_confirm/policies.json")
    other = [k for k in nat if k[0] != ALL]; assert not any(k in other for k in t); o.add("RnTripleOther", str(len(other)), "y_confirm/policies.json"); a = by("z_confirm/methods.json"); e = [a[k]["rows"]["BARGAIN, overall, triple"]["low"] for k in other]; assert max(P[k]["policies"]["overall0.95, sample x3"]["low"] for k in other) < .05; o.add("RnTripleDsFirst", pct(P[ALL, "name", "neural"]["policies"]["overall0.95, sample x3"]["low"]), "y_confirm/policies.json"); o.add("RnTripleDsFurther", pct(P[ALL, "rare", "neural"]["policies"]["overall0.95, sample x3"]["low"]), "y_confirm/policies.json"); o.add("RnTripleBar", str(sum(x > .05 for x in e)), "z_confirm/methods.json")
    # ---- how much the overall recall of SUPG falls from one key to a better one, and the repeat of BARGAIN-U with a residual target
    a, b = by("y_confirm/supg.json"), {z["score"]: z["rows"]["SUPG, overall"]["overall"] for z in load(R, "h_confirm/methods.json")["rows"] if z["workload"] == ALL and z["score"] in sc}; e = []
    for s, x in b.items():
        y = [a[ALL, "name", s]["overall, public code"]["overall"], x, a[ALL, "rare", s]["overall, public code"]["overall"]]; e += [y[i] - y[j] for i in range(3) for j in range(i + 1, 3)]
    a = by("z_confirm/methods.json"); m = "SUPG, similarity, public code, overall, own"; e += [a[ALL, "name", s]["rows"][m]["overall"] - min(x, a[ALL, "rare", s]["rows"][m]["overall"]) for s, x in b.items()]
    assert len(b) == 5; o.add("SupgKeyDrop", dec(math.ceil(max(e) * 1000) / 1000, 3), "y_confirm/supg.json, z_confirm/methods.json")
    a = by("q_confirm/cuts.json"); e = [P[k]["policies"]["overall0.95, sample x3"]["calls"] / a[k]["rows"]["cut, mixed"]["calls"] for k in other]; assert min(e) >= 1; o.add("RnTripleCost", f"{min(e):.1f} to {max(e):.1f}", "y_confirm/policies.json, q_confirm/cuts.json")
    e = max((z["rows"]["BARGAIN, score, x1"] for z in load(R, "q_confirm/cuts.json")["rows"] if z.get("rows")), key=lambda z: z["low"]); assert e["runs"] == 40; o.add("BarResRepeat", f"{round(e['low'] * 40)} of 40", "q_confirm/cuts.json")
    # ---- the share of the test and of the sample in what one cut saves
    B = by("z_confirm/methods.json"); t = {k: B[k]["rows"]["exact test, residual, own"]["calls"] / B[k]["scan"] for k in n35}; o.add("RnTestMedian", r2(np.median(list(t.values()))), Zf)
    o.add("RnFreeEdge", dec(.95 + .05 * H["jaccard"]["pi"]), "h_confirm/cuts.json"); assert dec(.95 + .05 * H["jaccard"]["pi"]) == dec(.95 + .05 * H["learned"]["pi"])
    # ---- small computations
    n = load(R, NO); v = n["variance"]; o.add("RnVarRuns", intc(sum(z["runs"] for z in v)), NO); o.add("RnVarSame", pct(min(z["same threshold"] for z in v)), NO); o.add("RnVarDiff", dec.up(max(abs(z["mean failures tolerated, public form minus ours"]) for z in v), 2), NO); o.add("RnSizesFixed", pct(n["sizes"]["fixed"], 1), NO); o.add("RnSizesPick", pct(n["sizes"]["cheapest"], 1), NO); T["tab_delivered"] = [f"{intc(z['partners'])} & {z['sample']} & {dec(z['selected, formula'], 4)} & {dec(z['selected'], 4)} & {dec(z['delivered, formula'], 4)} & {dec(z['delivered'], 4)}" + r" \\" for z in n["delivered"]]
    e = load(R, EN); assert e["all_match"]; g = {z["keys"]: z for z in e["runs"]}; o.add("RnEngFreeSec", intc(g["free"]["join_seconds"]), EN); o.add("RnEngFirstSec", intc(g["first"]["join_seconds"]), EN); o.add("RnEngMemory", f"{max(z['peak_memory_gb'] for z in g.values()):.1f}", EN); o.add("RnCutChecks", num(WORD.index(dict((a, b) for a, b, _ in o.rows)["RCutChecks"]) + len(g)), EN)
    for X, k in (("Free", "free"), ("First", "first")):
        z = g[k]["engine"]; o.add(f"RnEng{X}Calls", intc(z["calibration"] + z["execution"]), EN)
    # ---- the language models: the cheapest score, SUPG on the residual, other rules
    L = {z["case"]: z for z in load(R, "l_confirm/models.json")["rows"]}; own = {"scholar": min(z["rows"][cut]["calls"] for z in H2.values()), "acm": min(one(("DBLP-ACM", "name", s)) for s in sc), "abt": min(one(("Abt-Buy", "rare", s)) for s in sc)}; ms = ("qwen2.5:7b-instruct", "llama3.1:8b"); q = {(c, m): L[c]["models"][m]["order"]["calls"] / own[c] for c in own for m in ms}
    seen = (Path(__file__).resolve().parents[1] / "code/experiments/l_confirm/plan.toml").read_text(); o.add("RnExpThirdArea", re.search(r"Kanana-2-30b overlooked 87%, area (\.\d+)", seen).group(1), "l_confirm/plan.toml (exploration, locked before the run)")
    o.add("RnMlBest", span(list(q.values()), r2), "l_confirm/models.json"); o.add("RnMlBestMed", r2(np.median(list(q.values()))), "l_confirm/models.json"); o.add("RnMlBestDearer", num(sum(x > 1 for x in q.values())), "l_confirm/models.json"); assert q["scholar", ms[1]] == min(q.values()); o.add("RnMlLlamaDs", r2(q["scholar", ms[1]]), "l_confirm/models.json"); z = L["scholar"]["models"][ms[1]]; o.add("RnMlSupgRes", intc(z["SUPG, residual"]["calls"]), "l_confirm/models.json"); o.add("RnMlSupgResLow", pct(z["SUPG, residual"]["low"], 1), "l_confirm/models.json"); o.add("RnMlCutTie", intc(z["order"]["calls"]), "l_confirm/models.json"); o.add("RnMlAcmBest", intc(own["acm"]), "q_confirm/more.json"); o.add("RnMlAbtBest", intc(own["abt"]), "q_confirm/more.json")
    full, w = [], None
    for x in T["tab_models_full"]:
        if "&" in x:
            c = [t.strip() for t in x.replace(r"\\", "").split("&")]; w = {"DBLP--Sch.": "scholar", "DBLP--ACM": "acm", "Abt--Buy": "abt"}.get(c[0], w); m = next((m for m in ms if m.startswith({"Qwen2.5 7B": "qwen", "Llama 3.1 8B": "llama"}.get(c[1], "-"))), None); q = L[w]["models"][m]["SUPG, residual"] if m else None; x = " & ".join([*c, bare(q["low"]), r2(q["calls"] / L[w]["scan"])] if q else [*c, "--", "--"]) + r" \\"
        full.append(x)
    T["tab_models_full"] = full
    U = load(R, RU)["rows"]; z = next(u for u in U if u["case"] == "scholar" and u["model"].startswith("qwen")); o.add("MnDsFalse", str(z["wrongly confirmed"]), RU); o.add("MnDsNone", str(z["of these without a partner in the reference"]), RU); T["tab_model_rules"] = []; lab = {"scholar": "DBLP--Scholar", "acm": "DBLP--ACM", "abt": "Abt--Buy"}
    for u in U:
        h = next(e for e in u["rules"] if e["threshold"] == .5); a_, b_ = h["first yes"], h["most probable yes"]; good = [e[r]["recall"] for e in u["rules"] for r in ("first yes", "most probable yes") if e[r]["wrong"] <= .05]; assert not good or max(good) < .95
        T["tab_model_rules"].append(f"{lab[u['case']] if u['model'].startswith('qwen') else ''} & {'Qwen2.5 7B' if u['model'].startswith('qwen') else 'Llama 3.1 8B'} & {r2(a_['recall'])} & {bare(a_['wrong'])} & {r2(b_['recall'])} & {bare(b_['wrong'])} & {r2(max(good)) if good else '--'}" + r" \\")
