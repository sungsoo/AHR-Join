"""Experiment 22: the whole procedure (count, pilot, choice, one cut) on the nine tasks. Called by make_ins_numbers after ins_numbers_exp21; reads only result files."""
from __future__ import annotations

import math

from ins_numbers_round25 import WORD

F_, J_, I_ = (f"e_confirm/{x}.json" for x in ("procedure", "judgement", "independent_check"))
NAMES = {("Movies", "free"): "Movies, free", ("DBLP-Scholar", "free"): "DBLP--Scholar, free", ("DBLP-Scholar", "name"): "DBLP--Scholar, first", ("DBLP-Scholar", "rare"): "DBLP--Scholar, further", ("Amazon-Google", "name"): "Amazon--Google, first", ("Amazon-Google", "rare"): "Amazon--Google, further", ("DBLP-ACM", "name"): "DBLP--ACM, first", ("Abt-Buy", "name"): "Abt--Buy, first", ("Abt-Buy", "rare"): "Abt--Buy, further"}
SHORT = {"learned": "two scores", "title": "title", "fields": "fields"}
floor_ = lambda x: f"{math.floor(100 * x + 1e-9)}\\%"


def way(name, pair):
    s, *t = name.split(); s = "name" if s == "title" and pair in ("Amazon-Google", "Abt-Buy") else SHORT[s]; return f"{s} {t[0].lstrip('0')}" if t else s


def hypotheses(R, load, dec, pct):
    J = load(R, J_); r = J["H4"]["ratios"]; t = {
        "H1": ("The whole procedure (pilot of 30 partners, choice, one cut), nine tasks, on fresh halves and on all queries: one cut falls short in at most 5\\% of the runs", f"at most {pct.up(J['H1']['largest share of short runs'], 1)}"),
        "H2": ("The chosen way holds less than 90\\% as many partners as the best way in at most 15\\% of the runs", f"at most {pct.up(J['H2']['largest share of runs with a poor choice'], 1)}"),
        "H3": ("On average the procedure returns at least 90\\% of the partners that the best way holds", f"at least {floor_(J['H3']['smallest mean share'])}"),
        "H4": ("Movies and DBLP--Scholar with three keys: pilot and one cut ask at most .80 times the questions of pilot and complete search", f"{dec(min(r), 2)} to {dec(max(r), 2)}")}
    return [f"22 & {k} & {x} & {y} & {'supported' if J[k]['supported'] else 'not supported'}" + r" \\" for k, (x, y) in t.items()], sum(not J[k]["supported"] for k in t), len(t)


def add_all(R, o, T, load, dec, pct, intc):
    d = load(R, F_); J = load(R, J_); A = {(r["pair"], r["key"]): r for r in d["rows"] if r["part"] == "all"}; assert len(d["rows"]) == 18 and set(A) == set(NAMES) and all(r["runs"] == 2000 for r in d["rows"]); old = {a: b for a, b, _ in o.rows}; num = lambda k: float(old[k].replace("{,}", "").replace(",", "")); r2 = lambda x: dec(float(x), 2); bare = lambda x, nd=0: pct(x, nd).replace(r"\%", ""); G = {(r["pair"], r["key"], r["similarity"], r["floor"]): r for r in load(R, "f_confirm/floors.json")["rows"]}
    for k, r in A.items():                                                              # the same candidates as in experiments 19 to 21
        for n, w in r["ways"].items():
            s, *t = n.split(); g = G.get((*k, s, float(t[0]))) if t else None; assert g is None or (g["partners"], g["candidates"], g["scan"]) == (w["partners"], w["candidates"], w["complete search"])
    ds, mv, fu = A["DBLP-Scholar", "free"], A["Movies", "free"], A["DBLP-Scholar", "rare"]; assert abs(ds["ways"]["learned"]["one cut"] / num("TsFreeCalls") - 1) < .03 and abs(mv["ways"]["learned"]["one cut"] / num("MvTwo") - 1) < .03
    o.add("EnShort", pct.up(J["H1"]["largest share of short runs"], 1), J_); o.add("EnPoor", pct.up(J["H2"]["largest share of runs with a poor choice"]), J_); o.add("EnReturn", floor_(J["H3"]["smallest mean share"]), J_); s = [1 - x for x in J["H4"]["ratios"]]; o.add("EnSave", f"{pct(min(s))} to {pct(max(s))}", J_); assert all(J[k]["supported"] for k in J)
    for X, r in (("Mv", mv), ("Ds", ds), ("Fu", fu)):
        b = r["ways"][r["best way"]]["partners"]; o.add(f"En{X}PilotQ", intc(r["pilot"]["queries"]), F_); o.add(f"En{X}PilotAsk", intc(r["pilot"]["questions"]), F_); o.add(f"En{X}Total", intc(r["questions"]["pilot and one cut"]), F_); o.add(f"En{X}Cut", intc(r["questions"]["one cut"]), F_); o.add(f"En{X}Found", intc(r["returned against best way"] * b), F_); o.add(f"En{X}Back", pct(r["returned against best way"]), F_); o.add(f"En{X}Per", intc(r["residual queries"] / r["residual partners, all"]), F_)
        t = r["ways"]["title 0.5"]; o.add(f"En{X}TitleAsk", intc(t["complete search"]), F_); o.add(f"En{X}TitlePart", intc(t["partners"]), F_)
    o.add("EnMvAll", pct(mv["returned against best way"] * mv["ways"][mv["best way"]]["partners"] / mv["residual partners, all"]), F_); o.add("EnDsMore", f"{ds['ways']['title 0.5']['complete search'] / num('TsFreeCalls'):.1f}", F_); o.add("EnMvLess", r2(mv["ways"]["title 0.5"]["complete search"] / num("MvTwo")), F_); assert mv["ways"]["title 0.5"]["complete search"] < num("MvTwo")
    o.add("EnDsNew", r2(num("TsFreeCalls") / ds["ways"]["title 0.5"]["complete search"]), F_)
    p = [r["ways"]["title 0.5"]["partners"] / r["residual partners, all"] for k, r in A.items() if k[0] in ("Amazon-Google", "Abt-Buy")]; o.add("EnProd", f"{pct(min(p))} to {pct(max(p))}", F_); q = [r["ways"]["learned"]["partners"] / r["residual partners, all"] for k, r in A.items() if k[0] in ("Amazon-Google", "Abt-Buy")]; o.add("EnProdLea", f"{pct(min(q))} to {pct(max(q))}", F_)
    c = [r["notices"] for k, r in A.items() if k[0] == "DBLP-Scholar"]; o.add("EnBlind", pct(max(x["200 queries"] for x in c)), F_); o.add("EnBlindSpan", f"{pct(min(x['200 queries'] for x in c), 1)} to {pct(max(x['200 queries'] for x in c))}", F_); v = [x["partners in 200 queries"] for x in c]; o.add("EnBlindPart", f"{WORD[round(min(v))]} to {WORD[round(max(v))]}", F_); assert min(r["notices"]["30 partners"] for r in d["rows"]) > .999 and all(r["notices"]["200 queries"] > .99 for k, r in A.items() if k[0] != "DBLP-Scholar")
    i = load(R, I_); assert all(x["candidates equal"] and abs(x["pilot"] - x["pilot, program"]) < 3 * x["pilot, standard error"] and abs(x["one cut"] - x["one cut, program"]) < 3 * x["one cut, standard error"] and x["short"] <= .05 * x["runs"] for x in i); o.add("EnIndepRuns", intc(i[0]["runs"]), I_); assert len(i) == 3
    # ---- supplement tables
    T["tab_procedure"], T["tab_against"] = [], []
    for k, n in NAMES.items():
        r = A[k]; top, times = next(iter(r["chosen"].items())); z = r["questions"]; b = r["ways"][r["best way"]]["partners"]; t, l = r["ways"]["title 0.5"], r["ways"]["learned"]
        T["tab_procedure"].append(f"{n} & {intc(r['pilot']['queries'])} & {intc(r['pilot']['questions'])} & {bare(r['notices']['200 queries'], 1)} & {way(top, k[0])} & {bare(times / r['runs'])} & {bare(r['chosen way against best']['below .9'], 1)} & {bare(r['short'], 1)} & {intc(z['pilot and one cut'])} & {intc(z['pilot and complete search'])} & {r2(z['pilot and one cut'] / z['pilot and complete search'])}" + r" \\")
        T["tab_against"].append(f"{n} & {intc(r['residual partners, all'])} & {intc(b)} & {intc(t['partners'])} & {intc(t['complete search'])} & {intc(l['partners'])} & {intc(l['complete search'])} & {intc(l['one cut'])} & {intc(r['returned against best way'] * b)} & {intc(z['pilot and one cut'])}" + r" \\")
