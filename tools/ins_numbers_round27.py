"""Numbers and tables of experiment 16 (one cut through a fixed order). Called by make_ins_numbers.build(); reads only result files."""
from __future__ import annotations

import numpy as np

from ins_numbers_round25 import KEYS, PAIRS, SCORES, WORD

C_, J_, M_, P_, S_ = "q_confirm/cuts.json", "q_confirm/judgement.json", "q_confirm/more.json", "y_confirm/policies.json", "y_confirm/supg.json"
BUDGETS = ("0.25", "0.5", "1", "2", "4")


def hypotheses(R, load, dec, pct):
    J = load(R, J_); h = J["H3"]["ratio"].values(); n = J["cases"]; b = J["H4"]["cheaper"].values()
    text = {"H1": ("With one cut (mixed order) the user receives less than .95 of the residual partners in at most 5\\% of the runs in every case", f"at most {pct.up(J['H1']['largest'])} (there 100 runs); with 2{{,}}000 runs at most {pct.up(max(q['rows']['cut, mixed']['low'] for q in load(R, M_)['rows'] if q['status'] == 'sampled'), 1)}"),
            "H2": ("One cut needs fewer calls than the list of limits in at least three quarters of the cases, median ratio at most .95", f"{J['H2']['cheaper']} of {n}, median {dec(J['H2']['median'], 2)}"),
            "H3": ("On DBLP--Scholar with the further key one cut needs fewer calls than BARGAIN on the residual for at least 4 of 5 scores", f"{sum(x < 1 for x in h)} of 5 (ratios {dec(min(h), 2)} to {dec(max(h), 2)})"),
            "H4": ("For each of five label budgets of BARGAIN on the residual, one cut needs fewer calls in at least two thirds of the cases", f"{min(b)} to {max(b)} of {n}"),
            "H5": ("The same with the mixed order as proxy of BARGAIN", f"{J['H5']['cheaper']} of {n}")}
    return [f"16 & {k} & {t} & {x} & {'supported' if J[k]['supported'] else 'not supported'}" + r" \\" for k, (t, x) in text.items()], sum(not J[k]["supported"] for k in text), len(text)


def add_all(R, o, T, load, dec, pct, intc):
    by = lambda f: {(z["workload"], z["key"], z["score"]): z for z in load(R, f)["rows"]}; C, M, P, S = by(C_), by(M_), by(P_), by(S_); J = load(R, J_); ks = [k for k in M if M[k]["status"] == "sampled"]; strong = [k for k in ks if P[k]["pi"] >= .60]
    bare = lambda x: pct(x).replace(r"\%", ""); top = lambda f: (lambda x: pct.up(x).replace(r"\%", "")) if f is bare else f; span = lambda v, f=bare, d="--": f(min(v)) if f(min(v)) == top(f)(max(v)) else f"{f(min(v))}{d}{top(f)(max(v))}"; cost = lambda D, k, n: D[k]["rows"][n]["calls"] / D[k]["scan"]
    for X, n in (("Mixed", "cut, mixed"), ("Score", "cut, score"), ("Rank", "cut, rank"), ("List", "list")):
        v = [M[k]["rows"][n] for k in ks]; o.add(f"Q{X}Worst", pct.up(max(q["low"] for q in v), 1), M_); o.add(f"Q{X}Median", dec(np.median([cost(M, k, n) for k in ks]), 2), M_); o.add(f"Q{X}Strong", dec(np.median([cost(M, k, n) for k in strong]), 2), M_)
        o.add(f"Q{X}Versus", dec(np.median([M[k]["rows"][n]["calls"] / M[k]["rows"]["list"]["calls"] for k in ks]), 2), M_); o.add(f"Q{X}Refuse", str(sum(q["certified"] < .8 for q in v)), M_)
    o.add("QPlanWorst", pct(J["H1"]["largest"]), J_); w = ("DBLP-Scholar", "rare", "neural"); from scipy.stats import binom; big = [k for k in ks if C[k]["rows"]["cut, mixed"]["runs"] == 100]; e = [float(1 - binom.cdf(5, 100, M[k]["exact"])) for k in big]; o.add("QPlanSmall", WORD[len(big)], C_); o.add("QPlanChance", pct(1 - float(np.prod([1 - x for x in e]))), M_); o.add("QPlanLong", intc(max(C[k]["rows"]["cut, mixed"]["runs"] for k in ks)), C_); o.add("QPlanOthers", pct.up(max(C[k]["rows"]["cut, mixed"]["low"] for k in ks if k not in big), 1), C_); o.add("QPlanRuns", intc(C[w]["rows"]["cut, mixed"]["runs"]), C_); o.add("QPlanExact", pct(M[w]["exact"], 1), M_); o.add("QPlanMore", pct(M[w]["rows"]["cut, mixed"]["low"], 1), M_)
    o.add("QRuns", intc(M[w]["rows"]["cut, mixed"]["runs"]), M_); o.add("QExactMax", pct.up(max(M[k]["exact"] for k in ks), 1), M_)
    d = [abs(M[k]["rows"][f"cut, {n}"]["own_low"] - M[k]["exact"]) for k in ks for n in ("mixed", "score")]; o.add("QOver", dec(max(M[k]["rows"][f"cut, {n}"]["own_low"] - M[k]["exact"] for k in ks for n in ("mixed", "score")), 3), M_); o.add("QDiff", dec(max(d)), M_)
    o.add("QCases", str(J["cases"]), J_); one = lambda k: M[k]["rows"]["cut, mixed"]["calls"]; bar = lambda k, n: C[k]["rows"][f"BARGAIN, {n}"]["calls"]; b = [sum(one(k) < bar(k, f"score, x{f}") for k in ks) for f in BUDGETS]; e = [one(k) / M[k]["rows"]["list"]["calls"] for k in ks]
    o.add("QCheaper", str(sum(x < 1 for x in e)), M_); o.add("QRatio", dec(np.median(e), 2), M_); o.add("QBarMin", str(min(b)), M_); o.add("QBarMax", str(max(b)), M_); o.add("QBarOrder", str(sum(one(k) < bar(k, "mixed, x1") for k in ks)), M_)
    h = [one(k) / min(bar(k, f"score, x{f}") for f in BUDGETS) for k in ks]; o.add("QBest", str(sum(x < 1 for x in h)), M_); o.add("QBestRatio", dec(np.median(h), 2), M_); o.add("QMain", WORD[sum(one(k) < bar(k, "score, x1") for k in ks if k[:2] == ("DBLP-Scholar", "rare"))], M_)
    z = {(q["workload"], q["key"], q["score"]): q for q in load(R, "z_confirm/methods.json")["rows"]}; a = [z["DBLP-Scholar", "rare", s[0]]["rows"]["BARGAIN, residual, own"]["calls"] / P["DBLP-Scholar", "rare", s[0]]["policies"]["residual0.95"]["calls"] for s in SCORES]; o.add("QListLoses", WORD[sum(x < 1 for x in a)], P_)
    for N, c, _ in PAIRS:
        for k, K, _ in KEYS:
            for s, X, _ in SCORES:
                q = (c, k, s)
                if q in ks:
                    o.add(f"Q{N}{K}{X}Calls", intc(M[q]["rows"]["cut, mixed"]["calls"]), M_); o.add(f"Q{N}{K}{X}Scan", dec(cost(M, q, "cut, mixed"), 2), M_); r = P[q]; e = r["policies"]["residual0.95"]
                    o.add(f"Q{N}{K}{X}ListScan", dec(e["calls"] / r["scan"], 2), P_); o.add(f"Q{N}{K}{X}Every", dec(e["recall"] * r["partners"] / (r["partners"] + r["below_z0"])), P_)
    o.add("QAgNeuRankRes", pct(z["Amazon-Google", "rare", "neural"]["rows"]["SUPG, rank, formulas, residual, own"]["low"], 1), "z_confirm/methods.json")
    # ---- Table 1: SUPG with five scores from experiment 14, one cut beside the list
    y = lambda q, w: S[q][f"{w}, public code"]["low"]; Z = z; g = lambda q, n, f="low": Z[q]["rows"][n][f]; T["tab_methods"] = []
    for N, c, lab in PAIRS:
        for k, K, kn in KEYS:
            hh = [(c, k, s[0]) for s in SCORES if (c, k, s[0]) in ks]; f = (c, k, "perfect")
            if hh:
                T["tab_methods"].append(f"{lab.replace('Scholar', 'Sch.').replace('Google', 'G.') if k == 'name' else ''} & {kn} & {dec(float(np.mean([P[q]['pi'] for q in hh])), 2)} & {span([g(q, 'BARGAIN, overall, own', 'sampled_partners') for q in hh], lambda x: intc(round(x)))} & {span([g(q, 'exact test, overall, own', 'predicted_low') for q in hh])} & "
                                        f"{span([g(q, 'BARGAIN, overall, own') for q in hh])} & {span([y(q, 'overall') for q in hh])} & {bare(g(f, 'BARGAIN, overall, own'))} & {bare(g(f, 'SUPG, similarity, public code, overall, own'))} & {span([g(q, 'BARGAIN, residual, own') for q in hh])} & {span([y(q, 'residual') for q in hh])} & "
                                        f"{span([P[q]['policies']['residual0.95']['low'] for q in hh])} & {span([M[q]['rows']['cut, mixed']['low'] for q in hh])}" + r" \\")
    # ---- Table 2: one more row
    v = [M[k]["rows"]["cut, mixed"] for k in ks]; r = [cost(M, k, "cut, mixed") for k in ks]; e = [M[k]["rows"]["cut, mixed"]["calls"] / P[k]["policies"]["residual0.95"]["calls"] for k in ks]
    row = f"\\sys, one cut & {sum(q['low'] > .05 for q in v)} & {pct.up(max(q['low'] for q in v), 1)} & {dec(min(q['p05'] for q in v))} & {sum(q['certified'] < .8 for q in v)} & {dec(np.median(r), 2)} & {dec(max(r), 2)} & {dec(np.median(e), 2)}" + r" \\"
    i = next(i for i, x in enumerate(T["tab_policies"]) if x.startswith("\\sys")); T["tab_policies"][i] = T["tab_policies"][i].replace("\\sys (residual .95)", "\\sys, list of limits"); T["tab_policies"].insert(i, row); T["tab_policies"].insert(i + 4, r"\addlinespace")
    # ---- supplement
    T["tab_q"] = []
    for N, c, lab in PAIRS:
        T["tab_q"].append(rf"\multicolumn{{17}}{{@{{}}l}}{{{lab}}} \\")
        for k, _, kn in KEYS:
            for s, _, sn in SCORES:
                q = (c, k, s)
                if q not in ks:
                    if s == "jaccard":
                        T["tab_q"].append(rf"{kn} & all & \multicolumn{{15}}{{c}}{{complete scan: at most 100 partners}} \\")
                    continue
                m, u = M[q]["rows"], C[q]["rows"]; one = lambda x: pct(x, 1).replace(r"\%", "")
                T["tab_q"].append(f"{kn} & {sn.replace('embedding', 'embed.')} & {intc(M[q]['partners'])} & {one(M[q]['exact'])} & {one(m['cut, mixed']['own_low'])} & {one(m['cut, mixed']['low'])} & {one(m['cut, score']['low'])} & {one(m['list']['low'])} & {dec(cost(M, q, 'cut, mixed'), 2)} & {dec(cost(M, q, 'cut, score'), 2)} & {dec(cost(M, q, 'list'), 2)} & "
                                  + " & ".join(dec(cost(C, q, f"BARGAIN, score, x{b}"), 2) for b in BUDGETS) + f" & {dec(cost(C, q, 'BARGAIN, mixed, x1'), 2)}" + r" \\")
        T["tab_q"].append(r"\addlinespace")
    T["tab_q"].pop()
