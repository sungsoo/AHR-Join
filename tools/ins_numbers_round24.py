"""Numbers, tables and Figure 2 added after round 24 (experiment 13, the window). Called by make_ins_numbers.build(); reads only result files."""
from __future__ import annotations

import numpy as np

from ins_numbers_round23 import CASES, KEYS, SCORES

R_, S_, Q_, F_, J_, V_, P_ = "x_confirm/risk.json", "x_confirm/supg.json", "x_confirm/supg_similarity.json", "x_confirm/low_floor.json", "x_confirm/judgement.json", "v_confirm/natural.json", "v_confirm/sharp.json"
WORD = {3: "three", 6: "six", 16: "sixteen", 18: "eighteen"}


def hypotheses(R, load, effect, dec, pct):
    J = load(R, J_); e, s = J["estimates"], J["verdicts"]; h5 = e["H5"]; ex = lambda c: f"{pct(e['H4'][c]['rate'], 1)} (limit {pct(e['H4'][c]['limit'], 1)})"
    text = {"H1": ("The formula for a list of limits (Section~\\ref{sec:s8}) and the simulation differ by at most .04 at the targets .90 and .97, for both policies", f"largest difference {dec(e['H1']['largest_difference'])} ({e['H1']['comparisons']} comparisons)"),
            "H2": ("After a further key the window is open in at least 5 more of 20 combinations of pair and score, at .90 and at .97", "; ".join(f"{dec(float(g), 2)}: {e['H2'][g]['name']} to {e['H2'][g]['rare']}" for g in ("0.9", "0.97"))),
            "H3": ("Where the window is closed, the overall-target policy falls short in at most 5\\% of the samples", f"at most {pct.up(e['H3']['largest_rate'], 1)} ({e['H3']['cases']} cases, upper limits at most {pct.up(e['H3']['largest_limit'], 1)})"),
            "H4": ("SUPG (formulas, rank as proxy) with an overall target delivers less than .95 of the residual partners in at least 20\\% of the runs on DBLP--ACM and on Amazon--Google, further key", f"{ex('DBLP-ACM')}; {ex('Amazon-Google')}"),
            "H5": ("Learned score, floor .01, further key: \\sys delivers on average at least .95 of all residual partners, those below the floor included", f"Amazon--Google {dec(h5['Amazon-Google, rare']['recall_all'])}, DBLP--Scholar {dec(h5['DBLP-Scholar, second half, rare']['recall_all'])}")}
    return [f"13 & {h} & {t} & {x} & {'supported' if s[h] else 'not supported'}" + r" \\" for h, (t, x) in text.items()], sum(not v for v in s.values()), len(text)


def generated_cases(R, load):
    """pi and the recall of the largest limit below .95 on the generated workloads (experiment 6, means over seeds)"""
    out = []
    for f, k, lab in (("chemistry", "A", "chemistry A"), ("chemistry", "B", "chemistry B"), ("full", "all", "chemistry, all")):
        try:
            rows = [s[k]["facts"] for s in load(R, f"r_confirm/{f}.json")["per_seed"] if k in s]
        except (KeyError, FileNotFoundError):
            continue
        if rows:
            pi = np.mean([(z["exact"] - z["wrong_exact"]) / (z["exact"] - z["wrong_exact"] + z["partners"]) for z in rows]); rho = [np.mean([z["fixed"][str(c)]["recall"] for z in rows]) for c in (0, 50, 20, 10, 5, 3, 2, 1)]
            short = [r for r in rho if r < .95]; out.append((lab, pi, short[0] if short else rho[-1]))
    return out


def add_all(R, o, T, load, dec, pct, intc):
    risk, sg, sq, lf, J = load(R, R_), load(R, S_), load(R, Q_), load(R, F_), load(R, J_)["estimates"]; key = lambda z: (z["workload"], z["key"], z["score"])
    r = {key(z): z for z in risk["rows"]}; low = {key(z): z for z in lf["rows"]}; sup = {key(z): z for z in sg["rows"]}; sim = {key(z): z for z in sq["rows"]}; vn = {key(z): z for z in load(R, V_)["rows"]}; vs = {key(z): z for z in load(R, P_)["rows"]}
    pol = lambda z, g, p: next(x for x in z["policies"] if x["goal"] == g and x["policy"] == p); win = lambda z, g=.95: next(w for w in z["windows"] if w["goal"] == g)
    o.add("XMaxDiff", dec(J["H1"]["largest_difference"]), J_); o.add("XComparisons", str(J["H1"]["comparisons"]), J_); o.add("XClosedMax", pct(J["H3"]["largest_rate"], 1), J_); o.add("XClosedCases", str(J["H3"]["cases"]), J_)
    for g, G in (("0.9", "Ninety"), ("0.95", ""), ("0.97", "NinetySeven")):
        for k, K, _ in KEYS:
            o.add(f"XOpen{K}{G}", WORD[J["H2"][g][k]], J_)
    closed95 = [pol(z, .95, "overall")["low"] for z in r.values() if z["status"] == "sampled" and not win(z)["in_window"]]; o.add("XClosedMaxMain", pct(max(closed95), 1), R_)
    for (c, k, s), N in ((("DBLP-ACM", "name", "jaccard"), "DaJac"), (("DBLP-ACM", "name", "trigram"), "DaTri"), (("Amazon-Google", "rare", "trigram"), "AgTri"), (("DBLP-Scholar, second half", "rare", "jaccard"), "DsJac"), (("DBLP-Scholar, second half", "rare", "trigram"), "DsTri"), (("Abt-Buy", "rare", "trigram"), "AbTri")):
        for src, name, L in ((sim[c, k, s], "similarity", "Sim"), (sup[c, k, s], "rank", "Rank")):
            for v, W in (("public code", "Pub"), ("formulas", "For")):
                z = src[f"{name}, {v}"]; q = Q_ if L == "Sim" else S_
                o.add(f"XS{N}{L}{W}Res", dec(z["recall"]), q); o.add(f"XS{N}{L}{W}Low", pct(z["low"]), q); o.add(f"XS{N}{L}{W}All", dec(z["overall"]), q); o.add(f"XS{N}{L}{W}Miss", pct(z["overall_missed"], 1), q)
        w = win(r[c, k, s]); o.add(f"X{N}Slack", dec(w["slack"], 2), R_); o.add(f"X{N}Best", dec(w["its_recall"]) if w["its_recall"] is not None else "--", R_)
    for c, N in (("Amazon-Google", "Ag"), ("DBLP-Scholar, second half", "Ds"), ("DBLP-ACM", "Da")):
        for k, K, _ in KEYS:
            z = low[c, k, "learned"]; o.add(f"XL{N}{K}Partner", intc(z["partners"]), F_); o.add(f"XL{N}{K}Below", str(z["below_z0"]), F_); o.add(f"XL{N}{K}Scan", intc(z["scan"]), F_); o.add(f"XL{N}{K}First", dec(z["rho"]["1"], 2), F_)
            if z["status"] == "sampled":
                a, b = pol(z, .95, "residual"), pol(z, .95, "overall"); n = z["partners"] / (z["partners"] + z["below_z0"])
                for x, X in ((a, "Ahr"), (b, "Over")):
                    o.add(f"XL{N}{K}{X}Res", dec(x["recall"]), F_); o.add(f"XL{N}{K}{X}Every", dec(x["recall"] * n), F_); o.add(f"XL{N}{K}{X}Low", pct(x["low"]), F_); o.add(f"XL{N}{K}{X}Calls", intc(x["calls"]), F_)
        for k, K, _ in KEYS:                                                   # the same score with the usual floor, over all residual partners
            z = vn[c, k, "learned"]; n = z["partners"] / (z["partners"] + z["below_z0"]); o.add(f"V{N}{K}LeaBelow", str(z["below_z0"]), V_); o.add(f"V{N}{K}LeaScanEvery", dec(n), V_)
            if z["status"] == "sampled":
                o.add(f"V{N}{K}LeaAhrEvery", dec(z["ahr"]["recall"] * n), V_); o.add(f"V{N}{K}LeaPlanEvery", dec(z["all95"]["recall"] * n), V_)
    z = vn["Amazon-Google", "rare", "trigram"]; o.add("VAgRareTriAhrEvery", dec(z["ahr"]["recall"] * z["partners"] / (z["partners"] + z["below_z0"])), V_); o.add("XAgNotFirstBefore", str(round((1 - vn["Amazon-Google", "name", "trigram"]["first"]) * vn["Amazon-Google", "name", "trigram"]["partners"])), V_)
    o.add("XAgNotFirstAfter", str(round((1 - z["first"]) * z["partners"])), V_); assert z["all98"]["certified"] == 0
    more = sum(vn[c, "rare", s]["ahr"]["calls"] > vn[c, "name", s]["ahr"]["calls"] if vn[c, "rare", s]["status"] == "sampled" else vn[c, "rare", s]["scan"] > vn[c, "name", s]["ahr"]["calls"] for _, c, _ in CASES for s, _, _ in SCORES); o.add("XMoreCalls", str(more), V_)
    o.add("XDaRarePartner", str(vn["DBLP-ACM", "rare", "jaccard"]["partners"]), V_); o.add("XAgScanRatio", f"{low['Amazon-Google', 'rare', 'learned']['scan'] / pol(low['Amazon-Google', 'rare', 'learned'], .95, 'residual')['calls']:.1f}", F_)
    o.add("XDsScanShare", pct(pol(low["DBLP-Scholar, second half", "rare", "learned"], .95, "residual")["calls"] / low["DBLP-Scholar, second half", "rare", "learned"]["scan"]), F_)
    ds = load(R, "r_confirm/full.json")["per_seed"]; o.add("RAllExactShare", pct(np.mean([(z["all"]["facts"]["exact"] - z["all"]["facts"]["wrong_exact"]) / (z["all"]["facts"]["exact"] - z["all"]["facts"]["wrong_exact"] + z["all"]["facts"]["partners"]) for z in ds])), "r_confirm/full.json")
    main = {t.split(" & ")[0]: t.removesuffix(r" \\").split(" & ") for t in T["tab_main_full"] if " & " in t}; whole = lambda t: pct(float(t.replace(r"\%", "")) / 100)
    o.add("RAllSlackLowMean", whole(main["Chemistry, all records"][12]), "delivered/full.json"); o.add("RNatSlackLowMean", whole(main["Statements, all"][12]), "delivered/statements.json")
    nat = {t.split(" & ")[0]: t.removesuffix(r" \\").split(" & ") for t in T["tab_natural"] if " & " in t}; o.add("NDaSlackLowInt", whole(nat["DBLP--ACM"][12]), "delivered/natural.json"); o.add("SMoSlackLowInt", whole(next(v for k, v in nat.items() if "model" in k)[12]), "s_confirm/natural.json")
    c = load(R, "delivered/choices_acm.json")["size"]; base = c["100"]["residual"]["calls"]; o.add("GDaOneFiftyLow", pct(c["150"]["overall0.95"]["below"]), "delivered/choices_acm.json"); o.add("GDaOneFiftyRatio", dec(c["150"]["overall0.95"]["calls"] / base, 2), "delivered/choices_acm.json")
    full = [z["all"]["size"] for z in load(R, "delivered/choices.json")["per_seed"] if "all" in z]; own = [z["all"]["rule"] for z in load(R, "delivered/choices.json")["per_seed"] if "all" in z]
    o.add("CAllFourThousandRatio", f"{np.mean([f['4000']['overall0.95']['calls'] / f[str(n)]['residual']['calls'] for f, n in zip(full, own)]):.1f}", "delivered/choices.json")
    # ---- table of the cases with a further key, and DBLP-ACM
    rows, ratios, o.short = [], [], []; ac = {"trigram": "trigrams", "jaccard": "Jaccard", "learned": "learned$^\\dagger$"}
    for c, k, s, lab in (("DBLP-ACM", "name", "jaccard", "DBLP--ACM"), ("DBLP-ACM", "name", "trigram", "DBLP--ACM"), ("Amazon-Google", "rare", "trigram", "Amazon--Google, f.k."), ("Amazon-Google", "rare", "learned", "Amazon--Google, f.k."),
                         ("DBLP-Scholar, second half", "rare", "jaccard", "DBLP--Scholar, f.k."), ("DBLP-Scholar, second half", "rare", "trigram", "DBLP--Scholar, f.k."), ("DBLP-Scholar, second half", "rare", "learned", "DBLP--Scholar, f.k.")):
        if s == "learned":
            z = low[c, k, s]; a, b, w = pol(z, .95, "residual"), pol(z, .95, "overall"), win(z); scan, below, n = z["scan"], z["below_z0"], z["partners"]; t = None
        else:
            z = vn[c, k, s]; a, b, w = z["ahr"], vs[c, k, s]["sharp"], win(r[c, k, s]); scan, below, n = z["scan"], z["below_z0"], z["partners"]; t = sim[c, k, s]["similarity, public code"]
        three = lambda q: f"{dec(q['recall'])} & {pct(q['low'])} & {dec(q['calls'] / scan, 2)}" if q else "-- & -- & --"
        head = lab.replace(", f.k.", ", further key") + (", first key" if "ACM" in lab else "")
        if not any(head in t for t in rows):
            rows.append(r"\multicolumn{15}{@{}l}{" + head + r"} \\")
        rows.append(f"\\quad {ac[s]} & {intc(n)} & {below} & {dec(w['slack'], 2)} & {dec(w['its_recall']) if w['its_recall'] is not None else '--'} & {intc(scan)} & {three(a)} & {three(b)} & {three(t)}" + r" \\")
        ratios += [a["calls"] / q["calls"] for q in (b, t) if q]
        assert abs(a.get("certified", 1) - 1) < 1e-9 and abs(b.get("certified", 1) - 1) < 1e-9
        o.short.append((lab.replace("--", "\N{EN DASH}").replace(", f.k.", "") + ", " + ac[s].split("$")[0], a["low"], b["low"], t["low"] if t else None))
    T["tab_window"] = rows
    o.add("XRatioMax", f"{max(ratios):.1f}", V_)
    # ---- supplement: the window of all combinations; SUPG in four variants
    T["tab_windows"] = []
    for N, c, lab in CASES:
        T["tab_windows"].append(r"\multicolumn{11}{@{}l}{" + lab + r"} \\")
        for k, _, kn in KEYS:
            for s, _, sn in SCORES:
                z = r[c, k, s]; cells = []
                for g in (.90, .95, .97):
                    w = win(z, g); p = pol(z, g, "overall") if z["policies"] else None
                    cells.append(f"{dec(w['slack'], 2)}--{dec(g, 2)} & {dec(w['its_recall']) if w['its_recall'] is not None else '--'}{r'$^*$' if w['in_window'] else ''} & " + (f"{dec(p['predicted_short'], 2)} / {dec(p['simulated_short'], 2)}" if p else "scan"))
                T["tab_windows"].append(f"\\quad {kn} & {sn.replace('TF-IDF, ', '')} & " + " & ".join(cells) + r" \\")
        T["tab_windows"].append(r"\addlinespace")
    T["tab_windows"].pop(); T["tab_supg_overall"] = []
    for c, k, s in sup:
        lab = {x[1]: x[2] for x in CASES}[c].split(" (")[0].split(",")[0]; sn = {x[0]: x[2] for x in SCORES}[s]; kn = {x[0]: x[2] for x in KEYS}[k]
        for src, name, pn in ((sup, "rank", "rank"), (sim, "similarity", "score")):
            z = src.get((c, k, s))
            if z:
                for ver, q in (("code", z[f"{name}, public code"]), ("formulas", z[f"{name}, formulas"])):
                    T["tab_supg_overall"].append((f"{lab}, {kn} & {sn.replace('TF-IDF, ', '')} & {pn}" if ver == "code" else " & & ") + f" & {ver} & {dec(q['recall'])} & {pct(q['low'])} & {dec(q['overall'])} & {pct(q['overall_missed'], 1)} & {pct(q['all_pairs'])} & {intc(q['calls'])}" + r" \\")
    T["tab_low_floor"] = []
    for N, c, lab in CASES:
        for k, _, kn in KEYS:
            z = low[c, k, "learned"]; f = z["partners"] / (z["partners"] + z["below_z0"]); head = f"{lab.split(' (')[0].split(',')[0]}, {kn} & {intc(z['partners'])} & {z['below_z0']} & {dec(z['rho']['1'], 2)} & {intc(z['scan'])} & "
            if z["policies"]:
                for q, name, first in ((pol(z, .95, "residual"), r"\sys", True), (pol(z, .95, "overall"), "overall", False)):
                    T["tab_low_floor"].append((head if first else " & & & & & ") + f"{name} & {dec(q['recall'])} & {dec(q['recall'] * f)} & {pct(q['certified'])} & {pct(q['low'], 1)} & {intc(q['calls'])}" + r" \\")
            else:
                T["tab_low_floor"].append(head + r"\multicolumn{6}{l}{complete scan: at most 100 partners}" + r" \\")
    o.points = [(k, z["pi"], (win(z)["its_recall"] if win(z)["its_recall"] is not None else z["rho"]["1"]), bool(win(z)["in_window"])) for (c, k, s), z in r.items()]; o.generated = generated_cases(R, load)

