"""Numbers and tables added in the third revision loop (experiment 10 and further analyses of stored results).
Called by make_ins_numbers.build(); reads only result files."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

S_ = "s_confirm/*.json"
PAIRS = (("Da", "DBLP-ACM"), ("Ds", "DBLP-Scholar"), ("Ag", "Amazon-Google"), ("Ab", "Abt-Buy"), ("Mo", "Abt-Buy, model number"))
FIELD = (((.95, .10, .01), "Base", "$.95$, $.10$, $.11$"), ((.90, .10, .01), "GoalLow", "$\\gamma=.90$"), ((.98, .10, .01), "GoalHigh", "$\\gamma=.98$"), ((.95, .05, .01), "FloorLow", "$z_0=.05$, $\\theta=.06$"),
         ((.95, .20, .01), "FloorHigh", "$z_0=.20$, $\\theta=.21$"), ((.95, .10, .0), "GapZero", "$\\theta=z_0=.10$"), ((.95, .10, .05), "GapWide", "$\\theta=.15$"))


def pretty(name):
    return name.replace("Abt-Buy, model number", "Abt--Buy, model no.").replace("-S", "--S").replace("-A", "--A").replace("-G", "--G").replace("t-Buy", "t--Buy")


def mean(rows, lab, a, q):
    """mean over seeds; recall and calls over the samples that led to a certificate"""
    if q in ("certified", "low", "wrong"):
        return float(np.mean([r[lab][a][q] for r in rows]))
    v = [(r[lab][a][q], r[lab][a]["certified"]) for r in rows if q in r[lab][a]]
    return float(np.average([x for x, _ in v], weights=[w for _, w in v])) if v else np.nan


def flip(e):
    """criteria with an upper limit are stored with the opposite sign"""
    if not isinstance(e, dict):
        return e
    out = {k: flip(v) for k, v in e.items()}
    if "mean" in e:
        out["mean"] = -e["mean"]
        if e.get("ci"):
            out["ci"] = [-e["ci"][1], -e["ci"][0]]
    return out


def hypotheses(R, load, effect, dec):
    """rows of Table S1 for experiment 10 and the number of hypotheses that failed"""
    J = load(R, "s_confirm/judgement.json"); e = J["estimates"]; up = lambda h: effect(flip(e[h]))
    text = {"H1": ("Full chemistry file, skeleton similarity: overall-target policy delivers less than .02 fewer identifiable partners", up("H1")),
            "H2": ("Full chemistry file: the skeleton key leaves at most 5\\% of the residual partners that the standard keys leave", up("H2")),
            "H3": ("Calls with the estimated number of partners in Eq.~(5) are at most 1.25 times those of the cheaper alternative", up("H3") + f"; DBLP--Scholar: {dec(J['natural']['DBLP-Scholar_call_ratio'])}"),
            "H4": ("The same rule: wrong certificates in at most 5\\% of the samples for every score, key and setting with $\\gamma=.95$", up("H4") + (lambda v: f"; natural pairs: {dec(min(v)) if min(v) else '0'} to {dec(max(v))} ({len(v)} cases, upper limits at most {dec.up(max(d['upper'] for d in J['natural']['wrong'].values()))})")([d["rate"] for d in J["natural"]["wrong"].values()])),
            "H5": ("Abt--Buy with the model number as key: residual target finds at least .02 more", effect(e["H5"]))}
    return [f"10 & {h} & {t} & {x} & {'supported' if J['supported'][h] else 'not supported'}" + r" \\" for h, (t, x) in text.items()], sum(not v for v in J["supported"].values()), J


def exp10(R, o, T, load, dec, pct, intc, rng):
    x = {k: load(R, f"s_confirm/{k}.json")["per_seed"] for k in ("chemistry", "full", "forms", "fields", "natural")}; J = load(R, "s_confirm/judgement.json")
    add = lambda n, v: o.add("S" + n, v, S_)

    def pair(N, rows, lab):
        """both policies on the same samples"""
        for a, A in (("ahr", "Ahr"), ("slack", "Slack")):
            for q, Q, f in (("recall", "Res", dec), ("decidable_recall", "Dec", dec), ("low", "Low", pct), ("wrong", "Wrong", lambda v: pct(v, 1)), ("certified", "Cert", pct), ("calls", "Calls", intc)):
                add(f"{N}{A}{Q}", f(v) if (v := mean(rows, lab, a, q)) == v else "--")
        add(f"{N}Partner", intc(np.mean([r["partners"] for r in rows]))); add(f"{N}Ratio", f"{mean(rows, lab, 'ahr', 'calls') / mean(rows, lab, 'slack', 'calls'):.2f}")
        add(f"{N}AhrMiss", pct(1 - mean(rows, lab, "ahr", "decidable_recall"), 1)); add(f"{N}SlackMiss", pct(1 - mean(rows, lab, "slack", "decidable_recall"), 1))

    # ---- similarity and key in chemistry
    SIM, KEY = {"paper": "Morgan", "skeleton": "skeleton"}, {"standard": "standard", "tautomer": "+ tautomer", "skeleton": "+ skeleton"}
    T["tab_scores"] = []
    first = lambda rows: float(np.mean([r["rank"]["1"] if r["rank"] and r["decidable"] else np.nan for r in rows]))
    def line(lab, rows, N):
        n = [r["partners"] for r in rows]; one = first(rows); lead = f"{lab} & {'$<1$' if 0 < np.mean(n) < .5 else intc(np.mean(n))} & {dec(one, 2) if one == one else '--'}"   # "--": some seeds have no decidable partner
        ok = [r for r in rows if r["status"] == "sampled"]
        if not ok or len(ok) < len(rows):
            assert len(ok) < len(rows) / 2, lab
            add(f"{N}Partner", intc(np.mean(n))); add(f"{N}Scan", intc(np.mean([r["scan"] for r in rows]))); add(f"{N}ExactCalls", intc(np.mean([r["exact_calls"] for r in rows])))
            return intc(np.mean(n)), intc(np.mean([r["scan"] for r in rows]))
        pair(N, rows, "pattern"); add(f"{N}First", dec(first(rows)))
        T["tab_scores"].append(lead + " & " + " & ".join(f"{dec(mean(rows, 'pattern', a, 'decidable_recall'))} & {dec(mean(rows, 'pattern', a, 'recall'))} & {pct(mean(rows, 'pattern', a, 'low'))} & {intc(mean(rows, 'pattern', a, 'calls'))}" for a in ("ahr", "slack")) + r" \\")
    for w, W, lab in (("all", "All", "Full file"), ("A", "A", "Workload A"), ("B", "B", "Workload B")):
        T["tab_scores"].append(rf"\multicolumn{{11}}{{@{{}}l}}{{\emph{{{lab}}}}} \\")
        for k in ("standard", "tautomer", "skeleton"):
            scans = []
            for s in ("paper", "skeleton"):
                rows = [r for r in (x["full"] if w == "all" else x["chemistry"]) if (r["workload"], r["similarity"], r["key"]) == (w, s, k)]
                if rows:
                    scans.append(line(f"\\quad {SIM[s]}, {KEY[k]}", rows, f"{W}{'Morgan' if s == 'paper' else 'Skel'}{k.title()}"))
            if any(scans):          # complete scans: one row for both similarities
                (n, a), (m, b) = scans; assert n == m
                T["tab_scores"].append(rf"\quad {KEY[k]} key & {'$<1$' if n == '0' else n} & \multicolumn{{9}}{{l}}{{scan: {a} calls (Morgan), {b} (skeleton)}} \\")
        T["tab_scores"].append(r"\midrule")
    T["tab_scores"].append(r"\multicolumn{11}{@{}l}{\emph{Full file, more plausible tautomers, skeleton similarity}} \\")
    left = []
    for g, G, lab in (("no_enol", "Enol", "no new enol"), ("hetero", "Hetero", "same sp$^3$ carbons"), ("score", "Score", "not less stable")):
        for k in ("standard", "skeleton"):
            r_ = line(f"\\quad {lab}, {KEY[k]}", [r for r in x["forms"] if (r["generator"], r["key"]) == (g, k)], f"{G}Skel{k.title()}")
            if r_:
                left.append(r_)
    assert left == sorted(left, key=lambda v: v[1])
    T["tab_scores"].append(rf"\quad the three, + skeleton key & {min(int(n) for n, _ in left)}--{max(int(n) for n, _ in left)} & \multicolumn{{9}}{{l}}{{scan: {left[0][1]} to {left[-1][1]} calls}} \\")
    add("FormsGapMax", dec(max(mean(v, "pattern", "ahr", "decidable_recall") - mean(v, "pattern", "slack", "decidable_recall") for g in ("no_enol", "hetero", "score") for v in [[r for r in x["forms"] if (r["generator"], r["key"]) == (g, "standard")]])))
    std = [r for r in x["full"] if (r["similarity"], r["key"]) == ("skeleton", "standard")]; pap = [r for r in x["full"] if (r["similarity"], r["key"]) == ("paper", "standard")]
    pair("AllEq", std, "eq5")                                              # the arm of H1
    f = lambda q, a="ahr": np.array([r["eq5"][a][q] for r in std]); und = np.mean([1 - r["decidable"] / r["partners"] for r in std]); share = np.mean([(r["exact"] - r["wrong_exact"]) / (r["exact"] - r["wrong_exact"] + r["partners"]) for r in std])
    whole = lambda a: np.mean([(r["exact"] - r["wrong_exact"] + r["eq5"][a]["recall"] * r["partners"]) / (r["exact"] - r["wrong_exact"] + r["partners"] + r["below_z0"]) for r in std])
    T["row_skeleton"] = [f"\\quad skeleton similarity$^\\ddagger$ & {dec(share, 2)} & {pct(und)} & {dec(np.mean([r['slack_goal'] for r in std]), 2)} & " + " & ".join(
        f"{dec(f('decidable_recall', a).mean())} & {dec(f('recall', a).mean())} & {dec(whole(a))} & {pct(f('low', a).mean(), 1)} & {dec(np.mean([r['eq5'][a]['calls'] / r['scan'] for r in std]), 2)}" for a in ("ahr", "slack")) + r" \\"]
    add("GapSkeleton", dec(float((f("decidable_recall") - f("decidable_recall", "slack")).mean()))); add("GapMorgan", dec(float(np.mean([r["eq5"]["ahr"]["decidable_recall"] - r["eq5"]["slack"]["decidable_recall"] for r in pap]))))
    e = flip(J["estimates"]["H1"]); add("GapSkeletonHolm", rng(e["ci"], 3, dec)); e = flip(J["estimates"]["H2"]); add("KeyLeft", pct(e["mean"], 1)); add("KeyLeftUpper", pct(e["ci"][1], 1))
    k_ = [r for r in x["full"] if (r["similarity"], r["key"]) == ("skeleton", "skeleton")]; add("KeyLeftUnd", pct(1 - sum(r["decidable"] for r in k_) / sum(r["partners"] for r in k_)))
    for W in "AB":
        for s, N in (("paper", "Morgan"), ("skeleton", "Skel")):
            v = [r for r in x["chemistry"] if (r["workload"], r["similarity"], r["key"]) == (W, s, "standard")]
            add(f"Gap{W}{N}", dec(mean(v, "pattern", "ahr", "decidable_recall") - mean(v, "pattern", "slack", "decidable_recall")))
    add("AllCallsSaved", pct(1 - mean(std, "eq5", "ahr", "calls") / mean(pap, "eq5", "ahr", "calls")))
    add("AllCallsSavedRule", pct(1 - mean(std, "pattern", "ahr", "calls") / mean(pap, "pattern", "ahr", "calls")))
    fb = load(R, "s_confirm/skeleton_fallback.json"); add("FallStructures", str(fb["fallback"])); add("FallRecords", str(fb["records"])); assert not fb["no_key"]
    o.add("ShareBias", pct(max(abs(r["relative_bias"]) for r in load(R, "proof_checks/share.json")), 1), "proof_checks/share.json")

    # ---- fields of the contract
    T["tab_fields"], T["tab_rules"] = [], []; key = lambda r: (r["goal"], r["z0"], r["gap"]); names = [("A", "A", "Chemistry A"), ("St", "statements", "Statements, all")] + [(N, n, pretty(n)) for N, n in PAIRS]
    for N, w, lab in names:
        rows = [r for r in x["fields"] + x["natural"] if r["workload"] == w]; full = {}
        for f_, F, flab in FIELD:
            v = [r for r in rows if key(r) == f_]; g = lambda a, q: mean(v, "pattern", a, q); show = lambda a, q, fmt: fmt(y) if (y := g(a, q)) == y else "--"; full[F] = g("ahr", "calls")
            for q, Q, fmt in (("certified", "Cert", pct), ("recall", "Res", dec), ("low", "Low", lambda z: pct(z, 1)), ("calls", "Calls", intc)):
                add(f"F{N}{F}{Q}", show("ahr", q, fmt)); add(f"F{N}{F}Slack{Q}", show("slack", q, fmt))
            add(f"F{N}{F}Refuse", pct(1 - g("ahr", "certified"))); add(f"F{N}{F}Below", intc(np.mean([r["below_z0"] for r in v])))
            T["tab_fields"].append(f"{lab if F == 'Base' else ''} & {flab} & {intc(np.mean([r['below_z0'] for r in v]))} & {show('ahr', 'certified', pct)} & {show('ahr', 'recall', dec)} & {show('ahr', 'low', pct)} & {show('ahr', 'calls', intc)} & "
                                   f"{show('slack', 'recall', dec)} & {show('slack', 'low', pct)} & {show('slack', 'calls', intc)}" + r" \\")
        T["tab_fields"].append(r"\midrule"); add(f"F{N}FloorSaves", pct(1 - full["FloorHigh"] / full["Base"]))
    T["tab_fields"].pop()

    # ---- the three rules for n
    base = lambda rows: [r for r in rows if key(r) == (.95, .10, .01)]
    for N, lab, v in [("St", "Statements, all", base([r for r in x["fields"] if r["workload"] == "statements"])), ("All", "Chemistry, all", pap)] + [(N, pretty(n), base([r for r in x["natural"] if r["workload"] == n])) for N, n in PAIRS[1:2]]:
        c = {l: mean(v, l, "ahr", "calls") for l in ("n100", "eq5", "pattern")}; size = {l: mean(v, l, "ahr", "n") for l in c}
        for l, L in (("n100", "Hundred"), ("eq5", "Eq"), ("pattern", "Pattern")):
            add(f"N{N}{L}Calls", intc(c[l])); add(f"N{N}{L}Size", intc(size[l])); add(f"N{N}{L}Res", dec(mean(v, l, "ahr", "recall")))
        add(f"N{N}Ratio", f"{c['pattern'] / min(c['n100'], c['eq5']):.2f}")
        T["tab_rules"].append(f"{lab} & " + " & ".join(f"{intc(size[l])} & {dec(mean(v, l, 'ahr', 'recall'))} & {pct(mean(v, l, 'ahr', 'wrong'), 1)} & {intc(c[l])}" for l in ("n100", "eq5", "pattern")) + r" \\")
    e = flip(J["estimates"]["H3"]); add("RuleWorst", f"{max(max(v['ci'][1] for v in e.values() if isinstance(v, dict) and 'ci' in v), J['natural']['DBLP-Scholar_call_ratio']):.2f}")
    wrong = flip(J["estimates"]["H4"]); w_ = [v for v in wrong.values() if isinstance(v, dict) and "mean" in v]; nat = J["natural"]["wrong"].values()
    add("WrongMax", pct.up(max([v["mean"] for v in w_] + [v["rate"] for v in nat]), 1)); add("WrongUpper", pct(max([v["ci"][1] for v in w_] + [v["upper"] for v in nat]), 1)); add("WrongCases", str(len(w_) + len(nat)))

    # ---- calls of single samples
    T["tab_calls"] = []; both = [("Chemistry A", [r for r in x["chemistry"] if (r["workload"], r["similarity"], r["key"]) == ("A", "paper", "standard")]), ("Chemistry B", [r for r in x["chemistry"] if (r["workload"], r["similarity"], r["key"]) == ("B", "paper", "standard")]),
        ("Chemistry, all", pap), ("Statements, all", base([r for r in x["fields"] if r["workload"] == "statements"])), ("1{,}000 statements", base([r for r in x["fields"] if r["workload"] == "statements4000"]))] + [(pretty(n), base([r for r in x["natural"] if r["workload"] == n])) for _, n in PAIRS]
    for (lab, v), N in zip(both, ("A", "B", "All", "St", "Eighty", "Da", "Ds", "Ag", "Ab", "Mo")):
        cell = []
        for a, A in (("ahr", "Ahr"), ("slack", "Slack")):
            lo, hi = (np.mean([r["pattern"][a]["calls_p10_p90"][i] for r in v if "calls" in r["pattern"][a]]) for i in (0, 1)); low = [r["pattern"][a]["low"] for r in v]
            add(f"P{N}{A}Ten", intc(lo)); add(f"P{N}{A}Ninety", intc(hi)); cell += [intc(mean(v, "pattern", a, "calls")), f"{intc(lo)}--{intc(hi)}", f"{pct(min(low))}--{pct(max(low))}" if len(v) > 1 else pct(low[0])]
        T["tab_calls"].append(f"{lab} & " + " & ".join(cell) + r" \\")

    # ---- Abt-Buy with the model number as key: row of the natural table
    z = next(r for r in x["natural"] if r["workload"] == PAIRS[-1][1] and key(r) == (.95, .10, .01)); h, s = z["pattern"]["ahr"], z["pattern"]["slack"]; ok = z["exact"] - z["wrong_exact"]; pair("Mo", [z], "pattern")
    queries = z["exact"] + z["residual"]; add("MoQueries", intc(queries)); add("MoExact", intc(z["exact"])); add("MoWrongExact", str(z["wrong_exact"])); add("MoResidual", intc(z["residual"])); add("MoShare", pct(ok / queries)); add("MoGoal", dec(z["slack_goal"], 2))
    add("MoFirst", dec(z["rank"]["1"], 2)); add("MoBelow", str(z["below_z0"])); add("MoGap", dec(h["recall"] - s["recall"])); add("MoMore", f"{sum(int(k) * v for k, v in z['pattern']['more_partners'].items()) / sum(z['pattern']['more_partners'].values()):.1f}"); add("MoMoreCalls", intc(h["calls"] - s["calls"]))
    e = J["estimates"]["H5"]; add("MoHyp", dec(e["mean"])); add("MoRefuse", pct(1 - h["certified"])); add("MoScan", intc(z["scan"])); add("MoThetaCalls", intc(z["fixed"]["0"][1]))
    T["row_model"] = [f"Abt--Buy, model no.$^*$ & {intc(queries)} & {dec(ok / queries, 2)} & {z['partners']} & {dec(z['rank']['1'], 2)} & {intc(h['n'])} & {dec(h['recall'])} & {pct(h['certified'])} & {pct(h['low'], 1)} & {dec(h['calls'] / z['scan'], 2)} & "
                      f"{dec(z['slack_goal'], 2)} & {dec(s['recall'])} & {pct(s['low'], 1)} & {dec(s['calls'] / z['scan'], 2)}" + r" \\"]


def stored(R, o, T, load, dec, pct, intc, W, ARM, rv, fa):
    """further analyses of results that existed before round 16"""
    from scipy.stats import binom, hypergeom
    # ---- Table 2: decidable recall beside residual recall
    st, ch, fu, na = (load(R, "g_confirm", f"{k}.json")["per_seed"] for k in ("statements", "chemistry", "full", "natural")); g_ = "g_confirm/*.json"
    rows = [("A", "Chemistry A", [x["A"] for x in ch if "A" in x]), ("B", "Chemistry B", [x["B"] for x in ch if "B" in x]), ("All", "Chemistry, all", [x["all"] for x in fu]), ("Nat", "Statements, all", [x["natural"] for x in st]),
            ("Eighty", "\\quad 1{,}000 + 4{,}000 exact", [x["pi80"] for x in st]), ("Ninety", "\\quad 1{,}000 + 9{,}000 exact", [x["pi90"] for x in st])] + [(N, n.replace("-", "--"), [x]) for (N, n), x in zip(PAIRS, na)]
    eq = {N: v for n, v, _ in o.rows if n.startswith("G") and n.endswith("Equal") for N in [n[1:-5]]}; T["tab_raised_main"], T["tab_raised_low"] = [], []; mark = {"Ag": "$^a$", "Ab": "$^b$"}
    for N, lab, v in rows:
        m = lambda t, q: float(np.nanmean([x[t].get(q, np.nan) for x in v])); base = m("residual", "calls")
        def cell(t):
            if m(t, "certified_rate") == 0:
                return r"\multicolumn{4}{c}{refuses}"
            star = mark[N] if m(t, "certified_rate") < .995 else ""; d = "--" if N in mark or N in ("Da", "Ds") else dec(m(t, "decidable"))
            return f"{d} & {dec(m(t, 'recall'))} & {pct(m(t, 'below'))} & {m(t, 'calls') / base:.2f}{star}"
        for t, Q in (("residual", "Own"), ("overall0.98", "Eight"), ("overall0.99", "Nine")):
            o.add(f"G{N}{Q}Dec", dec(m(t, "decidable")) if m(t, "decidable") == m(t, "decidable") else "--", g_)
        T["tab_raised_main"].append(f"{lab} & {eq[N]} & {'--' if N in dict(PAIRS) else dec(m('residual', 'decidable'))} & {dec(m('residual', 'recall'))} & {cell('overall0.98')} & {cell('overall0.99')}" + r" \\"); T["tab_raised_low"].append(f"{lab} & {cell('overall0.97')}" + r" \\")
    # ---- what an overall target can reach if partners score below the floor
    for N, p in zip(("Da", "Ds", "Ag", "Ab"), load(R, "n_confirm/n_confirm.json")["pairs"]):
        z = p["sizes"]; ok = z["exact"] - z["exact_wrong"]; top = lambda r: (ok + r * z["residual_partners"]) / z["queries_with_partner"]
        o.add(f"N{N}Ceiling", dec(top(1)), "n_confirm/n_confirm.json"); o.add(f"N{N}EqualWhole", dec(top(.95)), "n_confirm/n_confirm.json"); o.add(f"N{N}TwentyCalls", intc(p["fixed"]["20"]["calls"]), "n_confirm/n_confirm.json"); o.add(f"N{N}TwentyRes", dec(p["fixed"]["20"]["recall"]), "n_confirm/n_confirm.json")
        if N in ("Ag", "Ab"):
            x = next(y for y in load(R, "delivered/choices.json")["per_seed"] if y.get("pair") == p["pair"])["size"]["800"]["overall0.98"]; o.add(f"N{N}EightWhole", dec(top(x["recall"])), "delivered/choices.json")
        o.add(f"N{N}GoalFour", dec(p["rule"]["_goal"], 4), "n_confirm/n_confirm.json")
    # ---- spread over seeds, sample size
    for w in W:
        v = rv(w, ARM[w], "slack", "below_got"); o.add(f"R{w}SlackLowRange", f"{'under 1\\%' if 0 < v.min() < .01 else pct(v.min())} to {pct(v.max())}", "r_confirm")
    tc = [x for x in load(R, "t_confirm/chemistry.json")["per_seed"] if x["workload"] == "all"]; T["tab_low_range"] = []; ratio = {}
    names = (("A", "Chemistry A"), ("B", "Chemistry B"), ("All", "Chemistry, all"), ("Nat", "Statements, all"), ("Eighty", "\\quad 1{,}000 + 4{,}000 exact"), ("Ninety", "\\quad 1{,}000 + 9{,}000 exact"))
    for lab, ah, sl in [(l, rv(w, ARM[w], "ahr", "below_got"), rv(w, ARM[w], "slack", "below_got")) for w, l in names] + [(l, *(np.array([x["all"]["rule"][a]["below_got"] for x in tc if x["rule"] == k]) for a in ("ahr", "slack"))) for k, l in (("no_enol", "No new enol"), ("hetero", "Same sp$^3$ carbons"), ("score", "Not less stable"))]:
        T["tab_low_range"].append(f"{lab} & {len(ah)} & " + " & ".join(f"{pct(v.mean(), 1)} & {pct(v.min(), 1)} & {pct(np.median(v), 1)} & {pct(v.max(), 1)}" for v in (ah, sl)) + r" \\")
    for k, K in (("no_enol", "Enol"), ("hetero", "Hetero"), ("score", "Score")):
        v = np.array([x["all"]["rule"]["slack"]["below_got"] for x in tc if x["rule"] == k]); o.add(f"PT{K}SlackLowRange", f"{pct(v.min())} to {pct(v.max())}", "t_confirm")
        y = [x["all"] for x in tc if x["rule"] == k]; c = lambda arm, a: np.mean([z[arm][a]["calls"] for z in y]); ratio[k] = c("rule", "ahr") / c("n100", "ahr")
        gain = np.mean([(z["rule"]["ahr"]["got_decidable"] - z["n100"]["slack"]["got_decidable"]) * z["facts"]["partners"] * (1 - z["facts"]["undecidable_share"]) for z in y]); o.add(f"PT{K}PerPartner", intc((c("rule", "ahr") - c("n100", "slack")) / gain), "t_confirm")
    calls = lambda w, arm: (rv(w, arm, "ahr", "calibration") + rv(w, arm, "ahr", "execution")).mean()
    o.add("EqNat", f"{calls('Nat', 'rule') / calls('Nat', 'n100'):.2f}", "r_confirm"); o.add("EqAll", f"{calls('All', 'rule') / calls('All', 'n100'):.2f}", "r_confirm"); o.add("EqPlausible", f"{min(ratio.values()):.2f} to {max(ratio.values()):.2f}", "t_confirm")
    ds = next(r for r in load(R, "s_confirm/natural.json")["per_seed"] if r["workload"] == "DBLP-Scholar" and (r["goal"], r["z0"], r["gap"]) == (.95, .10, .01)); o.add("EqDs", f"{ds['eq5']['ahr']['calls'] / ds['n100']['ahr']['calls']:.1f}", "s_confirm")
    # ---- exact probability of a wrong certificate: limits are nested, so it is the probability that the largest failing limit passes
    lad, worst = (0, 50, 20, 10, 5, 3, 2, 1), []
    allow = lambda n: max((c for c in range(int(.05 * n) + 1) if binom.cdf(c, n, .05) <= .05), default=-1)
    for w in W:
        for s in W[w]:
            N = int(round(s["facts"]["partners"])); bad = next((r for k_ in lad if (r := s["facts"]["fixed"][str(k_)]["recall"]) < .95), None)
            for n in {100, int(s["rule"]["_n"])} | {int(q) for q in s.get("sweep", {})}:
                if bad is not None and n < N and allow(n) >= 0:
                    worst.append((float(hypergeom.cdf(allow(n), N, round((1 - bad) * N), n)), w, n))
    top = max(worst); o.add("RExactMax", pct(top[0], 1), "hypergeometric"); o.add("RExactSettings", intc(len(worst)), "hypergeometric"); print("largest exact probability of a wrong certificate", top)
    # ---- SUPG as released: selects every pair if the bound is negative
    B, BL = ("0.0625", "0.125", "0.25", "0.5", "1.0", "2.0", "4.0"), ("$1/16$", "$1/8$", "$1/4$", "$1/2$", "1", "2", "4"); T["tab_supg_public"] = []; pub, clip = {}, {}
    ms, mf, mn = (load(R, f"delivered/{k}.json")["per_seed"] for k in ("more_statements", "more_full", "more_natural")); cho = load(R, "delivered/choices.json")["per_seed"]; sch = load(R, "delivered/choices_scholar.json")
    rank = {"All": [x["all"] for x in mf], "Nat": [x["natural"] for x in ms], "Eighty": [x["pi80"] for x in ms]} | {N: [y["supg"] | {"budgets": y["budgets"]}] for N, n in PAIRS[:2] for y in mn if y["pair"] == n}
    sim = {"All": [x["all"]["proxy"] for x in cho if "all" in x], "Nat": [x["natural"]["proxy"] for x in cho if "natural" in x], "Eighty": [x["pi80"]["proxy"] for x in cho if "pi80" in x], "Da": [x["proxy"] for x in cho if x.get("pair") == "DBLP-ACM"], "Ds": [sch["proxy"]]}
    for N, lab in (("All", "Chemistry, all"), ("Nat", "Statements, all"), ("Eighty", "1{,}000 statements"), ("Da", "DBLP--ACM"), ("Ds", "DBLP--Scholar")):
        for proxy, plab in (("rank", "rank"), ("sim", "sim.")):
            cells = []
            for b in B:
                if proxy == "rank":
                    v = [(x["supg_rank_public"], x["supg_rank"], x["ahr"]) if b == "1.0" else (x["budgets"][b]["supg_rank_public"], x["budgets"][b]["supg_rank"], x["ahr"]) for x in rank[N] if b == "1.0" or b in x["budgets"]]
                else:
                    v = [(x[b]["public"], x[b]["formulas"], x[b]["ahr"]) for x in sim[N] if b in x]
                if not v:
                    cells += ["--", "--"]; continue
                z = lambda i, q: np.mean([y[i][q] for y in v]); r = z(0, "calls") / z(2, "calls"); pub.setdefault(N, []).append((r, z(0, "below"))); clip.setdefault(N, []).append((z(1, "calls") / z(2, "calls"), z(1, "below"), z(1, "recall"), proxy, b)); cells += [pct(z(0, "below"), 1), f"{r:.2f}" if r < 10 else f"{r:.1f}"]
            T["tab_supg_public"].append(f"{lab}, {plab} & " + " & ".join(cells) + r" \\")
        r = [y[0] for y in pub[N]]; o.add(f"XP{N}Min", f"{min(r):.2f}", "delivered/*.json"); o.add(f"XP{N}Max", f"{max(r):.1f}", "delivered/*.json"); o.add(f"XP{N}Low", pct(max(y[1] for y in pub[N]), 1), "delivered/*.json")
    o.add("XPLow", pct(max(y[1] for v in pub.values() for y in v), 1), "delivered/*.json"); every = [y[0] for v in pub.values() for y in v]; o.add("XPMin", f"{min(every):.2f}", "delivered/*.json"); o.add("XPMax", f"{max(every):.0f}", "delivered/*.json"); T["_budgets"] = [" & ".join(rf"\multicolumn{{2}}{{c}}{{{b}}}" for b in BL)]
    get = lambda N, p, b: next(y for y in clip[N] if y[3:] == (p, b)); T["tab_supg_main"] = []
    for N, lab in (("All", "Chemistry, all"), ("Nat", "Statements, all"), ("Eighty", "1{,}000 statements"), ("Da", "DBLP--ACM"), ("Ds", "DBLP--Scholar")):
        a = rank[N]; c = lambda y: f"{dec(y[2])} & {pct(y[1])} & {y[0]:.2f}"
        T["tab_supg_main"].append(f"{lab} & {dec(np.mean([x['ahr']['recall'] for x in a]))} & {pct(np.mean([x['ahr']['below'] for x in a]))} & {c(get(N, 'rank', '0.125'))} & {c(get(N, 'sim', '0.125'))} & {c(get(N, 'sim', '1.0'))} & {pct(max(y[1] for y in pub[N]))} & {min(y[0] for y in pub[N]):.2f}--{max(y[0] for y in pub[N]):.1f}" + r" \\")
    w = next(x for x in cho if x.get("pair") == "DBLP-Scholar")["proxy"]; r = [w[b]["formulas"]["calls"] / w[b]["ahr"]["calls"] for b in w]; o.add("XSDsRuleRange", f"{min(r):.2f} to {max(r):.2f}", "delivered/choices.json"); assert max(w[b]["formulas"]["below"] for b in w) == 0

    # ---- keys: released preset, skeleton
    er = load(R, "key_baselines/engine_rows.json")["methods"]; kr = load(R, "key_baselines/key_rules.json")["methods"]; kb = load(R, "key_baselines/result.json")["methods"]; e_ = "key_baselines/engine_rows.json"
    old = load(R, "key_baselines/released_preset.json")["runs"]; assert all(er[f"ahr_{k}"][s]["calls"] == old[k][s]["calls"] for k in old for s in old[k])       # the corrected engine gives the calls of the earlier preset runs
    T["tab_keys_main"] = []
    def keyrow(lab, d, N=None):
        q = lambda k: float(np.mean([y[k] for y in d.values()])); stt = sorted({y["status"] for y in d.values() if y.get("status") not in (None, "none")}) or ["--"]
        T["tab_keys_main"].append(f"{lab} & {dec(q('recall'))} & {dec(q('tautomer_recall'))} & {intc(q('calls'))} & {', '.join(stt)}" + r" \\")
        if N:
            o.add(f"E{N}Rec", dec(q("recall")), e_); o.add(f"E{N}Tau", dec(q("tautomer_recall")), e_); o.add(f"E{N}Calls", intc(q("calls")), e_)
    keyrow("InChIKey", kb["inchikey"]); keyrow("\\quad + connectivity key", kr["connectivity_loose_verified"]); keyrow("\\quad + tautomer key", kr["tautomer_loose_verified"]); keyrow("\\quad + skeleton key", er["skeleton_rule"], "SkeletonRule"); T["tab_keys_main"].append(r"\midrule")
    keyrow("Standard keys, 3 candidates checked", er["top3_standard"], "StdThree"); keyrow("Standard keys, block scan", kb["exhaustive_standard"]); keyrow("\\sys, standard keys", er["ahr_standard"], "Std"); keyrow("\\sys, standard keys, skeleton similarity", er["ahr_skeleton_similarity"], "StdSkel"); T["tab_keys_main"].append(r"\midrule")
    keyrow("Tautomer key, 3 candidates checked", er["top3_tautomer"], "TautThree"); keyrow("Skeleton key, 3 candidates checked", er["top3_skeleton"], "SkelThree"); keyrow("\\sys, tautomer key", er["ahr_tautomer"], "Taut"); keyrow("\\sys, skeleton key", er["ahr_skeleton"], "Skel")
    o.add("EWrong", f"{np.mean([y['wrong_links'] for y in er['ahr_standard'].values()]):.1f}", e_); c = [y["calls"] for y in er["ahr_standard"].values()]; o.add("EStdRange", f"{intc(min(c))} to {intc(max(c))}", e_); assert len({round(np.mean([y['wrong_links'] for y in v.values()]), 6) for k, v in er.items()}) == 1
    o.add("EGroupMax", str(max(int(k) for y in er["skeleton_rule"].values() for k in y["groups"])), e_); grp = [y["groups"] for y in er["skeleton_rule"].values()]; o.add("EGroupShared", pct(np.mean([1 - g["1"] / sum(g.values()) for g in grp]), 1), e_)
    # ---- the nine DAVIS molecules without an entry of the same identifier
    no = load(R, "key_baselines/natural_other.json"); n_ = "key_baselines/natural_other.json"; strict = [r for r in no["rows"] if r["proposed_by"]["inchikey"]]; conn = [r for r in no["rows"] if r["proposed_by"]["connectivity"] and not r["proposed_by"]["inchikey"]]; taut = [r for r in no["rows"] if not r["proposed_by"]["connectivity"] and r["proposed_by"]["skeleton"]]
    word = ("no", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"); o.add("OtherAll", word[len(no["rows"])], n_); o.add("OtherStrict", word[len(strict)], n_); o.add("OtherConn", word[len(conn)], n_); o.add("OtherTaut", word[len(taut)], n_)
    assert all(e["rank"] == 1 for r in taut for e in r["entries"]); o.add("OtherSim", " to ".join(dec(f(e["similarity"] for r in taut for e in r["entries"]), 2) for f in (min, max)), n_)
    for q, Q in (("connectivity", "Conn"), ("tautomer", "Taut"), ("skeleton", "Skel")):
        o.add(f"Shared{Q}", intc(no["values_shared_by_several_entries"][q]), n_)
    o.add("DavisAll", str(no["davis"]), n_); o.add("DavisCollection", intc(no["collection"]), n_)
    T["tab_other"] = []
    for r in sorted(no["rows"], key=lambda r: (not r["proposed_by"]["inchikey"], not r["proposed_by"]["connectivity"], int(r["cid"]))):
        for i, e in enumerate(r["entries"]):
            level = "InChIKey" if "inchikey" in e["keys"] else "connectivity" if "connectivity" in e["keys"] else "tautomer, skeleton"
            T["tab_other"].append(f"{r['cid'] if not i else ''} & {e['cid']} & {level} & {dec(e['similarity'], 2)} & {e['rank']} & {dec(e['skeleton_similarity'], 2)} & {e['skeleton_rank']}" + r" \\")
    wc = load(R, "key_baselines/workload_counts.json"); w_ = "key_baselines/workload_counts.json"
    for q, Q in (("rows", "Rows"), ("without_target", "Dropped"), ("targets", "Targets"), ("structures", "Structures"), ("pairs_by_string", "String"), ("A_drawn", "ADrawn"), ("B_drawn", "BDrawn"), ("A_records_of_targets", "AAll"), ("B_records_of_targets", "BAll"), ("A_shared_701_702", "AShared"), ("B_shared_701_702", "BShared")):
        o.add(f"Wc{Q}", intc(wc[q]), w_)
    calls_ = (rv("All", "rule", "ahr", "calibration") + rv("All", "rule", "ahr", "execution")).mean(); o.add("RAllAhrHours", intc(calls_ / 60), "r_confirm")
    pc = load(R, "proof_checks/round16.json"); r_ = [dec(v, 4) for v in pc["bound"]["recalls"]]; o.add("BoundRecalls", ", ".join(r_[:-1]) + " and " + r_[-1], "proof_checks/round16.json"); o.add("BoundAbove", pct(pc["bound"]["bound_above_recall"], 1), "proof_checks/round16.json"); o.add("BoundWrong", pct(pc["bound"]["wrong_certificate"], 1), "proof_checks/round16.json"); assert not pc["condition"]["violations"]; o.add("CondChecked", f"{pc['condition']['combinations'] / 1e6:.1f}", "proof_checks/round16.json")
    o.add("PatternWrong", pct(max(x["pattern"] for x in pc["pattern"]), 1), "proof_checks/round16.json"); o.add("PeekWrong", pct(max(x["looks at ranks"] for x in pc["pattern"]), 1), "proof_checks/round16.json")
