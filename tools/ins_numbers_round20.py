"""Numbers and tables added in the fourth revision loop (experiment 11 and a few counts from stored results).
Called by make_ins_numbers.build(); reads only result files."""
from __future__ import annotations

import numpy as np

U_, SIMS = "u_confirm/natural.json", (("jaccard", "Jac", "Jaccard"), ("tfidf", "Tf", "Words"), ("trigram", "Tri", "Trigrams"))
CASES = (("Da", "DBLP-ACM", "DBLP--ACM"), ("Mo", "Abt-Buy, model number", "Abt--Buy, model no."), ("Ds", "DBLP-Scholar", "DBLP--Scholar"), ("Ag", "Amazon-Google", "Amazon--Google"), ("Ab", "Abt-Buy", "Abt--Buy"))


def hypotheses(R, load, effect, dec, pct):
    J = load(R, "u_confirm/judgement.json"); e = J["estimates"]; w = e["H3"].values(); adj = lambda x: effect(x | {"ci": x["adjusted_ci"]})
    text = {"H1": ("Abt--Buy, model number as key, TF-IDF similarity: residual target finds at least .02 more", adj(e["H1"])), "H2": ("DBLP--ACM, TF-IDF similarity: residual target finds at least .02 more", adj(e["H2"])),
            "H3": ("Natural cases with TF-IDF on words or trigrams: wrong certificates in at most 5\\% of the samples", f"0 to {dec(max(v['rate'] for v in w))} ({len(w)} cases, upper limits at most {dec.up(max(v['upper'] for v in w))})")}
    assert min(v["count"] for v in w) == 0
    return [f"11 & {h} & {t} & {x} & {'supported' if J['supported'][h] else 'not supported'}" + r" \\" for h, (t, x) in text.items()], sum(not v for v in J["supported"].values())


def add_all(R, o, T, load, dec, pct, intc, rv, sp):
    # ---- experiment 11: natural cases with three similarities
    x = load(R, U_); r = {(z["workload"], z["similarity"]): z for z in x["rows"]}; assert all(x["jaccard_rows_equal_experiment_10"].values()); T["tab_sim"] = []
    for N, case, lab in CASES:
        T["tab_sim"].append(r"\multicolumn{12}{@{}l}{" + lab + r"} \\")
        for s, S, name in SIMS:
            z = r[case, s]; h, l, q = z["pattern"]["ahr"], z["pattern"]["slack"], z["paired"]; add = lambda k, v: o.add(f"U{N}{S}{k}", v, U_)
            for a, A in ((h, "Ahr"), (l, "Slack")):
                add(f"{A}Res", dec(a["recall"])); add(f"{A}Low", pct(a["low"])); add(f"{A}Calls", intc(a["calls"])); add(f"{A}Refuse", pct(1 - a["certified"]))
            add("Partner", intc(z["partners"])); add("First", dec(z["rank"]["1"], 2)); add("Scan", intc(z["scan"])); add("More", f"{q['more_partners']:.1f}"); add("MoreCalls", intc(q["more_calls"]))
            T["tab_sim"].append(f"\\quad {name} & {intc(z['partners'])} & {z['below_z0']} & {dec(z['rank']['1'], 2)} & {intc(z['scan'])} & {dec(h['recall'])} & {pct(h['certified'])} & {pct(h['low'], 1)} & {intc(h['calls'])} & {dec(l['recall'])} & {pct(l['low'], 1)} & {intc(l['calls'])}" + r" \\")
        T["tab_sim"].append(r"\addlinespace")
    T["tab_sim"].pop()
    J = load(R, "u_confirm/judgement.json")["estimates"]; o.add("UMoGap", dec(J["H1"]["mean"]), "u_confirm/judgement.json"); o.add("UDaGap", dec(J["H2"]["mean"]), "u_confirm/judgement.json")
    # ---- full chemistry file: the overall-target policy with n = 100, and its decidable recall
    o.add("RAllSlackCheapDec", dec(rv("All", "n100", "slack", "decidable").mean()), "r_confirm")
    # ---- tautomer key on the full file, one run for all numbers of the sentence
    a = [z["all"] for z in sp if "all" in z]; k = "key_baselines/tautomer_split.json, delivered"; c = lambda arm, p: np.mean([z[arm][p]["calibration"] + z[arm][p]["execution"] for z in a])
    more = np.mean([(z["rule"]["ahr"]["decidable"] - z["n100"]["slack"]["decidable"]) * z["facts"]["partners"] * (1 - z["facts"]["undecidable_share"]) for z in a])
    o.add("SplitAllPerPartner", intc((c("rule", "ahr") - c("n100", "slack")) / more), k)      # as for the plausible tautomers: decidable partners, against the policy with n = 100
    # ---- hours of review at one minute per question
    for N in ("Da", "Mo"):
        z = r[dict((a, b) for a, b, _ in CASES)[N], "jaccard"]; o.add(f"U{N}Hours", f"{z['pattern']['ahr']['calls'] / 60:.0f}", U_); o.add(f"U{N}ScanHours", f"{z['scan'] / 60:.0f}", U_)
