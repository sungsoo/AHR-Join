"""Numbers, tables and the result figure added in the fifth revision loop (experiment 12). Called by make_ins_numbers.build(); reads only result files."""
from __future__ import annotations

import re

import numpy as np

V_, P_ = "v_confirm/natural.json", "v_confirm/sharp.json"
CASES = (("Ag", "Amazon-Google", "Amazon--Google"), ("Da", "DBLP-ACM", "DBLP--ACM"), ("Ds", "DBLP-Scholar, second half", "DBLP--Scholar, second half"), ("Ab", "Abt-Buy", "Abt--Buy (exploration)"))
SCORES = (("jaccard", "Jac", "Jaccard"), ("tfidf", "Tf", "TF-IDF, words"), ("trigram", "Tri", "TF-IDF, trigrams"), ("neural", "Neu", "Embedding"), ("learned", "Lea", "Learned"))
KEYS = (("name", "First", "first"), ("rare", "Rare", "further"))


def hypotheses(R, load, effect, dec, pct):
    J = load(R, "v_confirm/judgement.json"); e, s = J["estimates"], J["supported"]; adj = lambda x, f=dec: f"{f(x)}"
    iv = lambda x: f"[{dec(x['adjusted_ci'][0])}, {dec(x['adjusted_ci'][1])}]"; both = lambda h, v: "; ".join(f"{n}: {dec(e[h][k][v])} {iv(e[h][k])}" for k, n in (("trigram", "trigrams"), ("learned", "learned")))
    w = e["H5"].values(); r = e["H4"]
    text = {"H1": ("Amazon--Google: after a further key the share of residual partners ranked first is at least .05 lower (trigrams and learned score)", both("H1", "difference")),
            "H2": ("Amazon--Google, further key: residual target finds at least .02 more than the overall-target policy (both scores)", both("H2", "mean")),
            "H3": ("Amazon--Google, further key, trigrams: at most .75 of the calls of a complete scan", f"{dec(e['H3']['ratio']['mean'])} {iv(e['H3']['ratio'])}"),
            "H4": ("DBLP--Scholar, second half, further key, trigrams: policies differ by less than .01 in recall and 5\\% in calls", f"recall {dec(r['recall']['mean'])}, calls {dec(r['calls']['mean'])} (both chose the same limit in every sample)"),
            "H5": ("All cases, keys and scores: wrong certificates in at most 5\\% of the samples", f"0 to {dec(max(v['rate'] for v in w))} ({len(w)} cases, upper limits at most {dec.up(max(v['upper'] for v in w))})")}
    return [f"12 & {h} & {t} & {x} & {'supported' if s[h] else 'not supported'}" + r" \\" for h, (t, x) in text.items()], sum(not v for v in s.values()), len(text)


def add_all(R, o, T, load, dec, pct, intc):
    x, sh = load(R, V_), load(R, P_); r = {(z["workload"], z["key"], z["score"]): z for z in x["rows"]}; q = {(z["workload"], z["key"], z["score"]): z for z in sh["rows"]}
    T["tab_better"], T["tab_better_full"], T["tab_better_overall"] = [], [], []
    for N, case, lab in CASES:
        T["tab_better_full"].append(r"\multicolumn{10}{@{}l}{" + lab + r"} \\"); T["tab_better_overall"].append(r"\multicolumn{12}{@{}l}{" + lab + r"} \\")
        for k, K, kn in KEYS:
            for s, S, sn in SCORES:
                z, b = r[case, k, s], q[case, k, s]; add = lambda n, v, src=V_: o.add(f"V{N}{K}{S}{n}", v, src); ok = z["status"] == "sampled"
                add("First", dec(z["first"], 2)); add("Partner", intc(z["partners"])); add("Scan", intc(z["scan"]))
                if ok:
                    a, p, g = z["ahr"], z["all95"], b["sharp"]
                    add("AhrRes", dec(a["recall"])); add("AhrLow", pct(a["low"], 1)); add("AhrCalls", intc(a["calls"])); add("AhrCert", pct(a["certified"])); add("AhrCost", pct(a["calls"] / z["scan"]))
                    add("PlanRes", dec(p["recall"])); add("PlanLow", pct(p["low"], 1)); add("PlanCalls", intc(p["calls"]))
                    add("OverRes", dec(g["recall"]), P_); add("OverLow", pct(g["low"]), P_); add("OverCalls", intc(g["calls"]), P_); add("OverMore", f"{b['paired']['partners']:.0f}", P_); add("OverMoreCalls", intc(b["paired"]["more_calls"]), P_)
                    four = lambda d: f"{dec(d['recall'])} & {pct(d['certified'])} & {pct(d['low'], 1)} & {intc(d['calls'])}"
                    cells, over = four(a), f"{dec(z['goals']['all95'])} & {four(p)} & {dec(b['goal'])} & {four(g)}"
                    if N in ("Ag", "Ds") and s in ("trigram", "learned"):
                        T["tab_better"].append(f"{lab.split(',')[0]} & {kn} & {dec(z['exact_share'], 2)} & {'trigrams' if s == 'trigram' else 'learned'} & {intc(z['partners'])} & {dec(z['first'], 2)} & {intc(z['scan'])} & "
                                               f"{dec(a['recall'])} & {pct(a['low'])} & {intc(a['calls'])} & {dec(g['recall'])} & {pct(g['low'])} & {intc(g['calls'])}" + r" \\")
                else:
                    cells = r"\multicolumn{4}{c}{complete scan: at most 100 partners}"; over = r"\multicolumn{10}{c}{complete scan: at most 100 partners}"
                T["tab_better_full"].append(f"\\quad {kn} & {sn} & {intc(z['partners'])} & {z['below_z0']} & {dec(z['first'], 2)} & {intc(z['scan'])} & {cells}" + r" \\"); T["tab_better_overall"].append(f"\\quad {kn} & {sn} & {over}" + r" \\")
        T["tab_better_full"].append(r"\addlinespace"); T["tab_better_overall"].append(r"\addlinespace")
        z = r[case, "rare", "jaccard"]; w = r[case, "name", "jaccard"]
        for n, v in (("Exact", dec(z["exact_share"], 2)), ("ExactFirst", dec(w["exact_share"], 2)), ("Residual", intc(z["residual"])), ("KeyCalls", intc(z["key_calls"]))):
            o.add(f"V{N}{n}", v, V_)
    T["tab_better_full"].pop(); T["tab_better_overall"].pop(); T["tab_better"].insert(4, r"\addlinespace")
    assert all(r[c, "rare", s]["first"] < r[c, "name", s]["first"] for _, c, _ in CASES for s, _, _ in SCORES)      # "in all twenty combinations"
    o.add("VCombos", "twenty", V_); assert len(CASES) * len(SCORES) == 20
    share = [r["Amazon-Google", "rare", s]["partners"] / r["Amazon-Google", "rare", s]["residual"] for s in ("trigram", "learned")]; o.add("VAgPartnerShare", pct(np.mean(share)), V_)
    J = load(R, "v_confirm/judgement.json")["estimates"]; j = "v_confirm/judgement.json"
    for s, S in (("trigram", "Tri"), ("learned", "Lea")):
        o.add(f"VHOne{S}", dec(J["H1"][s]["difference"]), j); o.add(f"VHTwo{S}", dec(J["H2"][s]["mean"]), j)
    lex = [q["Amazon-Google", "rare", s]["sharp"]["low"] for s in ("jaccard", "tfidf", "trigram")]; o.add("VAgLexLowMin", pct(min(lex)), P_); o.add("VAgLexLowMax", pct(max(lex)), P_)
    o.add("VWrongMax", pct.up(max(v["rate"] for v in J["H5"].values()), 1), j)
    goal = lambda k: dec(r["Amazon-Google", "rare", "trigram"]["goals"][k]); o.add("VAgPlanGoal", goal("all95"), V_); o.add("VAgOverGoal", dec(q["Amazon-Google", "rare", "trigram"]["goal"]), P_)
    prem = [q["DBLP-Scholar, second half", k, s]["paired"]["ratio"] - 1 for k in ("name", "rare") for s in ("jaccard", "tfidf", "trigram", "learned")]; o.add("VDsPremiumMin", pct(min(prem)), P_); o.add("VDsPremiumMax", pct(max(prem)), P_)
    o.add("VDsRareTriPremium", pct(q["DBLP-Scholar, second half", "rare", "trigram"]["paired"]["ratio"] - 1), P_)
    o.add("VAgScanHours", f"{r['Amazon-Google', 'rare', 'learned']['scan'] / 60:.0f}", V_); o.add("VAgHours", f"{r['Amazon-Google', 'rare', 'learned']['ahr']['calls'] / 60:.0f}", V_)
    # ---- Table 1: main rows and columns in the paper, everything in the supplement
    T["tab_main_full"] = list(T["tab_main"]); keep = ("Chemistry A", "Chemistry B", "Chemistry, all", r"\quad + tautomer", r"\quad skeleton", r"\midrule", "Statements, all", r"\quad 1{,}000 + 9")
    T["tab_main"] = []
    for line in T["tab_main_full"]:
        if line.startswith(keep):
            c = line.removesuffix(r" \\").split(" & "); T["tab_main"].append(line if len(c) == 1 else " & ".join(v for i, v in enumerate(c) if i not in (6, 11)) + r" \\")
    # ---- rows of the result figure: label, group, delivered residual recall and share of low samples per policy
    num = lambda s: float(s.replace(r"\%", "")); full = {t.split(" & ")[0]: t.removesuffix(r" \\").split(" & ") for t in T["tab_main_full"] if " & " in t}; o.loss = []
    for k, lab in (("Chemistry A", "Chemistry A"), ("Chemistry B", "Chemistry B"), ("Chemistry, all records", "Chemistry, all records"), ("Statements, all", "Statements, all"), (r"\quad 1{,}000 + 9{,}000 exact", "Statements, 92% exact")):
        c = full[k]; o.loss.append((lab, (num(c[5]), num(c[7]) / 100), (num(c[10]), num(c[12]) / 100), None))
    u = {(z["workload"], z["similarity"]): z["pattern"] for z in load(R, "u_confirm/natural.json")["rows"]}["Abt-Buy, model number", "jaccard"]
    pick = lambda c, k, s, lab: o.loss.append((lab, *((d["recall"], d["low"]) for d in (r[c, k, s]["ahr"], r[c, k, s]["all95"], q[c, k, s]["sharp"]))))
    pick("DBLP-ACM", "name", "jaccard", "DBLP\N{EN DASH}ACM"); o.loss.append(("Abt\N{EN DASH}Buy, model number", (u["ahr"]["recall"], u["ahr"]["low"]), (u["slack"]["recall"], u["slack"]["low"]), None))
    pick("Amazon-Google", "rare", "trigram", "Amazon\N{EN DASH}Google, further key"); pick("Amazon-Google", "rare", "learned", "\N{EN DASH} with learned score"); pick("DBLP-Scholar, second half", "rare", "trigram", "DBLP\N{EN DASH}Scholar, further key")


def figure(loss, out, plt, BL, OR, GR):
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.15), sharey=True, gridspec_kw={"width_ratios": (1.15, 1), "wspace": .07}); n = len(loss); y = np.array([n - i + (.7 if i < 5 else 0) for i in range(n)])
    for a, j, f in ((ax[0], 0, 1), (ax[1], 1, 100)):
        for c, mk, i, lab, fill in ((OR, "s", 2, "overall target", OR), (OR, "s", 3, "overall target, conversion of BaS (descriptive)", "white"), (BL, "o", 1, "AHR-Join (target on the residual)", BL)):
            v = [(yy, row[i][j] * f) for yy, row in zip(y, loss) if row[i] is not None]; a.scatter([p[1] for p in v], [p[0] for p in v], s=27, marker=mk, facecolor=fill, edgecolor=c, linewidth=1.1, label=lab, zorder=3)
        for yy, row in zip(y, loss):
            v = [p[j] * f for p in row[1:] if p is not None]; a.plot([min(v), max(v)], [yy, yy], color="#c9c9c9", lw=1.3, zorder=1)
        a.set_axisbelow(True); a.grid(axis="x", color="#ececec", lw=.6); a.tick_params(axis="y", length=0); a.set_ylim(.3, n + 1.3)
    ax[0].axvline(.95, color=GR, lw=.9, ls="--"); ax[0].text(.946, n - 4.35, "target .95", color=GR, fontsize=8, ha="right", va="center"); ax[0].set_yticks(y, [row[0] for row in loss], fontsize=8.8); ax[0].set_xlim(.73, 1.005)
    ax[0].set_xlabel("Residual recall that the user receives (mean)", fontsize=9); ax[1].set_xlabel("Runs that deliver less than .95 (%)", fontsize=9); ax[1].set_xlim(-3, 103)
    for t, yy in (("generated differences", n + .7 - 4 + .5), ("natural differences", 1 + .5)):
        ax[1].text(101, yy, t, fontsize=8, color=GR, ha="right", va="center", style="italic")
    h, lab = ax[0].get_legend_handles_labels(); fig.legend([h[2], h[0], h[1]], [lab[2], lab[0], lab[1]], frameon=False, loc="upper center", ncols=3, fontsize=8.4, handletextpad=.2, columnspacing=1.2, bbox_to_anchor=(.5, 1.0))
    fig.subplots_adjust(left=.235, right=.99, top=.92, bottom=.135); fig.savefig(out / "loss.pdf", metadata={"CreationDate": None}); plt.close(fig)
