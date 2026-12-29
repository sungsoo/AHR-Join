"""Numbers, tables and Figure 2 of experiment 14 (one further key, a published method, and the alternatives). Called by make_ins_numbers.build(); reads only result files."""
from __future__ import annotations

import numpy as np

P_, S_, J_ = "y_confirm/policies.json", "y_confirm/supg.json", "y_confirm/judgement.json"
PAIRS = (("Ag", "Amazon-Google", "Amazon--Google"), ("Da", "DBLP-ACM", "DBLP--ACM"), ("Ds", "DBLP-Scholar", "DBLP--Scholar"), ("Ab", "Abt-Buy", "Abt--Buy"))
KEYS = (("name", "First", "first"), ("rare", "Rare", "further"))
SCORES = (("jaccard", "Jac", "Jaccard"), ("tfidf", "Tf", "words"), ("trigram", "Tri", "trigrams"), ("neural", "Neu", "embedding"), ("learned", "Lea", "learned"))
WORD = ("none", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten")


def hypotheses(R, load, dec, pct):
    J = load(R, J_); s = J["verdicts"]; rise = [b - a for a, b in J["H2"].values()]; f = {k: sum(z.values()) for k, z in J["H3"].items()}; h4 = list(J["H4"].values())
    text = {"H1": ("The formula for a list of limits (Eq.~\\eqref{eq:risk}) and the simulation differ by at most .04 in the share of runs in which the user receives less than the target", f"largest difference {dec(J['H1']['largest_difference'])} ({J['H1']['comparisons']} comparisons)"),
            "H2": ("SUPG (public code) with an overall target falls short on the residual at least 20 points more often with the further key than with the first, in at least 6 of 10 combinations", f"{sum(x >= .20 for x in rise)} of {len(rise)}"),
            "H3": (r"On Amazon--Google with the further key, overall targets of .98 and .99 and a threefold sample each fail for at least 4 of 5 scores (more than 5\% short runs, or more than 20\% refusals, or more calls than \sys)", f".98: {f['overall0.98']}, .99: {f['overall0.99']}, threefold sample: {f['overall0.95, sample x3']}"),
            "H4": ("There SUPG on the residual (public code) needs more calls than \\sys for at least 4 of 5 scores", f"{sum(x > 1 for x in h4)} of 5 (ratios {dec(min(h4), 2)} to {dec(max(h4), 2)})"),
            "H5": ("\\sys delivers less than .95 of the residual partners in at most 5\\% of the runs in every combination", f"at most {pct.up(J['H5']['worst'], 1)} ({J['H5']['cases']} combinations)")}
    return [f"14 & {h} & {t} & {x} & {'supported' if s[h] else 'not supported'}" + r" \\" for h, (t, x) in ((h, z) for h, z in text.items())], sum(v != "supported" for v in s.values()), len(text)


def add_all(R, o, T, load, dec, pct, intc):
    P = {(z["workload"], z["key"], z["score"]): z for z in load(R, P_)["rows"]}; S = {(z["workload"], z["key"], z["score"]): z for z in load(R, S_)["rows"]}; J = load(R, J_); ks = [k for k in P if P[k]["status"] == "sampled"]
    edge = lambda pi: .95 + .05 * pi; span = lambda v, f, d="--": f(min(v)) if f(min(v)) == f(max(v)) else f"{f(min(v))}{d}{f(max(v))}"; code = lambda k, w="overall": S[k][f"{w}, public code"]
    o.add("YMaxDiff", dec.up(J["H1"]["largest_difference"]), J_); o.add("YComparisons", str(J["H1"]["comparisons"]), J_); o.add("YWorst", pct.up(J["H5"]["worst"], 1), J_); o.add("YCases", str(J["H5"]["cases"]), J_); o.add("YRise", WORD[sum(b - a >= .20 for a, b in J["H2"].values())], J_)
    T["tab_key"] = []; bare = lambda x: pct(x).replace(r"\%", "")
    for N, c, lab in PAIRS:
        for k, K, kn in KEYS:
            z = [P[c, k, s[0]] for s in SCORES]; n = [q["partners"] for q in z]; pi = float(np.mean([q["pi"] for q in z])); o.add(f"Y{N}Pi{K}", dec(pi, 2), P_); o.add(f"Y{N}Edge{K}", dec(edge(pi)), P_); o.add(f"Y{N}Partner{K}", span(n, intc, " to "), P_)
            here = [(c, k, s[0]) for s in SCORES if (c, k, s[0]) in ks]
            if not here:
                continue
            a = lambda name, f: [P[q]["policies"][name][f] for q in here]; u = lambda f, w="overall": [code(q, w)[f] for q in here]
            for f, F, g in (("overall", "Overall", dec), ("recall", "Res", dec), ("low", "Low", pct), ("overall_missed", "Miss", lambda x: pct(x, 1)), ("p05", "Tail", dec), ("all_pairs", "Everything", pct)):
                o.add(f"Y{N}{F}{K}", span(u(f), g, " to "), S_); o.add(f"Y{N}{F}{K}Min", g(min(u(f))), S_); o.add(f"Y{N}{F}{K}Max", {"Low": pct.up, "Miss": lambda x: pct.up(x, 1)}.get(F, g)(max(u(f))), S_)
            o.add(f"Y{N}AhrLow{K}", span(a("residual0.95", "low"), pct, " to "), P_); o.add(f"Y{N}OverLow{K}", span(a("overall0.95", "low"), pct, " to "), P_)
            T["tab_key"].append(f"{lab.replace('Scholar', 'Sch.').replace('Google', 'G.') if k == 'name' else ''} & {kn} & {dec(pi, 2)} & {span(n, intc)} & {dec(edge(pi))} & {span(u('overall'), dec)} & {span(u('recall'), dec)} & {span(u('p05'), dec)} & {span([x + 1e-9 for x in u('low')], bare)} & {span(a('overall0.95', 'low'), bare)} & {span(a('residual0.95', 'low'), bare)}" + r" \\")
    o.add("YDsOverall", dec(np.mean([code(("DBLP-Scholar", k, s[0]))["overall"] for k in ("name", "rare") for s in SCORES]), 2), S_)
    # ---- every policy over all combinations: how often unsafe, how bad, what price
    T["tab_policies"], worst = [], {}
    Z = {(z["workload"], z["key"], z["score"]): z.get("rows") for z in load(R, "z_confirm/methods.json")["rows"]}; bar = lambda q, goal: tuple(Z[q][f"BARGAIN, {goal}, own"][f] for f in ("low", "p05")) + (1., Z[q][f"BARGAIN, {goal}, own"]["calls"])
    rows = [("Complete scan", "Scan", lambda q: (0., 1., 1., P[q]["scan"])), ("\\sys (residual .95)", "Ahr", "residual0.95"), ("SUPG, residual", "SupgRes", lambda q: tuple(code(q, "residual")[f] for f in ("low", "p05")) + (1., code(q, "residual")["calls"])), ("BARGAIN, residual", "BarRes", lambda q: bar(q, "residual")),
            ("Overall .95", "Over", "overall0.95"), ("Overall .95, sample $\\times3$", "Triple", "overall0.95, sample x3"), ("Overall .98", "Eight", "overall0.98"), ("Overall .99", "Nine", "overall0.99"),
            ("SUPG, whole result", "Supg", lambda q: tuple(code(q)[f] for f in ("low", "p05")) + (1., code(q)["calls"])), ("BARGAIN, whole result", "Bar", lambda q: bar(q, "overall")), ("Three candidates", "Fixed", lambda q: (float(P[q]["fixed3"]["recall"] < .95), P[q]["fixed3"]["recall"], 1., P[q]["fixed3"]["calls"]))]
    for lab, N, get in rows:
        if isinstance(get, str):
            name = get; get = lambda q, name=name: tuple(P[q]["policies"][name].get(f) for f in ("low", "p05", "certified", "calls"))
        v = [get(q) for q in ks]; r = np.array([[x[3] / P[q]["scan"], x[3] / P[q]["policies"]["residual0.95"]["calls"]] for x, q in zip(v, ks) if x[3] is not None and x[2] > 0]); unsafe = sum(x[0] > .05 for x in v); refuse = sum(1 - x[2] > .20 for x in v); tail = min(x[1] for x in v if x[1] is not None)
        o.add(f"YP{N}Unsafe", str(unsafe), P_); o.add(f"YP{N}Refuse", str(refuse), P_); o.add(f"YP{N}Tail", dec(tail), P_); o.add(f"YP{N}Worst", pct.up(max(x[0] for x in v)), P_); o.add(f"YP{N}Median", dec(np.median(r[:, 0]), 2), P_); o.add(f"YP{N}Max", dec(r[:, 0].max(), 2), P_); o.add(f"YP{N}Versus", dec(np.median(r[:, 1]), 2), P_)
        o.add(f"YP{N}VersusMax", f"{r[:, 1].max():.1f}", P_)
        T["tab_policies"].append(f"{lab} & {unsafe} & {pct.up(max(x[0] for x in v), 1).replace(".0", "")} & {dec(tail)} & {refuse} & {dec(np.median(r[:, 0]), 2)} & {dec(r[:, 0].max(), 2)} & {dec(np.median(r[:, 1]), 2)}" + r" \\")
    # ---- Amazon-Google with the further key, and DBLP-Scholar
    for N, c, _ in PAIRS:
        for k, K, _ in KEYS:
            for s, M, _ in SCORES:
                q = P[c, k, s]
                if q["status"] != "sampled":
                    continue
                a = q["policies"]["residual0.95"]; o.add(f"Y{N}{K}{M}Scan", intc(q["scan"]), P_); o.add(f"Y{N}{K}{M}Partner", intc(q["partners"]), P_)
                for name, X in (("residual0.95", "Ahr"), ("overall0.95", "Over"), ("overall0.95, sample x3", "Triple"), ("overall0.98", "Eight"), ("overall0.99", "Nine")):
                    y = q["policies"][name]; o.add(f"Y{N}{K}{M}{X}Low", pct(y["low"]), P_); o.add(f"Y{N}{K}{M}{X}Cert", pct(y["certified"]), P_)
                    if "calls" in y:
                        o.add(f"Y{N}{K}{M}{X}Res", dec(y["recall"]), P_); o.add(f"Y{N}{K}{M}{X}Calls", intc(y["calls"]), P_); o.add(f"Y{N}{K}{M}{X}Ratio", dec(y["calls"] / a["calls"], 2), P_)
                for w, X in (("overall", "Supg"), ("residual", "SupgRes")):
                    y = code((c, k, s), w); o.add(f"Y{N}{K}{M}{X}Low", pct(y["low"] + 1e-9), S_); o.add(f"Y{N}{K}{M}{X}Res", dec(y["recall"]), S_); o.add(f"Y{N}{K}{M}{X}Calls", intc(y["calls"]), S_); o.add(f"Y{N}{K}{M}{X}Ratio", dec(y["calls"] / a["calls"], 2), S_)
    v = [1 - P["Amazon-Google", "rare", s[0]]["policies"]["overall0.98"]["certified"] for s in SCORES]; o.add("YAgEightRefuseMin", pct(min(v)), P_); o.add("YAgEightRefuseMax", pct(max(v)), P_)
    # ---- supplement
    T["tab_y_policies"], T["tab_y_supg"] = [], []
    for N, c, lab in PAIRS:
        for t, w in (("tab_y_policies", 16), ("tab_y_supg", 15)):
            T[t].append(rf"\multicolumn{{{w}}}{{@{{}}l}}{{{lab}}} \\")
        for k, _, kn in KEYS:
            for s, _, sn in SCORES:
                q = P[c, k, s]; head = f"\\quad {kn} & {sn} & {intc(q['partners'])} & {intc(q['scan'])}"
                if q["status"] != "sampled":
                    for t, w in (("tab_y_policies", 13), ("tab_y_supg", 11)):
                        T[t].append((head if t == "tab_y_supg" else head.rsplit(" & ", 1)[0]) + rf" & \multicolumn{{{w}}}{{c}}{{complete scan: at most 100 partners}} \\")
                    continue
                cells = []
                for name in ("residual0.95", "overall0.95", "overall0.95, sample x3", "overall0.98"):
                    y = q["policies"][name]; cells.append(f"{pct(y['certified'])} & {pct(y['low'])} & {dec(y['calls'] / q['scan'], 2) if 'calls' in y else '--'}")
                T["tab_y_policies"].append(head.rsplit(" & ", 1)[0] + f" & {dec(q['fixed3']['recall'])} & " + " & ".join(cells) + r" \\")
                a, b, f = code((c, k, s)), code((c, k, s), "residual"), S[c, k, s]["overall, formulas"]
                T["tab_y_supg"].append(head + f" & {dec(edge(q['pi']))} & {dec(a['overall'])} & {pct(a['overall_missed'], 1)} & {dec(a['recall'])} & {pct(a['low'] + 1e-9)} & {dec(a['calls'] / q['scan'], 2)} & {dec(f['overall'])} & {pct(f['low'] + 1e-9)} & {dec(b['recall'])} & {pct(b['low'] + 1e-9)} & {dec(b['calls'] / q['scan'], 2)}" + r" \\")
        T["tab_y_policies"].append(r"\addlinespace"); T["tab_y_supg"].append(r"\addlinespace")
    T["tab_y_policies"].pop(); T["tab_y_supg"].pop()
    o.keyed = [(c, lab.replace("--", "\N{EN DASH}"), s[2], *[(P[c, k, s[0]]["pi"], code((c, k, s[0]))["overall"], code((c, k, s[0]))["low"], P[c, k, s[0]]["policies"]["residual0.95"]["low"]) if (c, k, s[0]) in ks else None for k in ("name", "rare")]) for _, c, lab in PAIRS[:3] for s in SCORES]


def figure(o, out, plt, BL, OR, GR):
    from matplotlib.lines import Line2D
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.6), gridspec_kw={"width_ratios": (1.1, 1), "wspace": .62}); a = ax[0]; p = np.linspace(0, 1, 50); col = {"Amazon-Google": "#2f7d5b", "DBLP-ACM": "#7a4fa0", "DBLP-Scholar": BL}; soft = {"DBLP-Scholar": "#a9c4de"}; mark = {"Amazon-Google": "s", "DBLP-ACM": "^", "DBLP-Scholar": "o"}
    free = {n: x for n, *x in getattr(o, "free", ())}; three = lambda z: [(z[3], "white"), (free.get(z[2]) if z[0] == "DBLP-Scholar" else None, soft.get(z[0])), (z[4], col[z[0]])]                       # first key, free keys (DBLP--Scholar), further key: (share, overall recall, short, short with one cut)
    a.fill_between(p, .95, .95 + .05 * p, color="#f6dcc6", lw=0, zorder=0); a.plot(p, .95 + .05 * p, color=OR, lw=1.3); a.axhline(.95, color=GR, lw=.9, ls="--")
    for z in o.keyed:
        for q, face in three(z):
            if q:
                a.scatter([q[0]], [q[1]], s=26, marker=mark[z[0]], facecolor=face, edgecolor=col[z[0]], linewidth=1, zorder=3)
    a.text(.985, .9565, "window: target met,\nhard records fall short", fontsize=8.6, color="#9a4f12", ha="right", va="center", style="italic"); a.text(.02, .9475, "overall target", fontsize=8.6, color=GR, va="top")
    a.set_xlim(-.02, 1.02); a.set_ylim(.942, 1.002); a.set_xlabel("Share $\\pi$ of matchable records resolved by keys", fontsize=9.2); a.set_ylabel("Overall recall of SUPG", fontsize=9.2)
    b = ax[1]; v = [z for z in o.keyed]; n = len(v); y = np.arange(n)[::-1].astype(float); y += np.array([.8 * (2 - next(i for i, c in enumerate(col) if c == z[0])) for z in v])
    for yy, z in zip(y, v):
        t = [(q, face) for q, face in three(z) if q]
        if len(t) > 1:
            b.plot([100 * min(q[2] for q, _ in t), 100 * max(q[2] for q, _ in t)], [yy, yy], color="#c9c9c9", lw=1.3, zorder=1)
        for q, face in t:
            b.scatter([100 * q[2]], [yy], s=24, marker=mark[z[0]], facecolor=face, edgecolor=col[z[0]], linewidth=1, zorder=3); b.scatter([100 * q[3]], [yy], s=17, marker="D", color="#111111", linewidth=0, zorder=4)
    b.set_yticks(y, [z[2] for z in v], fontsize=8.6); b.tick_params(axis="y", length=0); b.set_xlim(-4, 104); b.set_ylim(-.7, y.max() + .7); b.set_axisbelow(True); b.grid(axis="x", color="#ececec", lw=.6); b.set_xlabel("Runs below .95 of the hard records (%)", fontsize=9.2)
    for c, C in col.items():
        m = [yy for yy, z in zip(y, v) if z[0] == c]; b.text(-46, np.mean(m), next(z[1] for z in v if z[0] == c), rotation=90, fontsize=8.8, color=C, ha="center", va="center")
    h = [Line2D([], [], marker="o", ls="", mfc=face, mec="#444444", ms=5, label=t) for face, t in (("white", "first key"), ("#cfcfcf", "free keys"), ("#444444", "further key"))] + [Line2D([], [], marker="D", ls="", color="#111111", ms=4, label="AHR-Join, one cut (all keys)")]
    p = [Line2D([], [], marker=mark[c], ls="", mfc=col[c], mec=col[c], ms=5, label=c.replace("-", "\N{EN DASH}")) for c in col]
    fig.add_artist(fig.legend(handles=p, frameon=False, fontsize=8.8, loc="upper center", ncols=3, handletextpad=.2, columnspacing=1.6)); fig.legend(handles=h, frameon=False, fontsize=8.8, loc="upper center", bbox_to_anchor=(.5, .955), ncols=4, handletextpad=.2, columnspacing=1.2); fig.subplots_adjust(left=.085, right=.99, top=.865, bottom=.14); fig.savefig(out / "window.pdf", metadata={"CreationDate": None}); plt.close(fig)
