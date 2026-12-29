"""Main and full policy tables, the redrawn Figure 2 and the cost-safety Figure 3 asked for by the reviews of round 31. Called by make_ins_numbers; reads only result files."""
from __future__ import annotations

import numpy as np

from ins_numbers_round25 import PAIRS, SCORES

M_, S_, Z_, P_ = "q_confirm/more.json", "y_confirm/supg.json", "z_confirm/methods.json", "y_confirm/policies.json"
ONE = "cut, mixed"
EXTRA = ("BARGAIN, residual, $\\beta", "BARGAIN, whole result, $\\beta", "Overall .95, sample", "Three candidates")


def add_all(R, o, T, load, dec, pct, intc):
    by = lambda f: {(z["workload"], z["key"], z["score"]): z for z in load(R, f)["rows"]}; M, S, Z, P = by(M_), by(S_), by(Z_), by(P_); ks = [k for k in M if M[k]["status"] == "sampled"]
    # ---- Table 2 of the paper keeps the main policies; the supplement has all of them
    T["tab_policies_full"] = list(T["tab_policies"]); T["tab_policies"] = [x for x in T["tab_policies"] if not x.startswith(EXTRA)]; assert len(T["tab_policies_full"]) - len(T["tab_policies"]) == 4
    # ---- DBLP--ACM with identity keys only: both published methods together
    v = [f(("DBLP-ACM", "name", s[0])) for s in SCORES for f in (lambda k: S[k]["overall, public code"]["low"], lambda k: Z[k]["rows"]["BARGAIN, overall, own"]["low"])]
    o.add("TwoDaLowMin", pct(min(v)), S_); o.add("TwoDaLowMax", pct.up(max(v)), Z_)
    c = [M[k]["rows"][ONE]["calls"] / P[k]["scan"] for k in ks]; o.add("QMixedMedianPct", pct(float(np.median(c))), M_)
    # ---- Figure 2 with one cut, Figure 3
    o.keyed = [(c, lab, s, *[(*z[:3], M[c, k, next(x[0] for x in SCORES if x[2] == s)]["rows"][ONE]["low"]) if z else None for k, z in (("name", a), ("rare", b))]) for c, lab, s, a, b in o.keyed]
    n = {"SUPG": lambda k, w: S[k][f"{w}, public code"], "BARGAIN": lambda k, w: Z[k]["rows"][f"BARGAIN, {w}, own"], "AHR-Join, one cut": lambda k, w: M[k]["rows"][ONE] if w == "residual" else None}
    o.price = {w: {m: [(f(k, w)["calls"] / P[k]["scan"], f(k, w)["low"], P[k]["pi"]) for k in ks if f(k, w)] for m, f in n.items()} for w in ("overall", "residual")}; assert len(ks) == 35


def figure(o, out, plt, BL, OR, GR):
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.55), gridspec_kw={"wspace": .17}); look = {"SUPG": ("o", "#7a4fa0"), "BARGAIN": ("^", OR), "AHR-Join, one cut": ("D", "#111111")}
    for a, w, t in ((ax[0], "overall", "Target on the whole result"), (ax[1], "residual", "The same target on the records behind the keys")):
        a.axhline(5, color=GR, lw=.9, ls="--", zorder=1); a.axvline(1, color="#dddddd", lw=.9, zorder=0)
        for m, (mk, c) in look.items():
            v = o.price[w][m]
            if v:
                a.scatter([x[0] for x in v], [100 * x[1] for x in v], s=20 if mk == "D" else 26, marker=mk, facecolor=c if mk == "D" else "none", edgecolor=c, linewidth=1, label=m, zorder=4 if mk == "D" else 3, clip_on=False)
        a.set_title(t, fontsize=9.6); a.set_xlim(0, 1.45); a.set_ylim(*((-3, 103) if w == "overall" else (-.35, 7.5))); a.set_xlabel("Questions to the verifier, relative to a scan", fontsize=9.2); a.set_xticks([0, .25, .5, .75, 1, 1.25])
    ax[0].set_ylabel("Runs below .95 of\nthe hard records (%)", fontsize=9.2); ax[0].text(1.43, 7, "5%", fontsize=8.6, color=GR, ha="right", va="bottom"); ax[1].text(1.01, 7.2, "scan", fontsize=8.6, color=GR, va="top"); ax[1].text(1.43, 5.1, "5%", fontsize=8.6, color=GR, ha="right", va="bottom")
    h, lab = ax[1].get_legend_handles_labels(); ax[1].legend(h, lab, frameon=False, fontsize=8.8, loc="upper left", handletextpad=.2, borderaxespad=.1)
    fig.subplots_adjust(left=.095, right=.99, top=.9, bottom=.19); fig.savefig(out / "price.pdf", metadata={"CreationDate": None}); plt.close(fig)
