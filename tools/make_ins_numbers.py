#!/usr/bin/env python3
"""Every result number, table body and result figure of the Information Sciences manuscript.

    python tools/make_ins_numbers.py --results results --out paper/generated [--figures paper/figures]

Reads only the adopted experiment folders under results/.  Values are means over seeds; intervals are 95% t intervals
over seeds unless a macro name ends in Holm, which marks the interval at the level fixed by the locked plan.
"""
from __future__ import annotations

import argparse, csv, hashlib, json, math, sys
from pathlib import Path

import numpy as np
from scipy.stats import t as student

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ins_numbers_round16 as r16  # noqa: E402
import ins_numbers_round20 as r20  # noqa: E402
import ins_numbers_round23 as r23  # noqa: E402
import ins_numbers_round24 as r24  # noqa: E402
import ins_numbers_round25 as r25  # noqa: E402
import ins_numbers_round26 as r26  # noqa: E402
import ins_numbers_round27 as r27  # noqa: E402
import ins_numbers_round28 as r28  # noqa: E402
import ins_numbers_round31 as r31  # noqa: E402
import ins_numbers_round32 as r32  # noqa: E402
import ins_numbers_round37 as r37  # noqa: E402
import ins_numbers_round38 as r38  # noqa: E402
import ins_numbers_exp19 as e19  # noqa: E402
import ins_numbers_exp20 as e20  # noqa: E402
import ins_numbers_exp21 as e21  # noqa: E402
import ins_numbers_exp22 as e22  # noqa: E402
import ins_numbers_round48 as r48  # noqa: E402

def effect(e):
    """estimates of one hypothesis: value and interval for one or two cases, otherwise the range over all cases"""
    keys, f = ("mean", "diff", "increase", "ratio", "rate", "difference", "abs_diff"), lambda x: dec(x, 4 if .0495 <= abs(x) < .05 else 3).replace("-", "$-$") if abs(x) >= .0005 else "0"
    leaf = lambda d: next((d[k] for k in keys if isinstance(d.get(k), (int, float))), None)
    lim = lambda d: f" [{f(d['ci'][0])}, {f(d['ci'][1])}]" if d.get("ci") and d["ci"][0] != d["ci"][1] else (f" ($\\le{f(d['upper'])}$)" if "upper" in d else "")
    if leaf(e) is not None:
        return f(leaf(e)) + lim(e)
    names = {"A_top20": "A", "B_rank21_60": "B", "no_enol": "no new enol", "hetero": "same sp$^3$ carbons", "score": "not less stable"}
    v = {names.get(k, k): d for k, d in e.items() if isinstance(d, dict) and leaf(d) is not None}
    assert v, e
    return "; ".join(f"{k}: {f(leaf(d))}{lim(d)}" for k, d in v.items()) if len(v) <= 2 or "not less stable" in v else f"{f(min(map(leaf, v.values())))} to {f(max(map(leaf, v.values())))} ({len(v)} cases)"


HYP = [
    ("c1_confirm", "1", [("H1", "Residual target finds at least .05 more residual partners than the overall-target policy (A, B)"),
                         ("H2", "That difference grows by at least .05 when the exact share rises from .5 to .9"),
                         ("H3", "Oracle calls are at most half of a full scan (candidate survival certified)"),
                         ("H4", "Residual recall is within .02 of the same contract with the BARGAIN test")]),
    ("k_confirm", "2", [("H1", "Certifying final recall raises it by at least .02 over certifying survival (A)"),
                        ("H2", "Oracle calls are at most half of a full scan (final recall certified)"),
                        ("H3", "The new definition costs at most 10\\% more calls than the old one"),
                        ("H4", "Residual target finds at least .05 more than the overall-target policy (final recall)")]),
    ("b_confirm", "3", [("H1", "Residual target finds at least .05 more residual partners than SUPG on the whole result"),
                        ("H2", "At most 10\\% more calls than SUPG on the residual, for either proxy"),
                        ("H3", "Not more than .02 below Splink at equal budget (pairs in one global order)$^\\dagger$"),
                        ("H4", "Not more than .02 below Dedupe at equal budget (pairs in one global order)$^\\dagger$"),
                        ("H5", "Precision at least .02 above unverified Splink and Dedupe links")]),
    ("b2_confirm", "4", [("R1", "Not more than .02 below Splink at equal budget spent rank by rank"),
                         ("R2", "Not more than .02 below Dedupe at equal budget spent rank by rank"),
                         ("R3", "Not more than .02 below uncertified verification in similarity order")]),
    ("w_confirm", "5", [("H1", "Statements, 80\\% exact: residual target finds at least .05 more"),
                        ("H2", "Wrong certificates in at most 5\\% of the samples in four workloads"),
                        ("H3", "Statements: oracle calls are at most half of a full scan"),
                        ("H4", "Statements: qualifiers raise top-3 recall by at least .02"),
                        ("H5", "Chemistry with tautomer key: exact stage alone exceeds overall recall .95")]),
    ("r_confirm", "6", [("H1", "Decidable queries, chemistry A and B: residual target finds at least .05 more"),
                        ("H2", "Decidable queries, statements with 4{,}000 exact queries added: the two policies differ by less than .01"),
                        ("H3", "Statements, calibration size by the rule: oracle calls are at most half of a full scan"),
                        ("H4", "Wrong certificates in at most 5\\% of the samples, with the rule and with limits capped at 10")]),
    ("n_confirm", "7", [("H1", "Natural pairs: wrong certificates in at most 5\\% of the samples on each of four pairs"),
                        ("H2", "Natural pairs: residual target finds at least .05 more on at least one of four pairs"),
                        ("H3", "Natural pairs: oracle calls are at most half of a full scan on each of four pairs")]),
    ("g_confirm", "8", [("H1", "All statements: an overall target of .99 costs at least 1.25 times the calls of \\sys"),
                        ("H2", "Statements, 90\\% exact: an overall target of .98 finds at least .05 fewer residual partners than \\sys"),
                        ("H3", "SUPG on the whole result with the converted target and the similarity proxy costs at least 1.25 times the calls of \\sys")]),
    ("t_confirm", "9", [("H1", "Full chemistry file, three kinds of more plausible tautomers: residual target finds at least .01 more identifiable partners"),
                        ("H2", "The same runs: the overall-target policy still delivers at least .95 of the residual partners"),
                        ("H3", "Statements with changed values, 90\\% exact: residual target finds at least .01 more identifiable partners")]),
]
AB = {"A": "A_top20", "B": "B_rank21_60"}


def dec(x, nd=3):
    s = f"{float(x):.{nd}f}"
    if float(s) == 1:
        return "1"
    return s.replace("-0.", "-.") if s.startswith("-0.") else s[1:] if s.startswith("0.") else s


neg = lambda x, nd=3: "$-$" + dec(-x, nd) if float(f"{x:.{nd}f}") < 0 else dec(x, nd)
intc = lambda x: f"{int(round(float(x))):,}"
pct = lambda x, nd=0: f"{100 * float(x) + math.copysign(1e-9, float(x)):.{nd}f}\\%"          # halves are rounded up, everywhere
# upper bounds ("at most") are rounded up, never to the nearest value
pct.up = lambda x, nd=0: pct(math.ceil(100 * float(x) * 10 ** nd - 1e-7) / 10 ** nd / 100, nd)
dec.up = lambda x, nd=3: dec(math.ceil(float(x) * 10 ** nd - 1e-7) / 10 ** nd, nd)


class Out:
    def __init__(self):
        self.rows, self.tabs = [], {}

    def add(self, name, value, source):
        assert name.isalpha(), name
        self.rows.append((name, value, source))

    def write(self, out: Path):
        out.mkdir(parents=True, exist_ok=True)
        (out / "numbers.tex").write_text("% generated by tools/make_ins_numbers.py -- do not edit by hand\n" + "".join(
            f"\\newcommand{{\\Num{n}}}{{{v}}}\n" for n, v, _ in self.rows))
        with (out / "numbers.csv").open("w", newline="") as f:
            w = csv.writer(f); w.writerow(["macro", "value", "source"]); w.writerows((f"\\Num{n}", v, s) for n, v, s in self.rows)
        for k, v in self.tabs.items():
            (out / f"{k}.tex").write_text("\n".join(v) + "\n")


def col(per, f):
    return np.array([np.nan if (v := f(s)) is None else v for s in per], float)


def ci(v):
    h = student.ppf(.975, len(v) - 1) * v.std(ddof=1) / len(v) ** .5
    return v.mean() - h, v.mean() + h


def load(R, *p):
    return json.loads(Path(R, *p).read_text(encoding="utf-8"))


def deliver(R, name, per):
    """Replace the recall of a limit (rho_K) by the recall that the operator delivers, i.e. including the partners that
    calibration has found. Source: results/delivered/, same seeds and samples (compare_delivered.py checks rho_K).
    ``below`` stays the share of wrong certificates (rho_K under the target); ``below_got`` is its delivered counterpart."""
    new = load(R, "delivered", f"{name}.json")["per_seed"]
    drawn = [x for x in per if "all" in x] if name == "tautomer" else per  # its A and B rows hold counts only, no samples
    assert [x.get("seed") for x in drawn] == [y.get("seed") for y in new], name

    def walk(x, y):
        if not isinstance(x, dict) or not isinstance(y, dict):
            return
        if "rho_all" in y:
            for g in ("all", "decidable", "undecidable", "overall"):
                if x.get(g) is not None and f"got_{g}" in y:
                    assert abs(x[g] - y[f"rho_{g}"]) < 1e-9, (name, g)
                    x[f"rho_{g}"], x[g] = x[g], y[f"got_{g}"]
            x["below_got"] = y["below_got"]
        elif "received_residual_recall" in y:
            assert abs(x["final_residual_recall"] - y["final_residual_recall"]) < 1e-9, name
            x |= {"rho": x["final_residual_recall"], "rho_overall": x["overall_final_recall"], "final_residual_recall": y["received_residual_recall"], "overall_final_recall": y["received_overall_recall"]}
        else:
            for k in x.keys() & y.keys():
                walk(x[k], y[k])
    for x, y in zip(drawn, new):
        walk(x, y)
    return per


def raised(R, o, T):
    """experiment 8: overall targets of .95 to .99 against the residual target, on the same samples"""
    st, ch, fu, na = (load(R, "g_confirm", f"{k}.json")["per_seed"] for k in ("statements", "chemistry", "full", "natural")); g_ = "g_confirm/*.json"
    rows = [("A", "Chemistry A", [x["A"] for x in ch if "A" in x]), ("B", "Chemistry B", [x["B"] for x in ch if "B" in x]), ("All", "Chemistry, all", [x["all"] for x in fu]),
            ("Nat", "Statements, all", [x["natural"] for x in st]), ("Eighty", "\\quad 1{,}000 + 4{,}000 exact", [x["pi80"] for x in st]), ("Ninety", "\\quad 1{,}000 + 9{,}000 exact", [x["pi90"] for x in st])]
    rows += [(N, x["pair"].replace("-", "--"), [x]) for N, x in zip(("Da", "Ds", "Ag", "Ab"), na)]
    T["tab_raised"], T["tab_raised_supg"] = [], []; equal = {}
    rst, rch = load(R, "r_confirm", "statements.json")["per_seed"], load(R, "r_confirm", "chemistry.json")["per_seed"]; rfu = load(R, "r_confirm", "full.json")["per_seed"]
    wrong = {"A": [x["A"]["facts"] for x in rch if "A" in x], "B": [x["B"]["facts"] for x in rch if "B" in x], "All": [x["all"]["facts"] for x in rfu], "Nat": [x["natural"]["facts"] for x in rst], "Eighty": [x["pi80"]["facts"] for x in rst], "Ninety": [x["pi90"]["facts"] for x in rst]}
    npairs = load(R, "n_confirm/n_confirm.json")["pairs"]; bad = {N: (x.get("sizes") or x)["exact_wrong"] / (x.get("sizes") or x)["exact"] for N, x in zip(("Da", "Ds", "Ag", "Ab"), npairs)}
    three = [np.mean([f["fixed"]["3"]["recall"] for f in fs]) for fs in wrong.values()] + [x["fixed"]["3"]["recall"] for x in npairs]
    o.add("ThreeSixMin", dec(min(three)), "r_confirm, n_confirm")  # without the changed records of experiment 9
    tst, tch = (load(R, "t_confirm", f"{k}.json")["per_seed"] for k in ("statements", "chemistry"))
    three += [np.mean([x[k]["facts"]["fixed"]["3"]["recall"] for x in tst]) for k in ("natural", "pi80", "pi90")]
    three += [np.mean([x[x["workload"]]["facts"]["fixed"]["3"]["recall"] for x in tch if (x["workload"], x["rule"]) == g]) for g in sorted({(x["workload"], x["rule"]) for x in tch})]
    o.add("ThreeMin", dec(min(three)), "r_confirm, n_confirm, t_confirm"); o.add("ThreeMax", dec(max(three)), "r_confirm, n_confirm, t_confirm")
    for N, lab, v in rows:
        # correct exact links only; for the generated workloads the share of wrong links comes from r_confirm (other seeds)
        wr = [bad[N]] if N in bad else [f["wrong_exact"] / f["exact"] for f in wrong[N]]
        eqs = [np.mean([.95 + .05 * (1 - w) * x["exact"] / ((1 - w) * x["exact"] + x["partners"]) for x in v]) for w in (min(wr), np.mean(wr), max(wr))]
        assert dec(eqs[0]) == dec(eqs[2]), (N, eqs); eq = eqs[1]
        if "supg_whole" in v[0]:
            assert dec(eq) == dec(np.mean([x["supg_whole"]["target"] for x in v])), N
        equal[lab.strip()] = eq
        base = np.mean([x["residual"]["calls"] for x in v]); o.add(f"G{N}Equal", dec(eq), g_)
        o.add(f"G{N}OwnRefuse", pct(1 - np.mean([x["residual"]["certified_rate"] for x in v])), g_)
        cells = [f"{dec(np.mean([x['residual']['recall'] for x in v]))}"]
        for t, Q in ((.97, "Seven"), (.98, "Eight"), (.99, "Nine")):
            r = [x[f"overall{t}"] for x in v]; cert = np.mean([x["certified_rate"] for x in r]); o.add(f"G{N}{Q}Cert", pct(cert), g_)
            if cert == 0:
                cells += [r"\multicolumn{3}{c}{refuses}"]; continue
            rec, low, cost = np.nanmean([x.get("recall", np.nan) for x in r]), np.mean([x["below"] for x in r]), np.nanmean([x.get("calls", np.nan) for x in r]) / base
            for q, val in (("Rec", dec(rec)), ("Low", pct(low)), ("Ratio", f"{cost:.2f}")):
                o.add(f"G{N}{Q}{q}", val, g_)
            cells += [dec(rec), pct(low), f"{cost:.2f}" + ("" if cert > .995 else {"Ag": "$^a$", "Ab": "$^b$"}[N])]
        T["tab_raised"].append(f"{lab} & {dec(eq)} & " + " & ".join(cells) + r" \\")
        if N == "Ab":
            lo, hi = min(equal, key=equal.get), max(equal, key=equal.get); assert (lo, hi) == ("Abt--Buy", "\\quad 1{,}000 + 9{,}000 exact"), (lo, hi)
        if "supg_whole" in v[0]:
            s = lambda k, q: np.mean([x["supg_whole"][k][q] for x in v]); b = s("ahr", "calls")
            for k, K in (("score_formulas", "Score"), ("rank_formulas", "Rank"), ("score_public", "ScorePub"), ("rank_public", "RankPub")):
                for q, val in (("Rec", dec(s(k, "recall"))), ("Low", pct(s(k, "below"))), ("Ratio", f"{s(k, 'calls') / b:.2f}")):
                    o.add(f"GS{N}{K}{q}", val, g_)
            T["tab_raised_supg"].append(f"{lab} & {dec(np.mean([x['supg_whole']['target'] for x in v]))} & " + " & ".join(f"{dec(s(k, 'recall'))} & {pct(s(k, 'below'))} & {s(k, 'calls') / b:.2f}" for k in ("score_formulas", "rank_formulas", "score_public", "rank_public")) + r" \\")


def plausible(R, o, T):
    """experiment 9: kinds of tautomers, natural frequency, statements with changed values"""
    ch, st, nf = (load(R, "t_confirm", f"{k}.json")["per_seed"] for k in ("chemistry", "statements", "natural_forms")); t_ = "t_confirm/*.json"
    for q, Q in (("classes", "Classes"), ("classes_with_several_connectivity_keys", "ClassesSplit"), ("target_groups", "Groups"), ("target_groups_with_several", "GroupsSplit"), ("enumerated", "Enumerated")):
        o.add(f"Form{Q}", intc(nf[q]), "t_confirm/natural_forms.json")
    o.add("FormKept", intc(nf["allowed"]["any"]), "t_confirm/natural_forms.json"); o.add("FormKeptShare", pct(nf["allowed"]["any"] / nf["enumerated"]), "t_confirm/natural_forms.json"); o.add("FormUnusualShare", pct(nf["unusual"] / nf["allowed"]["any"]), "t_confirm/natural_forms.json")
    T["tab_plausible"], T["tab_plausible_more"] = [], []; low, miss, amiss, dgap, mult = {}, {}, {}, {}, {}
    f = lambda v, a, q, arm="rule": np.array([x[arm][a][q] for x in v], float); fac = lambda v, q: np.mean([x["facts"][q] for x in v])
    LAB = {"any": "Any that defeats InChIKey", "no_enol": "No aromatic loss, no new enol", "hetero": "No aromatic loss, same sp$^3$ carbons", "score": "Not less stable by RDKit's score"}
    def line(lab, v, arm):
        ok = [x for x in v if "ahr" in x[arm]]
        return f"{lab} & {intc(fac(v, 'partners'))} & {dec(np.mean([x['facts']['exact'] / (x['facts']['exact'] + x['facts']['partners']) for x in v]), 2)} & " + " & ".join(
            f"{dec(f(ok, a, 'got_decidable', arm).mean())} & {dec(f(ok, a, 'got_all', arm).mean())} & {pct(f(ok, a, 'below_got', arm).mean())} & {intc(f(ok, a, 'calls', arm).mean())}" for a in ("ahr", "slack")) + r" \\"
    for k, K in (("any", "Any"), ("no_enol", "Enol"), ("hetero", "Hetero"), ("score", "Score")):
        v = [x["all"] for x in ch if x["workload"] == "all" and x["rule"] == k]; o.add(f"Form{K}", intc(nf["allowed"][k]), "t_confirm/natural_forms.json"); o.add(f"Form{K}Linked", pct(nf["linked_by_InChI_KET_15T"][k]), "t_confirm/natural_forms.json")
        T["tab_plausible"].append(line(LAB[k], v, "rule")); T["tab_plausible_more"].append(line("Full file, " + LAB[k][0].lower() + LAB[k][1:] + ", $n=100$", v, "n100"))
        miss[k], amiss[k], low[k] = 1 - f(v, "slack", "got_decidable").mean(), 1 - f(v, "ahr", "got_decidable").mean(), f(v, "slack", "got_all").mean(); dgap[k] = miss[k] - amiss[k]; mult[k] = f(v, "ahr", "calls").mean() / f(v, "slack", "calls").mean()
        o.add(f"PT{K}Partner", intc(fac(v, "partners")), t_); o.add(f"PT{K}Gap", dec(dgap[k]), t_); o.add(f"PT{K}SlackRes", dec(low[k]), t_); o.add(f"PT{K}SlackLow", pct(f(v, "slack", "below_got").mean()), t_); o.add(f"PT{K}More", intc((f(v, "ahr", "got_all").mean() - low[k]) * fac(v, "partners")), t_)
        o.add(f"PT{K}Seeds", " to ".join(dec(x) for x in (f(v, "slack", "got_all").min(), f(v, "slack", "got_all").max())), t_)
    P = ("no_enol", "hetero", "score"); r = lambda d, fmt: f"{fmt(min(d[k] for k in P))} to {fmt(max(d[k] for k in P))}"
    o.add("PTMiss", r(miss, lambda x: pct(x, 1)), t_); o.add("PTAhrMiss", r(amiss, lambda x: pct(x, 1)), t_); o.add("PTGap", r(dgap, dec), t_); o.add("PTRes", r(low, dec), t_); o.add("PTRatio", r(mult, lambda x: f"{x:.1f}"), t_)
    cheap = {k: [x["all"] for x in ch if x["workload"] == "all" and x["rule"] == k] for k in P}; cs = lambda k, arm, a, q: f(cheap[k], a, q, arm).mean()
    o.add("PTCheapMiss", r({k: 1 - cs(k, "n100", "slack", "got_decidable") for k in P}, lambda x: pct(x, 1)), t_)
    o.add("PTCheapRatio", r({k: cs(k, "rule", "ahr", "calls") / cs(k, "n100", "slack", "calls") for k in P}, lambda x: f"{x:.1f}"), t_)
    o.add("PTRuleWaste", r({k: 1 - cs(k, "n100", "ahr", "calls") / cs(k, "rule", "ahr", "calls") for k in P}, pct), t_); o.add("PTRuleGap", dec(max(abs(cs(k, "n100", "ahr", "got_decidable") - cs(k, "rule", "ahr", "got_decidable")) for k in P)), t_)
    o.add("PTScoreShare", pct(np.mean([x["facts"]["partners"] / x["facts"]["residual"] for x in cheap["score"]])), t_); o.add("PTScoreCalls", intc(cs("score", "rule", "ahr", "calls")), t_)
    o.add("PTFactor", f"{miss['any'] / min(miss[k] for k in P):.1f}", t_)
    for k in ("no_enol", "hetero"):
        v = [x["A"] for x in ch if x["workload"] == "A" and x["rule"] == k]; o.add(f"PTA{'Enol' if k == 'no_enol' else 'Hetero'}SlackLow", pct(f(v, "slack", "below_got", "n100").mean()), t_) if all("ahr" in x["n100"] for x in v) else o.add(f"PTA{'Enol' if k == 'no_enol' else 'Hetero'}SlackLow", pct(np.mean([x["n100"]["slack"]["below_got"] for x in v if "slack" in x["n100"]])), t_)
        T["tab_plausible_more"].append(line("Workload A, " + LAB[k][0].lower() + LAB[k][1:] + ", $n=100$", v, "n100"))
    for k, K, lab in (("natural", "Nat", "Statements with changed values"), ("pi80", "Eighty", "\\quad 1{,}000 + 4{,}000 exact"), ("pi90", "Ninety", "\\quad 1{,}000 + 9{,}000 exact")):
        v = [x[k] for x in st]; T["tab_plausible_more"].append(line(lab + ", $n=100$", v, "n100"))
        for a, A in (("ahr", "Ahr"), ("slack", "Slack")):
            o.add(f"PS{K}{A}Dec", dec(f(v, a, "got_decidable", "n100").mean()), t_); o.add(f"PS{K}{A}Res", dec(f(v, a, "got_all", "n100").mean()), t_)
        o.add(f"PS{K}Und", pct(fac(v, "undecidable_share")), t_); o.add(f"PS{K}First", dec(fac(v, "decidable_top1")), t_)
    v = [x["pi90"] for x in st]; o.add("PSNinetyPartner", intc(fac(v, "partners")), t_)
    lost = np.mean([x["n100"]["ahr"]["found_decidable"] - x["n100"]["slack"]["found_decidable"] for x in v]); o.add("PSNinetyLostCount", {8: "eight"}.get(round(lost), str(round(lost))), t_)
    o.add("PSChanged", pct(np.mean([x["changed_share"] for x in st])), t_)


def choices(R, o, T):
    """checks asked for in review: larger samples for higher overall targets, and SUPG with the similarity as proxy"""
    rows, c_ = load(R, "delivered/choices.json")["per_seed"], "delivered/choices.json"; nat = {x["pair"]: x for x in rows if "pair" in x}; pick = lambda k: [x[k] for x in rows if k in x]
    W = [("A", "Chemistry A", pick("A")), ("B", "Chemistry B", pick("B")), ("All", "Chemistry, all", pick("all")), ("Nat", "Statements, all", pick("natural")), ("Eighty", "1{,}000 + 4{,}000 exact", pick("pi80")), ("Ninety", "1{,}000 + 9{,}000 exact", pick("pi90"))]
    W += [(N, k.replace("-", "--"), [nat[k]]) for N, k in (("Da", "DBLP-ACM"), ("Ds", "DBLP-Scholar"), ("Ag", "Amazon-Google"), ("Ab", "Abt-Buy"))]
    T["tab_size"], T["tab_size_natural"], T["tab_proxy"], T["tab_proxy_more"] = [], [], [], []; back = {}
    for N, lab, v in W:
        size = T["tab_size_natural" if N in ("Da", "Ds", "Ag", "Ab") else "tab_size"]; rule = sorted({x["rule"] for x in v}); own = lambda x: x["size"][str(x["rule"])]["residual"]["calls"]; base = np.mean([own(x) for x in v])
        def cells(get, tag):
            out = []
            for t, Q in ((.98, "Eight"), (.99, "Nine")):
                r = [get(x)[f"overall{t}"] for x in v]; cert = np.mean([x["certified_rate"] for x in r])
                if cert == 0:
                    out.append(r"0\% & -- & -- & --"); vals = ("0\\%", "--", "--", "--")
                else:
                    w = np.array([x["certified_rate"] for x in r]); w = w / w.sum(); m = lambda q: float(np.dot(w, [x.get(q, 0) for x in r]))
                    vals = (pct(cert), dec(m("recall")), pct(np.mean([x["below"] for x in r])), f"{m('calls') / base:.2f}"); out.append(" & ".join(vals))
                for q, x in zip(("Cert", "Rec", "Low", "Ratio"), vals):
                    o.add(f"C{N}{tag}{Q}{q}", x, c_)
            return " & ".join(out)
        def low(get, tag):         # the overall target of .95 with the same sample
            r = [get(x)["overall0.95"] for x in v]; w = np.array([x["certified_rate"] for x in r]); w = w / w.sum(); m = lambda q: float(np.dot(w, [x[q] for x in r]))
            vals = (dec(m("recall")), pct(np.mean([x["below"] for x in r]), 1), f"{m('calls') / base:.2f}")
            for q, x in zip(("Rec", "Low", "Ratio"), vals):
                o.add(f"C{N}{tag}Five{q}", x, c_)
            if tag == "Rule":
                o.add(f"C{N}RuleFiveCert", pct(np.mean([x["certified_rate"] for x in r])), c_)
            return f"{vals[0]} & {pct(np.mean([x['below'] for x in r]))} & {vals[2]} & "
        if N == "Da":
            x = load(R, "delivered/choices_acm.json")["size"]["60"]["overall0.99"]
            for q, y in (("Rec", dec(x["recall"])), ("Low", pct(x["below"], 1)), ("Ratio", f"{x['calls'] / base:.2f}")):
                o.add(f"CDaSixtyNine{q}", y, "delivered/choices_acm.json")
        if N == "Da":              # sizes between Eq. (5) and all partners
            v[0]["size"] |= {k: x for k, x in load(R, "delivered/choices_acm.json")["size"].items() if int(k) > 100}
        size.append(f"{lab.replace('1{,}000 + ', '+ ')} & {rule[0] if len(rule) == 1 else f'{rule[0]}--{rule[-1]}'} & " + low(lambda x: x["size"][str(x["rule"])], "Rule") + cells(lambda x: x["size"][str(x["rule"])], "Rule") + r" \\")
        for k, K_ in (("125", "OneQ"), ("150", "OneH"), ("175", "OneT"), ("300", "Three"), ("500", "Five"), ("800", "Big"), ("2000", "Two"), ("4000", "Four")):          # every size that was run
            if all(k in x["size"] for x in v) and [k] != [str(x) for x in rule]:
                size.append(f" & {intc(int(k))} & " + low(lambda x: x["size"][k], K_) + cells(lambda x: x["size"][k], K_) + r" \\")
            else:
                assert not any(k in x["size"] for x in v), (N, k)
        if N == "Ninety":          # same residual as the row above
            continue
        if N == "Ds":              # n = 100 as in the other SUPG tables; the row with Eq. (5) follows
            v = [load(R, "delivered/choices_scholar.json")]; rule5 = nat["DBLP-Scholar"]
        q_ = lambda b, a, q: np.mean([x["proxy"][b][a][q] for x in v]); y = lambda b, a: f"{dec(q_(b, a, 'recall'))} & {pct(q_(b, a, 'below'))} & {q_(b, a, 'calls') / q_(b, 'ahr', 'calls'):.2f}"; name = "1{,}000 statements" if N == "Eighty" else lab
        T["tab_proxy"].append(f"{name} & " + " & ".join(y(b, "formulas") for b in ("0.125", "0.25", "0.5")) + r" \\"); T["tab_proxy_more"].append(f"{name} & " + " & ".join(y(b, "formulas") for b in ("1.0", "2.0", "4.0")) + r" \\"); back[N] = (y("1.0", "formulas"), y("0.125", "formulas"))
        if N == "Ds":
            z = lambda b: f"{dec(rule5['proxy'][b]['formulas']['recall'])} & {pct(rule5['proxy'][b]['formulas']['below'])} & {rule5['proxy'][b]['formulas']['calls'] / rule5['proxy'][b]['ahr']['calls']:.2f}"
            for t, bs in (("tab_proxy", ("0.125", "0.25", "0.5")), ("tab_proxy_more", ("1.0", "2.0", "4.0"))):
                T[t].append(r"\quad $n$ by Eq.~(5) & " + " & ".join(z(b) for b in bs) + r" \\")
            for q, x in zip(("Rec", "Low", "Ratio"), z("0.125").split(" & ")):
                o.add(f"XSDsRule{q}", x, c_)
        for b, B in (("0.125", "Eighth"), ("0.25", "Quarter"), ("0.5", "Half"), ("1.0", "One"), ("4.0", "Four")):
            for q, x in zip(("Rec", "Low", "Ratio"), y(b, "formulas").split(" & ")):
                o.add(f"XS{N}{B}{q}", x, c_)
    sk = load(R, "delivered/scholar_key.json"); k_ = "delivered/scholar_key.json"
    o.add("SkNoYear", pct(sk["no_year"]), k_); o.add("SkLooseFound", intc(sk["loose_title"]["found"]), k_); o.add("SkLooseCalls", intc(sk["loose_title"]["calls"]), k_)
    y = sk["keys"]["title, year"]["n100"]; o.add("SkOwnRes", dec(y["got_all"]), k_); o.add("SkOwnCalls", intc(y["calls"]), k_)
    x = sk["keys"]["title"]; assert x["n100"]["certified_rate"] == 1
    o.add("SkShare", pct(x["share"]), k_); o.add("SkWrong", str(x["exact_wrong"]), k_); o.add("SkPartner", intc(x["partners"]), k_); o.add("SkRes", dec(x["n100"]["got_all"]), k_); o.add("SkCalls", intc(x["n100"]["calls"]), k_)
    return back


def build(R):
    o = Out(); T = o.tabs
    rng = lambda v, nd=3, f=neg: f"[{f(v[0], nd)}, {f(v[1], nd)}]"

    # ---- statements and full-file chemistry (w_confirm)
    st, ch, J = deliver(R, "w_statements", load(R, "w_confirm/statements.json")["per_seed"]), deliver(R, "w_chemistry", load(R, "w_confirm/chemistry.json")["per_seed"]), load(R, "w_confirm/judgement.json")
    s_ = "w_confirm/statements.json"; c_ = "w_confirm/chemistry.json"; j_ = "w_confirm/judgement.json"
    m = lambda k, a, q: col(st, lambda s: s["main"][k][a].get(q))
    for lab, k in (("Nat", "natural"), ("Zero", "pi00"), ("Half", "pi50"), ("Eighty", "pi80"), ("Ninety", "pi90")):
        for a, A in (("ahr", "Ahr"), ("slack", "Slack")):
            for q, Q in (("final_residual_recall", "Res"), ("overall_final_recall", "All"), ("certified_final_below", "Viol"), ("cost_ratio", "Cost")):
                o.add(f"St{lab}{A}{Q}", dec(m(k, a, q).mean()), s_)
        o.add(f"St{lab}Goal", dec(col(st, lambda s: s["main"][k]["_slack_goal"]).mean(), 2), s_)
        o.add(f"St{lab}ExactAll", dec(col(st, lambda s: s["main"][k]["_exact_only"]["overall_final_recall"]).mean()), s_)
    z = lambda per, k, q: col(per, lambda s: s["main"][k]["_sizes"][q]).mean()
    for q, Q in (("exact", "Exact"), ("residual", "Residual"), ("residual_true", "Partner"), ("full_calls", "FullCalls")):
        o.add(f"StNat{Q}", intc(z(st, "natural", q)), s_)
    o.add("StNatThreeRes", dec(col(st, lambda s: s["main"]["natural"]["_fixed"]["3"]["final_residual_recall"]).mean()), s_)
    e = J["estimates"]
    o.add("StDiffEighty", dec(e["H1"]["mean"]), j_); o.add("StDiffEightyHolm", rng(e["H1"]["ci"], 3, dec), j_)
    o.add("StCostHolm", rng(e["H3"]["ci"], 3, dec), j_)
    o.add("QualGain", dec(e["H4"]["mean"]), j_); o.add("QualGainHolm", rng(e["H4"]["ci"], 3, dec), j_)
    for k, K in (("1", "One"), ("3", "Three"), ("10", "Ten")):
        for a, A in (("with", "With"), ("without", "Without")):
            o.add(f"Qual{A}{K}", dec(col(st, lambda s: s["qualifiers"][k][a]).mean()), s_)
    for b, B in (("250", "Small"), ("1000", "Mid"), ("8000", "Large")):
        o.add(f"Batch{B}", dec(col(st, lambda s: s["batch"][b]["cost_ratio"]).mean(), 2), s_)
    T["tab_noise"] = []
    for i, n in enumerate(("Zero", "Tiny", "One", "Five")):
        g = lambda q: col(st, lambda s: s["noise"][i][q]).mean()
        o.add(f"Noise{n}Rec", dec(g("final_residual_recall")), s_); o.add(f"Noise{n}Wrong", pct(g("wrong_link_rate"), 1), s_)
        o.add(f"Noise{n}Viol", pct(g("certified_below"), 0 if n == "Five" else 1), s_); o.add(f"Noise{n}Cert", pct(g("certified_rate")), s_)
        T["tab_noise"].append(" & ".join((pct(st[0]["noise"][i]["error"], 1), pct(g("certified_rate")), dec(g("final_residual_recall")),
                                          pct(g("certified_below"), 1), pct(g("wrong_link_rate"), 1))) + r" \\")
    for k, K in (("standard_keys", "Std"), ("tautomer_key", "Taut")):
        g = lambda a, q: col(ch, lambda s: s["main"][k][a].get(q))
        for q, Q in (("exact", "Exact"), ("residual", "Residual"), ("residual_true", "Partner"), ("full_calls", "FullCalls")):
            o.add(f"Ch{K}{Q}", intc(z(ch, k, q)), c_)
        for a, A in (("ahr", "Ahr"), ("slack", "Slack")):
            for q, Q in (("final_residual_recall", "Res"), ("overall_final_recall", "All"), ("certified_final_below", "Viol"), ("cost_ratio", "Cost"), ("certified_rate", "Cert")):
                o.add(f"Ch{K}{A}{Q}", dec(g(a, q).mean()), c_)
        o.add(f"Ch{K}ExactAll", dec(col(ch, lambda s: s["main"][k]["_exact_only"]["overall_final_recall"]).mean()), c_)
        o.add(f"Ch{K}Goal", dec(col(ch, lambda s: s["main"][k]["_slack_goal"]).mean(), 2), c_)
        o.add(f"Ch{K}Seconds", intc(col(ch, lambda s: s["main"][k]["_seconds"]).mean()), c_ + " (machine)")
    o.add("ChStdThreeRes", dec(col(ch, lambda s: s["main"]["standard_keys"]["_fixed"]["3"]["final_residual_recall"]).mean()), c_)
    o.add("ChTautExactAllHolm", rng(e["H5"]["ci"], 4, dec), j_)
    o.add("ChQueries", intc(z(ch, "standard_keys", "exact") + z(ch, "standard_keys", "residual")), c_)
    o.add("StQueries", intc(z(st, "natural", "exact") + z(st, "natural", "residual")), s_)
    for k, K in (("natural", "Nat"), ("pi80", "Eighty"), ("standard_keys", "Std"), ("tautomer_key", "Taut")):
        o.add(f"Viol{K}", pct(e["H2"][k]["mean"], 1), j_); o.add(f"Viol{K}Upper", pct(e["H2"][k]["ci"][1], 1), j_)

    # ---- chemistry workloads A and B
    k_ = "k_confirm/confirm.json"; K = deliver(R, "k", load(R, k_)["per_seed"]); KJ = load(R, "k_confirm/judgement.json")["estimates"]
    ck = lambda d, a, q: col(K, lambda s: s["main"][AB[d]][a].get(q))
    for d in AB:
        for a, A in (("e2e_select", "Ahr"), ("slack_e2e", "Slack"), ("survival_k3", "Surv")):
            for q, Q in (("final_residual_recall", "Res"), ("overall_final_recall", "All"), ("certified_final_below", "Viol"), ("cost_ratio", "Cost")):
                o.add(f"K{d}{A}{Q}", dec(ck(d, a, q).mean()), k_)
        o.add(f"K{d}Diff", dec(KJ["H4"][AB[d]]["mean"]), "k_confirm/judgement.json")
        o.add(f"K{d}CostInc", pct(KJ["H3"][AB[d]]["mean"]), "k_confirm/judgement.json")
        o.add(f"K{d}BargainDiff", neg(col(K, lambda s: s["main"][AB[d]]["_pairs"]["bargain_e2e"]["diff"]).mean()), k_)
        o.add(f"K{d}BargainCost", pct(abs(x := col(K, lambda s: s["main"][AB[d]]["_pairs"]["bargain_e2e"]["cost_increase"]).mean())), k_)
        o.add(f"K{d}BargainCostSign", "cheaper" if x > 0 else "more expensive", k_)
    c1_ = "c1_confirm/confirm.json"; C = load(R, c1_)["per_seed"]
    for v, N in (("all_bonferroni", "AllBonf"), ("all_fixed", "AllSeq"), ("res_bonferroni", "ResBonf"), ("res_fixed", "ResSeq")):
        g = lambda q: col(C, lambda s: s["factorial"][v].get(q))
        o.add(f"Fac{N}Cert", pct(g("certified_rate").mean()), c1_); o.add(f"Fac{N}Viol", pct(g("certified_residual_below").mean(), 1), c1_)
    b_ = "b_confirm/confirm.json"; B = load(R, b_)["per_seed"]
    for d in AB:
        for f, N in (("tautomer", "Taut"), ("charge", "Charge"), ("stereo_loss", "Stereo")):
            v = [x for s in B if (x := s["main"][AB[d]]["e2e_select"]["family"].get(f)) is not None]
            o.add(f"Fam{d}{N}", dec(np.mean(v)), b_); o.add(f"Fam{d}{N}Seeds", str(len(v)), b_)
        o.add(f"K{d}Outside", pct(1 - col(K, lambda s: s["sizes"][AB[d]]["residual_true"] / s["sizes"][AB[d]]["residual"]).mean()), k_)
        o.add(f"K{d}Floor", pct(col(K, lambda s: s["sizes"][AB[d]]["below_floor"] / (s["sizes"][AB[d]]["below_floor"] + s["sizes"][AB[d]]["residual_true"])).mean(), 2), k_)
        o.add(f"K{d}Partner", intc(col(K, lambda s: s["sizes"][AB[d]]["residual_true"]).mean()), k_)
    o.add("StNatOutside", pct(1 - z(st, "natural", "residual_true") / z(st, "natural", "residual")), s_)
    o.add("StNatFloor", intc(z(st, "natural", "below_floor")), s_)
    for n, N in (("ahr_standard", "Std"), ("ahr_tautomer", "Taut")):
        kbs = load(R, "key_baselines/result.json")["methods"][n]
        o.add(f"KeySec{N}", intc(np.mean([v["seconds"] for v in kbs.values()])), "key_baselines/result.json (machine)")
    b2_ = "b2_confirm/confirm.json"; B2 = load(R, b2_)["per_seed"]; BJ = load(R, "b2_confirm/judgement.json")["estimates"]
    ext = {}
    for d in AB:
        g = lambda *p: col(B, lambda s: __import__("functools").reduce(lambda x, q: x[q], p, s["main"][AB[d]])).mean()
        ext[d] = {"AHR": (g("e2e_select", "received_residual_recall"), g("e2e_select", "total_calls"))}
        for a, A in (("supg_all", "SupgAll"), ("supg_residual_score", "SupgScore"), ("supg_residual_rank", "SupgRank")):
            ext[d][A] = (g("methods", a, "received_residual_recall"), g("methods", a, "total_calls"))
            o.add(f"B{d}{A}Res", dec(ext[d][A][0]), b_); o.add(f"B{d}{A}Calls", intc(ext[d][A][1]), b_)
            o.add(f"B{d}{A}Inc", pct(abs(g("pairs", a, "cost_increase"))), b_)
        o.add(f"B{d}SupgAllOverall", dec(g("methods", "supg_all", "overall_recall")), b_)
        o.add(f"B{d}AhrRes", dec(ext[d]["AHR"][0]), b_); o.add(f"B{d}AhrCalls", intc(ext[d]["AHR"][1]), b_)
        for h, N in (("R1", "Splink"), ("R2", "Dedupe"), ("R3", "Verify")):
            o.add(f"T{d}{N}Diff", neg(BJ[h][AB[d]]["mean"]), "b2_confirm/judgement.json")
            o.add(f"T{d}{N}DiffHolm", rng(BJ[h][AB[d]]["ci"]), "b2_confirm/judgement.json")
        o.add(f"T{d}VerifyMore", dec(-BJ["R3"][AB[d]]["mean"]), "b2_confirm/judgement.json")
    hb = lambda d, t: col(B2, lambda s: s["main"][AB[d]]["rank"][t]["heldout_final_recall"]).mean()
    ext_ = {d: tuple(col(B, lambda s: s["main"][AB[d]]["methods"]["slack_e2e"][q]).mean() for q in ("received_residual_recall", "total_calls")) for d in AB}
    for d in AB:
        ext[d]["Slack"] = ext_[d]; o.add(f"B{d}SlackRes", dec(ext_[d][0]), b_); o.add(f"B{d}SlackCalls", intc(ext_[d][1]), b_)
    T["tab_external"] = []
    for n, a in (("\\sys (residual target)", "AHR"), ("Overall-target policy", "Slack"), ("SUPG, whole result", "SupgAll"), ("SUPG, residual, similarity proxy", "SupgScore"), ("SUPG, residual, rank proxy", "SupgRank")):
        T["tab_external"].append(f"{n} & " + " & ".join(f"{dec(ext[d][a][0])} & {intc(ext[d][a][1])}" for d in AB) + r" \\")
    T["tab_budget"] = []
    hv = [col(B2, lambda s: s["main"][AB[d]]["e2e_select"]["heldout"]).mean() for d in AB]
    bud = [col(B2, lambda s: s["main"][AB[d]]["rank"]["tanimoto"]["verify_calls"]).mean() for d in AB]
    cal = [col(B2, lambda s: s["main"][AB[d]]["e2e_select"]["calibration"]).mean() for d in AB]
    for d, x, y in zip(AB, cal, bud):
        o.add(f"T{d}Cal", intc(x), b2_); o.add(f"T{d}Budget", intc(y), b2_)
    T["tab_budget"].append(f"\\sys{{}}$^*$ & {dec(hv[0])} & {intc(bud[0])} & {dec(hv[1])} & {intc(bud[1])} " + r"\\")
    for n, t in (("Similarity order + verification", "tanimoto"), ("Splink order + verification", "splink"), ("Dedupe order + verification", "dedupe")):
        T["tab_budget"].append(f"{n} & {dec(hb('A', t))} & {intc(bud[0])} & {dec(hb('B', t))} & {intc(bud[1])}" + r" \\")

    # ---- identity keys on the same queries (real engine)
    kb = load(R, "key_baselines/result.json")["methods"]; kb_ = "key_baselines/result.json"
    g = lambda n, q: np.mean([v[q] for v in kb[n].values() if v.get(q) is not None])
    T["tab_keys"] = []
    for n, lab in (("inchikey", "InChIKey"), ("connectivity", "+ connectivity key"), ("connectivity_verified", "+ connectivity key, all links verified"),
                   ("tautomer", "+ tautomer key"), ("tautomer_verified", "+ tautomer key, all links verified"),
                   ("top3_standard", "Standard keys + top 3 checked"), ("exhaustive_standard", "Standard keys + block scan"), ("ahr_standard", "\\sys, standard keys"),
                   ("top3_tautomer", "Tautomer key + top 3 checked"), ("exhaustive_tautomer", "Tautomer key + block scan"), ("ahr_tautomer", "\\sys, tautomer key")):
        N = n.title().replace("_", "").replace("3", "Three")
        stt = sorted({v["status"] for v in kb[n].values()}) if n.startswith("ahr") else ["--"]
        for q, Q, f in (("recall", "Rec", dec), ("tautomer_recall", "Tau", dec), ("wrong_links", "Wrong", lambda x: f"{x:.1f}"), ("calls", "Calls", intc)):
            o.add(f"Key{N}{Q}", f(g(n, q)), kb_)
        T["tab_keys"].append(f"{lab} & {dec(g(n, 'recall'))} & {dec(g(n, 'tautomer_recall'))} & {g(n, 'wrong_links'):.1f} & {intc(g(n, 'calls'))} & {', '.join(stt)}" + r" \\")
        if n in ("tautomer_verified", "ahr_standard"):
            T["tab_keys"].append(r"\midrule")

    rp = load(R, "key_baselines/released_preset.json")["runs"]
    for k, K_ in (("standard", "Standard"), ("tautomer", "Tautomer")):
        assert all(x["recall"] == x["table5_recall"] for x in rp[k].values()); o.add(f"Preset{K_}Saved", f"{100 * (1 - sum(x['calls'] for x in rp[k].values()) / sum(x['table5_calls'] for x in rp[k].values())):.1f}\\%", "key_baselines/released_preset.json")
    o.add("PresetExhaustMore", pct(sum(x["calls"] for x in rp["tautomer"].values()) / len(rp["tautomer"]) / g("exhaustive_tautomer", "calls") - 1), "key_baselines/released_preset.json")
    # ---- every planned hypothesis with its outcome (supplement)
    T["tab_hyp"] = []; failed = 0; late = {("k_confirm", "H4"), ("r_confirm", "H1"), ("n_confirm", "H2")}      # supported by the recall of the limit, not by delivered recall
    for exp, name, hyps in HYP:
        d = load(R, f"{exp}/judgement.json"); sup = d.get("supported") or d["primary"]["supported"]
        for h, text in hyps:
            ok = sup[h]; failed += not ok
            T["tab_hyp"].append(f"{name} & {h} & {text} & {effect((d.get('primary') or d)['estimates'][h])} & {'supported' if ok and (exp, h) not in late else 'not supported'}{'$^\\ddagger$' if (exp, h) in late else ''}" + r" \\")
            assert not ((exp, h) in late and not ok)
    count = sum(len(h) for _, _, h in HYP)
    if Path(R, "s_confirm/judgement.json").exists():
        rows, bad, _ = r16.hypotheses(R, load, effect, dec); T["tab_hyp"] += rows; failed += bad; count += len(rows)
    if Path(R, "u_confirm/judgement.json").exists():
        rows, bad = r20.hypotheses(R, load, effect, dec, pct); T["tab_hyp"] += rows; failed += bad; count += len(rows)
    if Path(R, "v_confirm/judgement.json").exists():
        rows, bad, more = r23.hypotheses(R, load, effect, dec, pct); T["tab_hyp"] += rows; failed += bad; count += more
    if Path(R, "x_confirm/judgement.json").exists():
        rows, bad, more = r24.hypotheses(R, load, effect, dec, pct); T["tab_hyp"] += rows; failed += bad; count += more
        rows, bad, more = r25.hypotheses(R, load, dec, pct); T["tab_hyp"] += rows; failed += bad; count += more
        rows, bad, more = r26.hypotheses(R, load, dec, pct); T["tab_hyp"] += rows; failed += bad; count += more
        rows, bad, more = r27.hypotheses(R, load, dec, pct); T["tab_hyp"] += rows; failed += bad; count += more
    if Path(R, "h_confirm/judgement.json").exists():
        rows, bad, more = r37.hypotheses(R, load, dec, pct); T["tab_hyp"] += rows; failed += bad; count += more
    if Path(R, "o_confirm/judgement.json").exists():
        rows, bad, more = e19.hypotheses(R, load, dec, pct); T["tab_hyp"] += rows; failed += bad; count += more
    if Path(R, "m_confirm/judgement.json").exists():
        rows, bad, more = e20.hypotheses(R, load, dec, pct); T["tab_hyp"] += rows; failed += bad; count += more
    if Path(R, "f_confirm/judgement.json").exists():
        rows, bad, more = e21.hypotheses(R, load, dec, pct); T["tab_hyp"] += rows; failed += bad; count += more
    if Path(R, "e_confirm/judgement.json").exists():
        rows, bad, more = e22.hypotheses(R, load, dec, pct); T["tab_hyp"] += rows; failed += bad; count += more
    word = ("none", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen")
    o.add("HypAll", str(count), "*/judgement.json"); o.add("HypFailed", word[failed], "*/judgement.json"); o.add("HypFailedDelivered", word[failed + len(late)], "*/judgement.json, delivered/*.json")

    pc = load(R, "proof_checks/result.json")
    for n, N in (("60", "Sixty"), ("100", "Hundred"), ("150", "HundredFifty"), ("200", "TwoHundred"), ("400", "FourHundred")):
        o.add(f"Proof{N}", dec(pc["worst"][n]["max_probability"], 4), "proof_checks/result.json")
    o.add("ProofTail", intc(pc["tail"]["combinations"]), "proof_checks/result.json")
    assert not pc["tail"]["violations"] and not any(v["violations"] for v in pc["condition"].values())

    # ---- second-round experiment: decidable queries, calibration size, capped limits
    r_ = "r_confirm"; RS = deliver(R, "statements", load(R, r_, "statements.json")["per_seed"]); RC = deliver(R, "chemistry", load(R, r_, "chemistry.json")["per_seed"])
    RF = deliver(R, "full", load(R, r_, "full.json")["per_seed"]); RJ = load(R, r_, "judgement.json")["estimates"]
    W = {"Nat": [s["natural"] for s in RS], "Eighty": [s["pi80"] for s in RS], "Ninety": [s["pi90"] for s in RS],
         "A": [s["A"] for s in RC if "A" in s], "B": [s["B"] for s in RC if "B" in s], "All": [s["all"] for s in RF]}
    ARM = {"Nat": "rule", "Eighty": "n100", "Ninety": "n100", "A": "n100", "B": "n100", "All": "rule"}   # calibration size by the rule
    rv = lambda w, arm, a, q: col(W[w], lambda s: s[arm][a][q])
    fa = lambda w, q: col(W[w], lambda s: s["facts"][q])
    for w in W:
        for a, A in (("ahr", "Ahr"), ("slack", "Slack")):
            for q, Q in (("all", "Res"), ("decidable", "Dec"), ("undecidable", "Und"), ("overall", "All")):
                o.add(f"R{w}{A}{Q}", dec(np.nanmean(rv(w, ARM[w], a, q))), r_)
            o.add(f"R{w}{A}Viol", pct(rv(w, ARM[w], a, "below_got").mean(), 1), r_); o.add(f"R{w}{A}Rho", dec(rv(w, ARM[w], a, "rho_all").mean()), r_); o.add(f"R{w}{A}Cost", dec(rv(w, ARM[w], a, "cost").mean(), 2), r_)
        o.add(f"R{w}Gap", dec((rv(w, ARM[w], "ahr", "all") - rv(w, ARM[w], "slack", "all")).mean()), r_)
        o.add(f"R{w}Und", pct(fa(w, "undecidable_share").mean(), 0 if w in ("Nat", "Eighty", "Ninety") else 1), r_)
        o.add(f"R{w}TopOne", dec(fa(w, "decidable_top1").mean()), r_); o.add(f"R{w}Unlim", pct(col(W[w], lambda s: s[ARM[w]]["ahr"]["limits"].get("0", 0) / 200).mean()), r_)
        o.add(f"R{w}Size", str(int(round(col(W[w], lambda s: s[ARM[w]]["_n"]).mean()))), r_)
        o.add(f"R{w}WrongExact", intc(fa(w, "wrong_exact").mean()), r_); o.add(f"R{w}Exact", intc(fa(w, "exact").mean()), r_)
        o.add(f"R{w}ExactPrec", dec((1 - fa(w, "wrong_exact") / fa(w, "exact")).mean()), r_)
        o.add(f"R{w}ExactCalls", intc(fa(w, "exact_calls").mean()), r_); o.add(f"R{w}Partner", intc(fa(w, "partners").mean()), r_)
        o.add(f"R{w}CalShare", pct((rv(w, ARM[w], "ahr", "calibration") / fa(w, "full_calls")).mean()), r_)
        o.add(f"R{w}CostTheta", dec(((rv(w, ARM[w], "ahr", "calibration") + rv(w, ARM[w], "ahr", "execution")) / col(W[w], lambda s: s["facts"]["fixed"]["0"]["calls"])).mean(), 2), r_)
        o.add(f"R{w}Ratio", f"{((rv(w, ARM[w], 'ahr', 'calibration') + rv(w, ARM[w], 'ahr', 'execution')) / (rv(w, ARM[w], 'slack', 'calibration') + rv(w, ARM[w], 'slack', 'execution'))).mean():.1f}", r_)
    o.add("RNatSlackHundred", dec(rv("Nat", "n100", "slack", "all").mean()), r_)
    o.add("RNatHundredCost", dec(rv("Nat", "n100", "ahr", "cost").mean(), 2), r_); o.add("RNatHundredUnlim", pct(col(W["Nat"], lambda s: s["n100"]["ahr"]["limits"].get("0", 0) / 200).mean()), r_)
    o.add("RNatHundredUnlimCost", dec(col(W["Nat"], lambda s: s["n100"]["ahr"]["unlimited"]["cost"]).mean(), 2), r_)
    o.add("RNatHundredFiniteCost", dec(col(W["Nat"], lambda s: s["n100"]["ahr"]["finite"]["cost"]).mean(), 2), r_)
    o.add("RNatHundredFiniteRes", dec(col(W["Nat"], lambda s: s["n100"]["ahr"]["finite"]["all"]).mean()), r_)
    o.add("RAllHundredCost", dec(rv("All", "n100", "ahr", "cost").mean(), 2), r_)
    o.add("RNatUndTopOne", dec(fa("Nat", "undecidable_top1").mean(), 2), r_)
    for d in "AB":
        o.add(f"RGapDec{d}", dec(RJ["H1"][d]["mean"]), r_ + "/judgement.json"); o.add(f"RGapDec{d}Holm", rng(RJ["H1"][d]["ci"], 3, dec), r_ + "/judgement.json")
    o.add("RCostHolm", rng(RJ["H3"]["ci"], 3, dec), r_ + "/judgement.json"); o.add("RCostMean", dec(RJ["H3"]["mean"]), r_ + "/judgement.json")
    o.add("RViolMax", pct(max(v["ci"][1] for v in RJ["H4"].values()), 1), r_ + "/judgement.json")
    o.add("RViolRuleMax", pct(max(v["mean"] for v in RJ["H4"].values()), 1), r_ + "/judgement.json")
    T["tab_cap"] = []
    for c, C2, lab in ((0, "None", "none"), (20, "Twenty", "20"), (10, "Ten", "10"), (5, "Five", "5"), (3, "Three", "3")):
        cells = []
        for w in "AB":
            a = f"cap{c}" if c else "ahr"
            wt = rv(w, "n100", a, "certified_rate"); mean = lambda q: np.nansum(rv(w, "n100", a, q) * wt) / wt.sum()
            o.add(f"RCap{C2}{w}Cert", pct(wt.mean(), 0), r_); o.add(f"RCap{C2}{w}Below", pct(rv(w, "n100", a, "below").mean(), 1), r_)
            fx = col(W[w], lambda s: s["facts"]["fixed"][str(c)]["recall"]).mean(); o.add(f"RCap{C2}{w}True", dec(fx), r_)
            ref = rv(w, "n100", a, "refused_calls"); ref = None if np.isnan(ref).all() else np.nanmean(ref)
            cells += [dec(fx), pct(wt.mean(), 1 if wt.mean() < .01 else 0), pct(rv(w, "n100", a, "below").mean(), 1), dec(mean("cost"), 2)]
        T["tab_cap"].append(f"{lab} & " + " & ".join(cells) + r" \\")
    o.add("RCapNatTen", pct(rv("Nat", "n100", "cap10", "certified_rate").mean(), 1), r_); o.add("RCapNatTwenty", pct(rv("Nat", "n100", "cap20", "certified_rate").mean(), 1), r_)

    for w in W:      # absolute numbers behind the ratios
        calls = {a: rv(w, ARM[w], a, "calibration") + rv(w, ARM[w], a, "execution") for a in ("ahr", "slack")}
        more = (rv(w, ARM[w], "ahr", "all") - rv(w, ARM[w], "slack", "all")) * fa(w, "partners"); extra = calls["ahr"] - calls["slack"]
        o.add(f"R{w}AhrCalls", intc(calls["ahr"].mean()), r_); o.add(f"R{w}SlackCalls", intc(calls["slack"].mean()), r_); o.add(f"R{w}FullCalls", intc(fa(w, "full_calls").mean()), r_)
        o.add(f"R{w}Residual", intc(fa(w, "residual").mean()), r_); o.add(f"R{w}More", intc(more.mean()), r_); o.add(f"R{w}MoreCalls", intc(extra.mean()), r_)
        o.add(f"R{w}PerPartner", intc(extra.mean() / more.mean()), r_)
        for a, A in (("ahr", "Ahr"), ("slack", "Slack")):
            o.add(f"R{w}{A}Miss", pct(1 - rv(w, ARM[w], a, "all").mean(), 1), r_)
        o.add(f"R{w}WrongShare", pct((fa(w, "wrong_exact") / fa(w, "exact")).mean(), 1), r_)
        o.add(f"R{w}Decidable", pct(1 - fa(w, "undecidable_share").mean(), 0 if w in ("Nat", "Eighty", "Ninety") else 1), r_)
        o.add(f"R{w}FixedThree", dec(col(W[w], lambda s: s["facts"]["fixed"]["3"]["recall"]).mean()), r_); o.add(f"R{w}FixedTen", dec(col(W[w], lambda s: s["facts"]["fixed"]["10"]["recall"]).mean()), r_)
        o.add(f"R{w}Fifty", pct(col(W[w], lambda s: s[ARM[w]]["ahr"]["limits"].get("50", 0) / 200).mean()), r_)
    for d in "AB":
        o.add(f"RRefuseCalls{d}", intc(np.nanmean(rv(d, "n100", "cap10", "refused_calls"))), r_)
    from scipy.stats import binom
    for n, N in ((100, "Hundred"), (520, "FiveTwenty")):
        c = max(c for c in range(n) if binom.cdf(c, n, .05) <= .05); o.add(f"Allow{N}", {1: "one"}.get(c, str(c)), "binomial"); o.add(f"AllowRate{N}", dec(1 - c / n, 2), "binomial")
    npz = load(R, "key_baselines/natural_pairs.json"); n_ = "key_baselines/natural_pairs.json"; q = [r for r in npz["rows"] if r["has_partner"]]
    diff = [r for r in q if not r["same_string"]]; conn = lambda r: r["exact"] == "residual" and r["keys"]["connectivity"] in ("partner", "ambiguous")
    o.add("PairAll", str(len(q)), n_); o.add("PairDiff", str(len(diff)), n_); o.add("PairKeys", str(sum(r["exact"] == "partner" for r in diff)), n_)
    o.add("PairStereo", str(sum(map(conn, diff))), n_); o.add("PairRest", ("no", "one", "two", "three")[sum(r["exact"] == "residual" and not conn(r) for r in diff)], n_)
    o.add("PairCollection", intc(npz["collection"]), n_)
    kk = load(R, "key_baselines/result.json")["methods"]; mc_ = lambda n: np.mean([v["calls"] for v in kk[n].values()])
    o.add("KeyExhaustMore", pct(mc_("ahr_tautomer") / mc_("exhaustive_tautomer") - 1), "key_baselines/result.json")
    for d in AB:
        inc = -col(K, lambda s: s["main"][AB[d]]["_pairs"]["bargain_e2e"]["cost_increase"]).mean() if "bargain_e2e" not in K[0]["main"][AB[d]] else ck(d, "bargain_e2e", "total_calls").mean() / ck(d, "e2e_select", "total_calls").mean() - 1
        o.add(f"K{d}BargainMore", pct(inc), k_); print(d, "bargain", inc)

    # composition of the chemical residual by type of change
    for w in ("A", "B", "All"):
        tot = lambda f, q: sum(s["families"][f][q] for s in W[w] if f in s["families"])
        every = sum(v["partners"] for s in W[w] for v in s["families"].values())
        o.add(f"RTaut{w}Share", pct(tot("tautomer", "partners") / every, 1), r_)
        o.add(f"RStereo{w}Cases", str(tot("stereo_loss", "partners")), r_)
        assert tot("stereo_loss", "partners") == tot("stereo_loss", "undecidable")     # every such case is undecidable (stated in the paper)

    # tautomer key on all records: absolute numbers (w_confirm)
    tk = lambda f: col(ch, lambda s: f(s["main"]["tautomer_key"])).mean()
    o.add("ChTautMore", intc(tk(lambda v: (v["ahr"]["final_residual_recall"] - v["slack"]["final_residual_recall"]) * v["_sizes"]["residual_true"])), c_)
    o.add("ChTautMoreCalls", intc(tk(lambda v: v["ahr"]["total_calls"] - v["slack"]["total_calls"])), c_)
    o.add("ChTautPerPartner", intc(tk(lambda v: v["ahr"]["total_calls"] - v["slack"]["total_calls"]) / tk(lambda v: (v["ahr"]["final_residual_recall"] - v["slack"]["final_residual_recall"]) * v["_sizes"]["residual_true"])), c_)
    o.add("ChTautExactCalls", intc(tk(lambda v: v["_exact_only"]["calls"])), c_)
    o.add("ChStdExactCalls", intc(col(ch, lambda s: s["main"]["standard_keys"]["_exact_only"]["calls"]).mean()), c_)
    for q, Q in (("final_residual_recall", "Res"), ("overall_final_recall", "All")):
        o.add(f"ChTautThree{Q}", dec(tk(lambda v: v["_fixed"]["3"][q]), 3 if Q == "Res" else 4), c_)
    o.add("ChTautThreeCalls", intc(tk(lambda v: v["_fixed"]["3"]["total_calls"])), c_)
    o.add("ChTautAhrAllFour", dec(tk(lambda v: v["ahr"]["overall_final_recall"]), 4), c_); o.add("ChTautSlackAllFour", dec(tk(lambda v: v["slack"]["overall_final_recall"]), 4), c_)

    # cost ratios of mean calls, beside the per-sample averages used by the locked criteria
    for d in AB:
        o.add(f"K{d}CostIncMean", pct(ck(d, "e2e_select", "total_calls").mean() / ck(d, "survival_k3", "total_calls").mean() - 1), k_)
        o.add(f"B{d}SupgRankMean", pct(ext[d]["AHR"][1] / ext[d]["SupgRank"][1] - 1, 0), b_)
        for a, A in (("supg_residual_rank_official", "RankOff"), ("supg_residual_score_official", "ScoreOff"), ("supg_all_official", "AllOff")):
            g = lambda q: col(B, lambda s: s["main"][AB[d]]["methods"][a][q]).mean()
            ext[d][A] = (g("received_residual_recall"), g("total_calls"))

    # ---- supplement: planned secondary results, limits, spread
    T["tab_secondary"] = [T["tab_external"][0], T["tab_external"][1], r"\midrule"]
    for lab, a, bs in (("SUPG, whole result, formulas of the paper", "SupgAll", 1), ("SUPG, whole result, public-code conventions", "AllOff", 1),
                       ("SUPG, residual, similarity, formulas of the paper", "SupgScore", 1), ("SUPG, residual, similarity, public-code conventions", "ScoreOff", 1),
                       ("SUPG, residual, rank, formulas of the paper", "SupgRank", 1), ("SUPG, residual, rank, public-code conventions", "RankOff", 1)):
        T["tab_secondary"].append(f"{lab} & " + " & ".join(f"{dec(ext[d][a][0])} & {intc(ext[d][a][1])}" for d in AB) + r" \\")
    T["tab_secondary"].append(r"\midrule")
    for lab, t in (("Splink order, trained on the calibration labels", "splink"), ("Splink order, trained with EM", "splink_em")):
        T["tab_secondary"].append(f"{lab} & {dec(hb('A', t))} & {intc(bud[0])} & {dec(hb('B', t))} & {intc(bud[1])}" + r" \\")
    names = (("A", "Chemistry A"), ("B", "Chemistry B"), ("All", "Chemistry, all records"), ("Nat", "Statements, all"), ("Eighty", "\\quad 1{,}000 + 4{,}000 exact"), ("Ninety", "\\quad 1{,}000 + 9{,}000 exact"))
    T["tab_limits"], T["tab_spread"], T["tab_sweep"] = [], [], []
    for w, lab in names:
        for arm in (("n100", "rule") if w in ("Nat", "All") else ("n100",)):
            tot = 200 * len(W[w]); sh = lambda k: sum(s[arm]["ahr"]["limits"].get(str(k), 0) for s in W[w]) / tot
            f = lambda g, q: np.nanmean(col(W[w], lambda s: s[arm]["ahr"][g][q]))
            size = int(round(col(W[w], lambda s: s[arm]["_n"]).mean()))
            T["tab_limits"].append(f"{lab} & {size} & " + " & ".join(pct(sh(k)) for k in (0, 50, 20, 10, 5)) + f" & {pct(sh(3) + sh(2) + sh(1))} & "
                                   + " & ".join(f"{intc(rv(w, arm, 'ahr', q).mean())}" for q in ("calibration", "execution")) + r" \\")
            T["tab_spread"].append(f"{lab} & {size} & " + " & ".join(f"{dec(np.nanmean(v := rv(w, arm, a, q)))} ({dec(np.nanstd(v, ddof=1))})" for a in ("ahr", "slack") for q in ("decidable", "all", "cost")) + r" \\")
    for n in ("60", "100", "200", "400", "800"):
        cells = []
        for w in ("Nat", "A", "B"):
            if n not in W[w][0]["sweep"]:
                cells += ["--"] * 3; continue
            g = lambda q: col(W[w], lambda s: s["sweep"][n]["ahr"][q]).mean()
            cells += [dec(g("cost"), 2), dec(g("all")), pct(g("below"), 1)]
        T["tab_sweep"].append(f"{n} & " + " & ".join(cells) + r" \\")

    # ---- comments of the third review round
    share_ = lambda w, arm, a: rv(w, arm, a, "below").sum() / rv(w, arm, a, "certified_rate").sum()
    o.add("RCapFiveAIssued", pct(share_("A", "n100", "cap5")), r_); o.add("RCapThreeAIssued", pct(share_("A", "n100", "cap3")), r_)
    o.add("RCapThreeAWrong", str(round(200 * rv("A", "n100", "cap3", "below").sum())), r_); o.add("RCapThreeACount", str(round(200 * rv("A", "n100", "cap3", "certified_rate").sum())), r_); o.add("RCapThreeATried", intc(200 * len(W["A"])), r_)
    o.add("RCapNatTwentyIssued", pct(share_("Nat", "n100", "cap20")), r_)
    every = [col(W[w], lambda s: s[arm][a]["below"]).mean() for w in W for arm in ("n100", "rule") for a in W[w][0][arm] if a[0] != "_" and a != "slack"]
    every += [col(W[w], lambda s: s["sweep"][n]["ahr"]["below"]).mean() for w in ("Nat", "A", "B") for n in W[w][0]["sweep"]]
    o.add("RViolAnyMax", pct(max(every), 1), r_)
    cheap = lambda q: rv("All", "n100", "slack", q); cc = (cheap("calibration") + cheap("execution")).mean(); ac = (rv("All", "rule", "ahr", "calibration") + rv("All", "rule", "ahr", "execution")).mean()
    mo = ((rv("All", "rule", "ahr", "all") - cheap("all")) * fa("All", "partners")).mean()
    o.add("RAllSlackCheapCalls", intc(cc), r_); o.add("RAllCheapRatio", f"{ac / cc:.1f}", r_); o.add("RAllCheapPerPartner", intc((ac - cc) / mo), r_); o.add("RAllCheapMore", intc(mo), r_); o.add("RAllCheapRes", dec(cheap("all").mean()), r_)
    for a, A in (("ahr", "Ahr"), ("slack", "Slack")):
        o.add(f"RAll{A}DecMiss", pct(1 - rv("All", "rule", a, "decidable").mean(), 1), r_)
    o.add("RAllGapDec", dec((rv("All", "rule", "ahr", "decidable") - rv("All", "rule", "slack", "decidable")).mean()), r_)
    o.add("RGapDecBLow", dec(RJ["H1"]["B"]["ci"][0], 4), r_ + "/judgement.json")
    o.add("RAllThreeCalls", intc(col(W["All"], lambda s: s["facts"]["fixed"]["3"]["calls"]).mean()), r_); o.add("RNatOneCalls", intc(col(W["Nat"], lambda s: s["facts"]["fixed"]["1"]["calls"]).mean()), r_)
    o.add("PairFirst", str(sum(x["rank"] == 1 for x in diff if x["exact"] == "residual")), n_); o.add("PairTopThree", str(sum(1 <= x["rank"] <= 3 for x in diff if x["exact"] == "residual")), n_)
    left = [x for x in diff if x["exact"] == "residual"]; o.add("PairConn", str(sum(x["keys"]["connectivity"] in ("partner", "ambiguous") for x in left)), n_); assert sorted(x["rank"] for x in left if x["keys"]["connectivity"] == "none") == [1, 5]
    o.add("PairLeft", str(sum(x["exact"] == "residual" for x in diff)), n_); non = [x for x in npz["rows"] if not x["has_partner"]]
    o.add("PairNone", str(len(non)), n_); o.add("PairNoneWrong", {3: "three"}[sum(x["exact"] == "other" for x in non)], n_)
    ec = {k: load(R, f"engine_checks/round16/{k}.json") for k in ("r_confirm", "n_confirm", "large", "k_confirm", "w_confirm")}; checks, nchk, lg = ec["r_confirm"]["runs"], ec["n_confirm"]["runs"], ec["large"]
    assert all(x["all_match"] for x in ec.values()) and all(x["match"] for x in checks + nchk + lg["runs"]) and len({ec[k]["engine_sha256"] for k in ("r_confirm", "n_confirm", "large")}) == 1
    ef = load(R, "engine_checks/round16/engine_files.json"); assert ef["engine_sha256"] == lg["engine_sha256"]      # the runs must come from the engine that is released
    here = Path(__file__).resolve().parents[1] / "code/src/txagentrag/join"; released = {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in here.glob("*.py") if f.name not in ("__init__.py", "cut.py", "lists.py")}      # cut.py (experiment 16) and lists.py (Proposition 5) are newer than these runs and change no file that they used; tests/test_ins2_cut.py and tests/test_ins2_lists.py check them
    assert {"engine.py", "models.py", "statements.py", "presets.py"} <= set(released) and all(ef["files"][k] == v for k, v in released.items()), "engine checks belong to another version of the engine"
    for lrun, lname in ((lg["runs"][0], "Full"), (lg["runs"][-1], "Ds")):
        o.add(f"Large{lname}Sec", intc(lrun["join_seconds"]), "engine_checks/large.json (machine)"); o.add(f"Large{lname}Mem", f"{lrun['peak_memory_gb']:.1f}", "engine_checks/large.json (machine)")
    older = [len(next(v for v in ec[k].values() if isinstance(v, list))) for k in ("k_confirm", "w_confirm")]; sk = load(R, "s_confirm/skeleton_engine_check.json"); assert sk["all_match"]; o.add("CheckAll", str(len(checks) + len(nchk) + len(lg["runs"]) + sum(older) + len(sk["runs"])), "engine_checks/round16/*.json, s_confirm/skeleton_engine_check.json")
    o.add("CheckChem", str(sum(x["workload"] in "AB" for x in checks)), "engine_checks/round16/r_confirm.json"); o.add("CheckNatural", str(len(nchk)), "engine_checks/round16/n_confirm.json")
    o.add("CheckMaxSize", str(max(x["engine"]["n"] for x in checks if x["workload"] in "AB")), "r_confirm/engine_check.json"); o.add("CheckNatSize", str(next(x["engine"]["n"] for x in checks if x["workload"] == "statements")), "r_confirm/engine_check.json")

    sp = deliver(R, "tautomer", load(R, "key_baselines/tautomer_split.json")["per_seed"]); k_s = "key_baselines/tautomer_split.json"
    V = {w: [x[k] for x in sp if k in x] for w, k in (("A", "A"), ("B", "B"), ("All", "all"))}
    for w in V:
        for a, A in (("ahr", "Ahr"), ("slack", "Slack")) if w == "All" else ():
            for q, Q in (("all", "Res"), ("decidable", "Dec"), ("undecidable", "Und"), ("overall", "All")):
                x = col(V[w], lambda s: s["rule"][a][q])
                if not np.isnan(x).all():
                    o.add(f"Split{w}{A}{Q}", dec(np.nanmean(x)), k_s)
                    o.add(f"Split{w}{A}{Q}Hundred", dec(np.nanmean(col(V[w], lambda s: s["n100"][a][q]))), k_s)
        o.add(f"Split{w}Und", pct(col(V[w], lambda s: s["facts"]["undecidable_share"]).mean()), k_s); o.add(f"Split{w}Partner", intc(col(V[w], lambda s: s["facts"]["partners"]).mean()), k_s)
        o.add(f"Split{w}DecPartner", intc(col(V[w], lambda s: s["facts"]["partners"] * (1 - s["facts"]["undecidable_share"])).mean()), k_s)
        std = col(W[w][:8], lambda s: s["facts"]["partners"] * (1 - s["facts"]["undecidable_share"])); o.add(f"Split{w}KeyShare", pct((1 - col(V[w], lambda s: s["facts"]["partners"] * (1 - s["facts"]["undecidable_share"])) / std).mean()), k_s)

    al = [x["all"]["rule"] for x in sp if "all" in x]; ns = [int(x["_n"]) for x in al]; o.add("SplitAllRuleCost", dec(np.mean([x["ahr"]["cost"] for x in al]), 2), k_s); o.add("SplitAllRuleSize", f"{min(ns)} to {max(ns)}", k_s)
    # ---- natural pairs of sources (n_confirm)
    NP = deliver(R, "natural", load(R, "n_confirm/n_confirm.json")["pairs"]); NJ = load(R, "n_confirm/judgement.json")["estimates"]; NL = load(R, "n_confirm/natural_loss.json"); n7 = "n_confirm/n_confirm.json"
    ND = load(R, "delivered/natural.json")["per_seed"][0]
    T["tab_natural"], T["tab_natural_caps"] = [], []
    for p, P in zip(NP, ("Da", "Ds", "Ag", "Ab")):
        z, u, h = p["sizes"], p["rule"], p["n100"]
        for q, Q in (("right", "Queries"), ("exact", "Exact"), ("residual", "Residual"), ("residual_partners", "Partner"), ("full_calls", "FullCalls"), ("exact_wrong", "WrongExact"), ("below_floor", "Floor"), ("several_partners", "Several"), ("queries_with_partner", "With")):
            o.add(f"N{P}{Q}", intc(z[q]), n7)
        o.add(f"N{P}Share", pct(p["exact_share"]), n7); o.add(f"N{P}First", dec(p["top1"]), n7); o.add(f"N{P}Size", intc(u["_n"]), n7); o.add(f"N{P}Goal", dec(u["_goal"], 2), n7)
        for arm, B_ in ((u, ""), (h, "Hundred")):
            for a, A in (("ahr", "Ahr"), ("slack", "Slack")):
                o.add(f"N{P}{B_}{A}Res", dec(arm[a]["all"]), n7); o.add(f"N{P}{B_}{A}All", dec(arm[a]["overall"]), n7); o.add(f"N{P}{B_}{A}Cost", dec(arm[a]["cost"], 2), n7)
                o.add(f"N{P}{B_}{A}Calls", intc(arm[a]["calibration"] + arm[a]["execution"]), n7); o.add(f"N{P}{B_}{A}Viol", pct(arm[a]["below"], 1), n7); o.add(f"N{P}{B_}{A}Cert", pct(arm[a]["certified_rate"]), n7)
        o.add(f"N{P}CostTheta", dec((u["ahr"]["calibration"] + u["ahr"]["execution"]) / p["fixed"]["0"]["calls"], 2), n7); o.add(f"N{P}ThetaCalls", intc(p["fixed"]["0"]["calls"]), n7); o.add(f"N{P}ThetaRes", dec(p["fixed"]["0"]["recall"]), n7)
        o.add(f"N{P}Upper", pct(NJ["H1"][p["pair"]]["upper"], 1), "n_confirm/judgement.json"); o.add(f"N{P}DrawScans", intc(z["residual"] / z["residual_partners"]), n7); o.add(f"N{P}PartnerShare", pct(z["residual_partners"] / z["residual"]), n7)
        T["tab_natural"].append(f"{p['pair'].replace('-', '--')} & {intc(z['right'])} & {dec(p['exact_share'], 2)} & {intc(z['residual_partners'])} & {dec(p['top1'], 2)} & {intc(u['_n'])} & {dec(u['ahr']['all'])} & {pct(u['ahr']['certified_rate'])} & "
                                f"{pct(u['ahr']['below_got'], 1)} & {dec(u['ahr']['cost'], 2)} & {dec(u['_goal'], 2)} & {dec(u['slack']['all'])} & {pct(u['slack']['below_got'], 1)} & {dec(u['slack']['cost'], 2)}" + r" \\")
        T["tab_natural_caps"].append(f"{p['pair'].replace('-', '--')} & {dec(h['ahr']['all'])} & {dec(h['ahr']['cost'], 2)} & " + " & ".join(f"{dec(p['fixed'][str(c)]['recall'])} & {pct(h[f'cap{c}']['certified_rate'], 0 if h[f'cap{c}']['certified_rate'] in (0, 1) or h[f'cap{c}']['certified_rate'] > .02 else 1)}" for c in (20, 10, 5, 3)) + r" \\")
    da = NP[0]; ex = lambda a: da["rule"][a]["calibration"] + da["rule"][a]["execution"]; m_ = (da["rule"]["ahr"]["all"] - da["rule"]["slack"]["all"]) * da["sizes"]["residual_partners"]
    o.add("NDaGap", dec(NJ["H2"]["DBLP-ACM"]["difference"]), "n_confirm/judgement.json"); o.add("NDaRatio", f"{ex('ahr') / ex('slack'):.1f}", n7); o.add("NDaMore", intc(m_), n7); o.add("NDaMoreCalls", intc(ex("ahr") - ex("slack")), n7); o.add("NDaPerPartner", intc((ex("ahr") - ex("slack")) / m_), n7)
    o.add("NDaLost", str(NL["shared"]["not_first"] + NL["single"]["not_first"]), "n_confirm/natural_loss.json")
    for g, G in (("shared", "Shared"), ("single", "Single")):
        o.add(f"NDa{G}Partner", str(NL[g]["partners"]), "n_confirm/natural_loss.json"); o.add(f"NDa{G}Lost", {6: "six"}.get(NL[g]["not_first"], str(NL[g]["not_first"])), "n_confirm/natural_loss.json")
        for a, A in (("ahr", "Ahr"), ("slack", "Slack")):
            o.add(f"NDa{G}{A}", dec(ND["rule"][a][f"got_{g}"]), "delivered/natural.json")
    s_ = NP[1]["exact_share"]; o.add("NDsKnownGoal", dec((.95 - s_) / (1 - s_), 2), n7); assert NP[1]["fixed"]["1"]["recall"] > (.95 - s_) / (1 - s_)
    o.add("NDsAhrCallsM", f"{(NP[1]['rule']['ahr']['calibration'] + NP[1]['rule']['ahr']['execution']) / 1e6:.2f}", n7); o.add("NDsHundredCalls", intc(round(NP[1]["n100"]["ahr"]["calibration"] + NP[1]["n100"]["ahr"]["execution"], -3)), n7); o.add("NDsOneCalls", intc(NP[1]["fixed"]["1"]["calls"]), n7); o.add("NDsOneRes", dec(NP[1]["fixed"]["1"]["recall"]), n7)
    o.add("NAgRefuse", pct(1 - NP[2]["rule"]["ahr"]["certified_rate"]), n7)
    o.add("NAbRefuse", pct(1 - NP[3]["rule"]["ahr"]["certified_rate"]), n7)
    for k, K_ in (("title", "Loose"), ("title, year, author words", "Strict")):
        x = load(R, "n_confirm/natural_keys.json")["keys"][k]; o.add(f"NKey{K_}Partner", str(x["partners"]), "n_confirm/natural_keys.json"); o.add(f"NKey{K_}Share", pct(x["exact_share"]), "n_confirm/natural_keys.json")
        for a, A in (("ahr", "Ahr"), ("slack", "Slack")):
            assert abs(x[a]["all"] - ND["keys"][k][a]["rho_all"]) < 1e-9; o.add(f"NKey{K_}{A}", dec(ND["keys"][k][a]["got_all"]), "delivered/natural.json")
        o.add(f"NKey{K_}AhrCalls", intc(ND["keys"][k]["ahr"]["calls"]), "delivered/natural.json")
    o.add("NKeyOwnAhrCalls", intc(ND["keys"]["title, year"]["ahr"]["calls"]), "delivered/natural.json")
    o.add("NReps", intc(NP[0]["rule"]["reps"]), n7); o.add("NViolMax", pct(max(p["rule"]["ahr"]["below"] for p in NP), 1), n7); o.add("NUpperMax", pct(max(v["upper"] for v in NJ["H1"].values()), 1), "n_confirm/judgement.json")
    # ---- main table
    T["tab_main"] = []
    share = lambda w: (fa(w, "exact") / (fa(w, "exact") + fa(w, "partners"))).mean()
    def cells(w):
        return " & ".join(f"{dec(rv(w, ARM[w], a, 'decidable').mean())} & {dec(rv(w, ARM[w], a, 'all').mean())} & {dec(rv(w, ARM[w], a, 'overall').mean())} & "
                          f"{pct(rv(w, ARM[w], a, 'below_got').mean(), 1)} & {dec(rv(w, ARM[w], a, 'cost').mean(), 2)}" for a in ("ahr", "slack"))
    for w, lab in names:
        if w == "Nat":
            q = lambda a, k: np.nanmean(col(V["All"], lambda s: s["rule"][a][k])); z_ = lambda k: col(V["All"], lambda s: s["facts"][k])
            T["tab_main"].append(f"\\quad + tautomer key$^*$ & {dec((z_('exact') / (z_('exact') + z_('partners'))).mean(), 2)} & {pct(z_('undecidable_share').mean())} & {dec(col(V['All'], lambda s: s['rule']['_goal']).mean(), 2)} & "
                + " & ".join(f"{dec(q(a, 'decidable'))} & {dec(q(a, 'all'))} & {dec(q(a, 'overall'))} & {pct(q(a, 'below_got'), 1)} & {dec(q(a, 'cost'), 2)}" for a in ("ahr", "slack")) + r" \\")
            tr = [x for x in load(R, "t_confirm", "chemistry.json")["per_seed"] if x["workload"] == "all"]
            for rule, lab_ in (("no_enol", "no new enol$^\\dagger$"), ("hetero", "same sp$^3$ carbons$^\\dagger$"), ("score", "not less stable$^\\dagger$")):
                y = [x["all"] for x in tr if x["rule"] == rule]; h = lambda a, k: np.mean([x["rule"][a][k] for x in y]); u = lambda k: np.array([x["facts"][k] for x in y], float); co = lambda a: np.mean([x["rule"][a]["calls"] / x["facts"]["full_calls"] for x in y])
                T["tab_main"].append(f"\\quad {lab_} & {dec((u('exact') / (u('exact') + u('partners'))).mean(), 2)} & {pct(u('undecidable_share').mean())} & {dec(np.mean([x['rule']['_goal'] for x in y]), 2)} & "
                    + " & ".join(f"{dec(h(a, 'got_decidable'))} & {dec(h(a, 'got_all'))} & {dec(h(a, 'got_overall'))} & {pct(h(a, 'below_got'), 1)} & {dec(co(a), 2)}" for a in ("ahr", "slack")) + r" \\")
            T["tab_main"].append(r"\midrule")
        T["tab_main"].append(f"{lab} & {dec(share(w), 2)} & {pct(fa(w, 'undecidable_share').mean())} & {dec(col(W[w], lambda s: s[ARM[w]]['_goal']).mean(), 2)} & {cells(w)}" + r" \\")
    # ---- sixth review round: what the locked verdicts become under delivered recall, and the runs it asked for
    d_ = "delivered/*.json"; gap = lambda w, q: rv(w, "n100", "ahr", q) - rv(w, "n100", "slack", q)
    for d in "AB":
        v = gap(d, "decidable"); o.add(f"DGapDec{d}", dec(v.mean()), d_); o.add(f"DGapDec{d}Ci", rng(ci(v), 3, dec), d_)
        v = ck(d, "e2e_select", "final_residual_recall") - ck(d, "slack_e2e", "final_residual_recall"); o.add(f"DPlanTwo{d}", dec(v.mean()), d_)
    v = m("pi80", "ahr", "final_residual_recall") - m("pi80", "slack", "final_residual_recall"); o.add("DPlanFive", dec(v.mean()), d_)
    o.add("DNatural", dec(NP[0]["rule"]["ahr"]["all"] - NP[0]["rule"]["slack"]["all"]), d_)
    for a, A in (("ahr", "Ahr"), ("slack", "Slack")):
        o.add(f"NDa{A}Rho", dec(NP[0]["rule"][a]["rho_all"]), n7); o.add(f"NDa{A}Low", pct(NP[0]["rule"][a]["below_got"], 0 if a == "slack" else 1), "delivered/natural.json")
        o.add(f"NDa{A}Found", f"{ND['rule'][a]['found_all']:.1f}", "delivered/natural.json")
    nd_more = ND["rule"]["ahr"]["found_all"] - ND["rule"]["slack"]["found_all"]; o.add("NDaMoreOne", f"{nd_more:.1f}", "delivered/natural.json")
    o.add("RAllCheapAll", dec(cheap("overall").mean()), r_); o.add("RAllCheapDec", dec(cheap("decidable").mean()), r_); o.add("RAllCheapDecMiss", pct(1 - cheap("decidable").mean(), 1), r_); o.add("RAllCheapViol", pct(cheap("below_got").mean(), 1), r_)
    o.add("RAllZeroUpper", pct(1 - .05 ** (1 / (200 * len(W["All"]))), 1), "binomial"); assert rv("All", "rule", "ahr", "below").sum() == 0
    o.add("RAllZeroSamples", intc(200 * len(W["All"])), r_)
    mn = {x["pair"]: x for x in load(R, "delivered/more_natural.json")["per_seed"]}; y = mn["DBLP-ACM"]["year"]
    o.add("YearNotFirst", str(y["not_first"]), "delivered/more_natural.json"); o.add("YearAhr", dec(y["ahr"]["got_all"]), "delivered/more_natural.json"); o.add("YearSlack", dec(y["slack"]["got_all"]), "delivered/more_natural.json"); o.add("YearSlackLow", pct(y["slack"]["below_got"]), "delivered/more_natural.json")
    rp = lambda a: (NP[0]["rule"][a]["all"] - NP[0]["rule"][a]["rho_all"]) / (1 - NP[0]["rule"][a]["rho_all"])
    o.add("RepDaAhr", dec(rp("ahr"), 2), d_); o.add("RepDaSlack", dec(rp("slack"), 2), d_); o.add("RepDaShare", dec(100 / mn["DBLP-ACM"]["supg"]["partners"], 2), d_)
    ms, mf = load(R, "delivered/more_statements.json")["per_seed"], load(R, "delivered/more_full.json")["per_seed"]
    big = [("Chemistry, all", [x["all"] for x in mf])] + [(lab, [x[k] for x in ms]) for k, lab in (("natural", "Statements, all"), ("pi80", "\\quad 1{,}000 + 4{,}000"), ("pi90", "\\quad 1{,}000 + 9{,}000"))] + [(k.replace("-", "--"), [v["supg"] | ({"budgets": v["budgets"]} if "budgets" in v else {})]) for k, v in mn.items()]
    T["tab_supg_more"] = []
    for (lab, v), N in zip(big, ("All", "Nat", "Eighty", "Ninety", "Da", "Ds", "Ag", "Ab")):
        g = lambda a, q: np.mean([x[a][q] for x in v])
        T["tab_supg_more"].append(f"{lab} & {intc(np.mean([x['supg_partners'] for x in v]))} & " + " & ".join(f"{dec(g(a, 'recall'))} & {pct(g(a, 'below'))} & {intc(g(a, 'calls'))}" for a in ("ahr", "supg_rank", "supg_rank_public")) + f" & {intc(np.mean([x['scan'] for x in v]))}" + r" \\")
        for a, A in (("ahr", "Ahr"), ("supg_rank", "Supg"), ("supg_rank_public", "Public")):
            o.add(f"X{N}{A}", dec(g(a, "recall")), d_); o.add(f"X{N}{A}Calls", intc(g(a, "calls")), d_); o.add(f"X{N}{A}Below", pct(g(a, "below")), d_)
        o.add(f"X{N}PublicRatio", f"{np.mean([x['supg_rank_public']['calls'] for x in v]) / np.mean([x['ahr']['calls'] for x in v]):.2f}", d_)
        o.add(f"X{N}N", intc(np.mean([x["n"] for x in v])), d_)
        o.add(f"X{N}Partners", intc(np.mean([x["supg_partners"] for x in v])), d_)
        o.add(f"X{N}Ratio", f"{g('supg_rank', 'calls') / g('ahr', 'calls'):.2f}", d_)
    T["tab_supg_budget"], T["tab_supg_budget_more"] = [], []
    for (lab, v), N in zip(big, ("All", "Nat", "Eighty", "Ninety", "Da", "Ds", "Ag", "Ab")):
        if N == "Ninety" or "budgets" not in v[0]:      # the two rows of 1,000 statements share the residual
            continue
        cell = lambda b, q: np.mean([x["budgets"][b]["supg_rank"][q] for x in v]); base = np.mean([x["ahr"]["calls"] for x in v])
        for name, bs in (("tab_supg_budget", ("0.0625", "0.125", "0.25")), ("tab_supg_budget_more", ("0.5", "2.0", "4.0"))):
            T[name].append(("1{,}000 statements" if N == "Eighty" else lab) + " & " + " & ".join(f"{dec(cell(b, 'recall'))} & {pct(cell(b, 'below'))} & {cell(b, 'calls') / base:.2f}" for b in bs) + r" \\")
        for b, B in (("0.0625", "Sixteenth"), ("0.125", "Eighth"), ("0.25", "Quarter")):
            o.add(f"XB{N}{B}Rec", dec(cell(b, "recall")), d_); o.add(f"XB{N}{B}Low", pct(cell(b, "below")), d_); o.add(f"XB{N}{B}LowOne", pct(cell(b, "below"), 1), d_); o.add(f"XB{N}{B}Ratio", f"{cell(b, 'calls') / base:.2f}", d_)
        if N in ("All", "Nat", "Eighty", "Da", "Ds"):
            g = lambda a, q: np.mean([x[a][q] for x in v]); y = lambda a: f"{dec(g(a, 'recall'))} & {pct(g(a, 'below'))} & {g(a, 'calls') / base:.2f}"
            T.setdefault("tab_supg_short", []).append(("1{,}000 statements" if N == "Eighty" else lab) + f" & {dec(g('ahr', 'recall'))} & {pct(g('ahr', 'below'))} & {y('supg_rank')} & {dec(cell('0.125', 'recall'))} & {pct(cell('0.125', 'below'))} & {cell('0.125', 'calls') / base:.2f} & @@{N}@@" + r" \\")
        o.add(f"XB{N}HalfBelow", pct(cell("0.5", "below")), d_)
        pub = lambda b, q: np.mean([x["budgets"][b]["supg_rank_public"][q] for x in v])
        for b, B in (("0.125", "Eighth"), ("0.5", "Half"), ("2.0", "Two"), ("4.0", "Four")):
            o.add(f"XB{N}Pub{B}", f"{pub(b, 'calls') / base:.2f}", d_); o.add(f"XB{N}Pub{B}Rec", dec(pub(b, "recall")), d_)
        o.add(f"XB{N}HalfRatio", f"{cell('0.5', 'calls') / base:.2f}", d_)
    for b in load(R, "delivered/bounds.json")["per_seed"]:
        N = {"DBLP-ACM": "Da", "Amazon-Google": "Ag", "Abt-Buy": "Ab", "Statements, all": "Nat", "1,000 statements": "St"}[b["pair"]]; o.add(f"Bound{N}Neg", str(b["low"]["negative"]), "delivered/bounds.json"); o.add(f"Bound{N}Zero", str(b["low"]["zero"]), "delivered/bounds.json"); o.add(f"Bound{N}Low", str(sum(b["low"].values())), "delivered/bounds.json")
    s6 = mn["DBLP-ACM"]["small"]["60"]; o.add("SmallDaSixtyRes", dec(s6["slack"]["got_all"]), "delivered/more_natural.json"); o.add("SmallDaSixtyCalls", intc(s6["slack"]["calls"]), "delivered/more_natural.json")
    o.add("SmallDaSixtyAhrRes", dec(s6["ahr"]["got_all"]), "delivered/more_natural.json"); o.add("SmallDaSixtyAhrCalls", intc(s6["ahr"]["calls"]), "delivered/more_natural.json"); o.add("SmallDaSixtyAhrWrong", pct(s6["ahr"]["below_rho"], 1), "delivered/more_natural.json")
    sm = mn["DBLP-ACM"]["small"]["30"]["slack"]; o.add("SmallDaRes", dec(sm["got_all"]), "delivered/more_natural.json"); o.add("SmallDaCalls", intc(sm["calls"]), "delivered/more_natural.json")
    kc = load(R, "delivered/k.json")["per_seed"]
    for n_, N in ((100, "One"), (150, "OneHalf"), (200, "Two")):
        o.add(f"KB{N}Calls", intc(np.mean([x["curve"][f"B_rank21_60/{n_}"]["slack_e2e"]["total_calls"] for x in kc])), "delivered/k.json")
        o.add(f"KBAhr{N}", dec(np.mean([x["curve"][f"B_rank21_60/{n_}"]["e2e_select"]["received_residual_recall"] for x in kc])), "delivered/k.json"); o.add(f"KBAhr{N}Calls", intc(np.mean([x["curve"][f"B_rank21_60/{n_}"]["e2e_select"]["total_calls"] for x in kc])), "delivered/k.json")
        o.add(f"KA{N}", dec(np.mean([x["curve"][f"A_top20/{n_}"]["slack_e2e"]["received_residual_recall"] for x in kc])), "delivered/k.json")
        o.add(f"KB{N}", dec(np.mean([x["curve"][f"B_rank21_60/{n_}"]["slack_e2e"]["received_residual_recall"] for x in kc])), "delivered/k.json")
    er = load(R, "delivered/errors.json")["per_seed"]; T["tab_errors"] = []
    for k, lab, N in (("statements", "Statements, all", "St"), ("A", "Chemistry A", "A"), ("B", "Chemistry B", "B")):
        for i, E in enumerate(("Zero", "Tiny", "One", "Five")):
            g = lambda q: np.mean([x["rows"][i][q] for x in er[k] if x["rows"][i][q] is not None])
            high = lambda x: sum(c for k_, c in x.items() if int(k_) in (0, 50)) / sum(x.values())
            assert N == "St" or E != "Five" or all(high(x["rows"][i]["limits"]) == 1 for x in er[k])   # "in every sample", Section 5.7
            T["tab_errors"].append(f"{lab if not i else ''} & {pct(er[k][0]['rows'][i]['error'], 1)} & {pct(g('certified_rate'))} & {dec(g('recall'))} & {pct(g('below'), 1)} & {pct(g('wrong_links'), 1)} & {pct(np.mean([high(x['rows'][i]['limits']) for x in er[k]]))} & {pct(g('no_limit'))} & {intc(g('calls'))}" + r" \\")
            o.add(f"Er{N}{E}High", pct(np.mean([high(x["rows"][i]["limits"]) for x in er[k]])), "delivered/errors.json"); o.add(f"Er{N}{E}NoLimit", pct(g("no_limit")), "delivered/errors.json"); o.add(f"Er{N}{E}CallRatio", f"{g('calls') / np.mean([x['rows'][0]['calls'] for x in er[k]]):.1f}", "delivered/errors.json")
            for q, Q, f in (("certified_rate", "Cert", pct), ("recall", "Rec", dec), ("below", "Low", pct), ("wrong_links", "Wrong", lambda x: pct(x, 1))):
                o.add(f"Er{N}{E}{Q}", f(g(q)), "delivered/errors.json")
    raised(R, o, T); plausible(R, o, T); similar = choices(R, o, T)
    T['tab_supg_short'] = [x.replace('@@' + N + '@@', ' & '.join(similar[N])) for x, N in zip(T['tab_supg_short'], ('All', 'Nat', 'Eighty', 'Da', 'Ds'))]
    o.add("NDaTenShare", pct(NP[0]["rule"]["ahr"]["limits"]["10"] / NP[0]["rule"]["reps"]), n7)
    # rows of the key table that follow the engine's rule
    kr = load(R, "key_baselines/key_rules.json")["methods"]; g2 = lambda n, q: np.mean([v[q] for v in kr[n].values()])
    for n, N, at in (("connectivity_loose_verified", "ConnLoose", "+ connectivity key, all links verified"), ("tautomer_loose_verified", "TautLoose", "+ tautomer key, all links verified")):
        for q, Q, f in (("recall", "Rec", dec), ("tautomer_recall", "Tau", dec), ("wrong_links", "Wrong", lambda x: f"{x:.1f}"), ("calls", "Calls", intc)):
            o.add(f"Key{N}{Q}", f(g2(n, q)), "key_baselines/key_rules.json")
        i = next(i for i, x in enumerate(T["tab_keys"]) if x.startswith(at))
        T["tab_keys"].insert(i, f"{at.replace('all links verified', 'its links verified')} & {dec(g2(n, 'recall'))} & {dec(g2(n, 'tautomer_recall'))} & {g2(n, 'wrong_links'):.1f} & {intc(g2(n, 'calls'))} & --" + r" \\")
    r16.stored(R, o, T, load, dec, pct, intc, W, ARM, rv, fa)
    if Path(R, 's_confirm/judgement.json').exists():
        r16.exp10(R, o, T, load, dec, pct, intc, rng)
        i = next(i for i, x in enumerate(T["tab_main"]) if "no new enol" in x); T["tab_main"][i:i] = T["row_skeleton"]; T["tab_natural"] += T["row_model"]
    if Path(R, 'u_confirm/judgement.json').exists():
        r20.add_all(R, o, T, load, dec, pct, intc, rv, sp)
    if Path(R, 'v_confirm/judgement.json').exists():
        r23.add_all(R, o, T, load, dec, pct, intc); r24.add_all(R, o, T, load, dec, pct, intc); r25.add_all(R, o, T, load, dec, pct, intc); r26.add_all(R, o, T, load, dec, pct, intc); r27.add_all(R, o, T, load, dec, pct, intc); r28.add_all(R, o, T, load, dec, pct, intc); r31.add_all(R, o, T, load, dec, pct, intc); r32.add_all(R, o, T, load, dec, pct, intc); r37.add_all(R, o, T, load, dec, pct, intc); r38.add_all(R, o, T, load, dec, pct, intc); e19.add_all(R, o, T, load, dec, pct, intc); e20.add_all(R, o, T, load, dec, pct, intc); e21.add_all(R, o, T, load, dec, pct, intc); e22.add_all(R, o, T, load, dec, pct, intc); r48.add_all(R, o, T, load, dec, pct, intc)
    o.fig = W, ARM
    return o, st, ch


def figures(st, ch, out, loss=None):
    import matplotlib
    matplotlib.use("pdf")
    import matplotlib.pyplot as plt
    import matplotlib.font_manager as fm
    for _f in sorted((Path(__file__).resolve().parents[1] / "fonts").glob("GenBkBas*.ttf")):
        fm.fontManager.addfont(str(_f))
    plt.rcParams.update({"font.family": "Gentium Book Basic", "font.size": 10, "mathtext.fontset": "custom", "mathtext.rm": "Gentium Book Basic", "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
    BL, OR, GR = "#2f5d8a", "#d9734e", "#777777"
    W, ARM = st
    rows = [(w, q, lab) for w, lab in (("A", "Chemistry A"), ("B", "Chemistry B"), ("All", "Chemistry, all"), ("Nat", "Statements, all"),
                                       ("Eighty", "1,000 + 4,000 exact"), ("Ninety", "1,000 + 9,000 exact")) for q in ("decidable", "undecidable")]
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.75), sharey=True)
    for a, q, title in ((ax[0], "decidable", "Partner can be singled out"), (ax[1], "undecidable", "Not shown to be identifiable")):
        for name, c, mk, lab, dy in (("ahr", BL, "o", "AHR-Join (residual target)", .12), ("slack", OR, "s", "overall target", -.12)):
            v = [np.array([s[ARM[w]][name][q] for s in W[w] if s[ARM[w]][name][q] is not None], float) for w, qq, _ in rows if qq == q]
            a.errorbar([x.mean() for x in v], np.arange(len(v))[::-1] + dy, xerr=[x.std(ddof=1) for x in v], color=c, marker=mk, ms=4.8, lw=0, elinewidth=1.1, capsize=2, label=lab)
        share = [np.mean([s["facts"]["undecidable_share"] for s in W[w]]) for w, qq, _ in rows if qq == q]
        a.set_yticks(np.arange(6)[::-1], [lab for _, qq, lab in rows if qq == q]); a.set_title(title, fontsize=9.5); a.set_xlabel("Delivered residual recall")
        a.axvline(.95, color=GR, lw=.9, ls="--"); a.grid(axis="y", color="#e6e6e6", lw=.6); a.set_axisbelow(True)
        a.set_xlim(*((.9, 1.018) if q == "decidable" else (.18, 1.13))); a.set_xticks([.9, .92, .94, .96, .98, 1.0] if q == "decidable" else [.2, .4, .6, .8, 1.0])
        for y, x in zip(np.arange(6)[::-1], share):
            x = x if q == "undecidable" else 1 - x
            a.text(a.get_xlim()[1], y, f"{100 * x:.0f}%", fontsize=8, color=GR, va="center", ha="right")
    fig.tight_layout(rect=(0, 0, 1, .93)); h, lab = ax[0].get_legend_handles_labels()
    fig.legend(h, lab, frameon=False, loc="upper center", ncols=2, fontsize=8.6); fig.savefig(out / "contract_gap.pdf", metadata={"CreationDate": None}); plt.close(fig)
    if loss:
        r25.figure(loss, out, plt, BL, OR, GR); r31.figure(loss, out, plt, BL, OR, GR); e21.figure(loss, out, plt, BL, OR, GR)
    fig, a = plt.subplots(figsize=(4.6, 2.5))
    for w, c, mk, lab in (("Nat", OR, "s", "Statements (17,100 partners)"), ("A", BL, "o", "Chemistry A (570)"), ("B", "#6aa784", "^", "Chemistry B (330)")):
        n = sorted(W[w][0]["sweep"], key=int); v = np.array([[s["sweep"][k]["ahr"]["cost"] for s in W[w]] for k in n], float)
        a.errorbar([int(k) for k in n], v.mean(1), yerr=v.std(1, ddof=1), color=c, marker=mk, ms=4.5, lw=1.5, capsize=2, label=lab)
    a.axhline(1, color=GR, lw=.9, ls="--"); a.text(800, 1.01, "scan every block", color=GR, fontsize=8, va="bottom", ha="right")
    a.set_xscale("log"); a.set_xticks([60, 100, 200, 400, 800], ["60", "100", "200", "400", "800"]); a.minorticks_off(); a.set_ylim(0, 1.12)
    a.set_xlabel("Calibration size n (sampled partners)"); a.set_ylabel("Oracle calls, relative"); a.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout(); fig.savefig(out / "calibration_size.pdf", metadata={"CreationDate": None})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, required=True); ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--figures", type=Path)
    a = ap.parse_args()
    o, st, ch = build(a.results); o.write(a.out)
    if a.figures:
        a.figures.mkdir(parents=True, exist_ok=True); figures(o.fig, ch, a.figures, o if getattr(o, 'points', None) else None)
    print(f"{len(o.rows)} macros, {len(o.tabs)} tables")


if __name__ == "__main__":
    main()
