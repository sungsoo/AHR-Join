"""Round 48: the whole list instead of a choice, the cost of the choice, and other label budgets for the published methods with two scores. Called by make_ins_numbers after ins_numbers_exp22; reads only result files."""
from __future__ import annotations

import math

from ins_numbers_exp22 import F_, NAMES, floor_

W_, B_, K_, E_, U_ = (f"e_confirm/{x}.json" for x in ("whole_list", "budgets", "independent_whole_list", "engine_whole_list", "turns"))
CASE = dict(zip(("movies", "scholar_free", "scholar_first", "scholar_further", "google_first", "google_further", "acm_first", "abt_first", "abt_further"), NAMES.values()))


def links_needed(errors, rate=.05, level=.05):
    """Smallest sample of links in which at most `errors` wrong ones show an error rate below `rate` (exact binomial test)."""
    n = errors + 1
    while sum(math.comb(n, i) * rate ** i * (1 - rate) ** (n - i) for i in range(errors + 1)) > level: n += 1
    return n


def add_all(R, o, T, load, dec, pct, intc):
    n_ = [links_needed(k) for k in range(4)]; assert n_[0] == math.ceil(math.log(.05) / math.log(.95)); o.add("LinksNone", str(n_[0]), "exact binomial test, computed here"); o.add("LinksSome", "{}, {} or {}".format(*n_[1:]), "exact binomial test, computed here")
    d = load(R, W_); A = {(r["pair"], r["key"]): r for r in d["rows"]}; P = {(r["pair"], r["key"]): r for r in load(R, F_)["rows"] if r["part"] == "all"}; assert list(A) and set(A) == set(NAMES) == set(P) and d["runs"] == 2000
    old = {a: b for a, b, _ in o.rows}; r2 = lambda x: dec(float(x), 2); up = lambda x: pct.up(x).replace(r"\%", ""); mv = ("Movies", "free"); eight = [k for k in NAMES if k != mv]; ds = [k for k in NAMES if k[0] == "DBLP-Scholar"];
    MEAN, ALL, OWN, BEST = "mean share of all residual partners", "below .95 of all residual partners", "below .95 of its own set", "below .95 of the best way"
    two, pi, st, four, five = ({k: A[k][v] for k in NAMES} for v in ("two scores", "pilot", "strict pilot", "whole list .4", "whole list .5"))
    span = lambda v: f"{up(min(v))}\\% to {up(max(v))}\\%"; add = lambda n, v, s=W_: o.add(n, v, s)
    # ---- what each version returns of all hard partners
    for X, v in (("Two", two), ("Pilot", pi), ("Strict", st), ("Four", four), ("Five", five)):
        add(f"Wl{X}Mean", floor_(min(v[k][MEAN] for k in eight))); add(f"Wl{X}Short", span([v[k][ALL] for k in eight])); add(f"Wl{X}Worst", pct.up(max(v[k][ALL] for k in eight))); add(f"Wl{X}Own", pct.up(max(v[k][OWN] for k in NAMES), 1)); add(f"Wl{X}Mv", pct(v[mv][MEAN])); add(f"Wl{X}MvAsk", intc(v[mv]["questions"])); add(f"Wl{X}MvBack", intc(v[mv]["partners returned"])); add(f"Wl{X}DsAsk", intc(v["DBLP-Scholar", "free"]["questions"])); add(f"Wl{X}DsBack", intc(v["DBLP-Scholar", "free"]["partners returned"]))
    assert all(v[mv][ALL] == 1 for v in (two, pi, st, four, five)); add("WlPilotBest", span([pi[k][BEST] for k in NAMES]))
    for X, v in (("Four", four), ("Five", five)):
        add(f"Wl{X}MvPart", intc(v[mv]["partners it holds"])); add(f"Wl{X}MvHeld", pct(v[mv]["partners it holds"] / A[mv]["residual partners, all"])); add(f"Wl{X}Held", floor_(min(v[k]["partners it holds"] / A[k]["residual partners, all"] for k in eight)))
        c = [v[k]["questions"] / pi[k]["questions"] for k in NAMES]; add(f"Wl{X}Times", f"{r2(min(c))} to {r2(max(c))}"); c = [v[k]["questions"] / two[k]["questions"] for k in NAMES]; add(f"Wl{X}TimesTwo", f"{r2(min(c))} to {r2(max(c))}"); c = [v[k]["questions"] / v[k]["complete search"] for k in NAMES]; add(f"Wl{X}Full", f"{pct(min(c)).replace(chr(92) + '%', '')}\\% to {pct(max(c))}")
    H = {(r["pair"], r["key"]): r for r in load(R, "e_confirm/hindsight.json")["rows"]}; TURN = "rankings in turn, floor .5"; assert set(H) == set(NAMES) and all(H[k][n][x] == v[k][x] for n, v in ((TURN, five), ("pilot", pi)) for k in NAMES for x in ("questions", "partners returned"))
    c = [five[k]["questions"] / H[k][TURN]["cheapest search"]["questions"] for k in NAMES]; add("WlHind", f"{r2(min(c))} to {r2(max(c))}", "e_confirm/hindsight.json"); g = dict(zip(NAMES, c)); assert g[mv] < 1 and all(g[k] > 1 for k in eight); add("HsEight", f"{r2(min(g[k] for k in eight))} to {r2(max(c))}", "e_confirm/hindsight.json")
    b = {k: H[k][TURN]["cheapest search"] for k in NAMES}; f = lambda s: [b[k]["floor"] for k in NAMES if b[k]["score"] == s]; to = lambda v: r2(v[0]) if min(v) == max(v) else f"{r2(min(v))} to {r2(max(v))}"; add("HsFloors", to([x["floor"] for x in b.values()]), "e_confirm/hindsight.json"); n = lambda s: ("no", "one task", "two tasks", "three tasks", "four tasks", "five tasks", "six tasks")[len(f(s))]
    assert {x["score"] for x in b.values()} == {"trigram", "title", "jaccard", "fields"} and all(k[0] == "Amazon-Google" for k in NAMES if b[k]["score"] == "title") and b[mv]["score"] == "fields" and len(f("fields")) == len(f("jaccard")) == 1
    add("HsWhat", f"trigrams with floor {to(f('trigram'))} on {n('trigram')}, names with {to(f('title'))} on {n('title')}, Jaccard with {to(f('jaccard'))} on one and, on movies, the similarity by field with {to(f('fields'))}", "e_confirm/hindsight.json"); c = [pi[k]["questions"] / H[k]["pilot"]["cheapest search"]["questions"] for k in NAMES]; add("WlHindPilot", f"{r2(min(c))} to {r2(max(c))}", "e_confirm/hindsight.json")
    q_ = {k: [(s, *map(float, z.split(","))) for s, v in H[k]["all searches: floor, partners, questions"].items() for z in v.split()] for k in NAMES}; low_ = {(k, s): min(x[1:] for x in q_[k] if x[0] == s) for k in NAMES for s in {x[0] for x in q_[k]}}; w_ = {}
    for k in NAMES:                                                              # the cheapest search that finds as many partners as one cut with two scores
        w_[k] = min((z, s, t, n) for s, t, n, z in q_[k] if n >= two[k]["partners returned"]); assert all(n >= two[k]["partners returned"] or z > w_[k][0] for (j, s), (t, n, z) in low_.items() if j == k)
    c = {k: two[k]["questions"] / w_[k][0] for k in NAMES}; assert min(c.values()) > 1 and max(c, key=c.get) == mv and w_[mv][1] == "title"; h_ = "e_confirm/hindsight.json, e_confirm/whole_list.json"; add("HsTwo", f"{r2(min(c.values()))} to {r2(max(c.values()))}", h_); add("HsTwoMvFloor", r2(w_[mv][2]), h_); add("HsTwoMvPart", intc(w_[mv][3]), h_); add("HsTwoMvAsk", intc(w_[mv][0]), h_)
    fx = {}                                                                      # one score and one floor for all tasks, against rankings in turn
    for k in NAMES:
        for s, t, n, z in q_[k]: fx.setdefault((s, t), {})[k] = (n / five[k]["partners returned"], z / five[k]["questions"])
    fx = {x: v for x, v in fx.items() if len(v) == len(NAMES)}; from_ = {s: min(t for x, t in fx if x == s) for s in {x[0] for x in fx}}; own_ = [s for s in {x[1] for x in low_} if "order" not in s]; c = {x: sum(a >= 1 and b < 1 for a, b in v.values()) for x, v in fx.items()}; m = max(c.values()); add("HsFixMost", ("no", "one", "two", "three", "four", "five")[m], h_)
    # floors below the lowest one searched: in the order of the score itself a full check never asks less when the floor falls, so its questions are at least those of the lowest floor
    def possible(s, t): return sum((k, s) in low_ and (low_[k, s][2] < five[k]["questions"] if t < low_[k, s][0] - 1e-9 else any(y[0] == s and abs(y[1] - t) < 1e-9 and y[2] >= five[k]["partners returned"] and y[3] < five[k]["questions"] for y in q_[k])) for k in NAMES)
    assert all(possible(s, i / 1000) <= m for s in own_ for i in (*range(1, 10), *range(10, 1001, 10))) and all(possible("learned, order of the trigrams", i / 100) <= m for i in range(1, 101))
    # with a floor chosen for each task: on how many tasks does a score find as many partners as rankings in turn for fewer questions
    do = {s: [k for k in NAMES if any(y == s and n >= five[k]["partners returned"] and z < five[k]["questions"] for y, t, n, z in q_[k])] for s in {x[1] for x in low_}}; w8 = ("no", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine")
    assert not any(mv in v for v in do.values()) and do["trigram"] == do["title"] == list(eight) and not do["learned"] and not do["neural"] and len(do["jaccard"]) == len(do["fields"]) == len(do["learned, order of the trigrams"]) == 1
    for X, s in (("Tri", "trigram"), ("Words", "tfidf"), ("One", "jaccard")): add(f"HsDo{X}", w8[len(do[s])], h_)
    # ... and no floor below the lowest one searched could change this (the learned score is open below .01, as the text says)
    assert all(k in do[s] or s == "learned" or low_[k, s][1] >= five[k]["partners returned"] or low_[k, s][2] >= five[k]["questions"] for (k, s) in low_ if "order" not in s)
    for X, s in (("Tri", "trigram"), ("Fields", "fields")): add(f"HsMv{X}", intc(min(z for y, t, n, z in q_[mv] if y == s and n >= five[mv]["partners returned"])), h_)
    x = min(y for y in c if c[y] == m); assert x[0] == "trigram"; v = [fx[x][k] for k in eight]; add("HsFixFloor", r2(x[1]), h_); add("HsFixPart", f"{r2(min(a for a, _ in v))} to {r2(max(a for a, _ in v))}", h_); add("HsFixAsk", f"{r2(min(b for _, b in v))} to {r2(max(b for _, b in v))}", h_); add("HsFixMvPart", r2(fx[x][mv][0]), h_); v = [next(y[2] for y in q_[k] if y[0] == x[0] and abs(y[1] - x[1]) < 1e-9) / A[k]["residual partners, all"] for k in eight if k[0] in ("Amazon-Google", "Abt-Buy")]; assert len(v) == 4 and max(v) < .95; add("HsFixProd", f"{pct(min(v))} to {pct(max(v))}", h_); add("HsFixMvAsk", r2(fx[x][mv][1]), h_)
    c = {k: min((z, t) for s, t, n, z in q_[k] if s == "trigram" and n >= five[k]["partners returned"]) for k in eight}; assert all(c[k][0] < five[k]["questions"] for k in eight); add("HsTriFloors", f"{r2(min(t for _, t in c.values()))} to {r2(max(t for _, t in c.values()))}", h_)
    # ---- the pairs that one cut through the common order selects
    u = {(r["pair"], r["key"]): r["floors"] for r in load(R, U_)["rows"]}; assert set(u) == set(NAMES); f5, f4 = ({k: u[k][t] for k in NAMES} for t in ("0.5", "0.4"))
    for v, w in ((f5, five), (f4, four)):
        assert all(v[k]["partners"] == w[k]["partners it holds"] and v[k]["rankings"] == w[k]["lists"] and (v[k]["ratio, largest"] or 0) <= v[k]["rankings"] for k in NAMES)
    assert f5[mv]["one suffices"] == 0 and all(f5[k]["one suffices"] > .6 for k in eight); short = lambda x: r2(x)
    add("TuMean", f"{r2(min(f5[k]['ratio, mean'] for k in eight))} to {r2(max(f5[k]['ratio, mean'] for k in eight))}", U_); add("TuWorst", dec.up(max(f5[k]["ratio, largest"] for k in eight), 2), U_); add("TuWorstFour", dec.up(max(f4[k]["ratio, largest"] for k in NAMES), 2), U_); add("TuMeanFour", f"{r2(min(f4[k]['ratio, mean'] for k in NAMES))} to {r2(max(f4[k]['ratio, mean'] for k in NAMES))}", U_)
    add("TuMvLack", f"{math.floor(100 * (1 - max(x['partners'] for x in f5[mv]['own cut'].values()) / f5[mv]['partners']))}\\%", U_); add("TuFourMv", pct(f4[mv]["one suffices"]), U_)
    most = {k: max(f5[k]["own cut"].values(), key=lambda x: (x["partners"], -x["pairs"])) for k in NAMES}; c = [f5[k]["common"] / most[k]["pairs"] for k in NAMES]; add("TuMost", f"{r2(min(c))} to {r2(max(c))}", U_); add("TuTitle", dec.up(max(f5[k]["common"] / f5[k]["own cut"]["title"]["pairs"] for k in NAMES), 2), U_)
    T["tab_turns"] = []
    for k, n in NAMES.items():
        x = f5[k]; o_ = x["own cut"]; cell = lambda s: f"{intc(o_[s]['partners'])} & {intc(o_[s]['pairs'])}" if s in o_ else "-- & --"
        T["tab_turns"].append(f"{n} & {x['rankings']} & {intc(x['partners'])} & {intc(x['common'])} & {math.floor(100 * x['one suffices'] + 1e-9)} & " + (f"{r2(x['ratio, mean'])} & {dec.up(x['ratio, largest'], 2)}" if x["ratio, mean"] else "-- & --") + f" & {cell('two scores')} & {cell('title')} & {cell('fields')}" + r" \\")
    own = [v[k]["partners returned"] / (v[k]["partners it holds"]) for v in (two, four, five) for k in [mv, *ds]]; add("WlOwnMean", pct(min(own)) if pct(min(own)) == pct(max(own)) else f"{pct(min(own))} to {pct(max(own))}")
    for n, x in (('Five', .05), ('Ten', .1), ('Twenty', .2)):
        add(f"WlPass{n}", r2((1 - x) ** 30 + 30 * x * (1 - x) ** 29))
    # ---- Proposition 3 where its probability is neither near 0 nor near 1
    z = [r["rows"][n] for r in load(R, "z_confirm/methods.json")["rows"] if r.get("rows") for n in ("exact test, overall, own", "exact test, overall, triple")]; mid = [abs(r["threshold_low"] - r["predicted_low"]) for r in z if .05 <= r["predicted_low"] <= .95]; assert str(len(z)) == old["ZComparisons"]
    add("ZfMid", str(len(mid)), "z_confirm/methods.json"); add("ZfSure", str(len(z) - len(mid)), "z_confirm/methods.json"); add("ZfMidMean", dec(sum(mid) / len(mid)), "z_confirm/methods.json")
    # ---- hypotheses that follow from the propositions of the paper: they check programs, not predictions about data (all supported but H1 of plan 16)
    check = "5.2 6.4 7.1 10.4 11.3 12.5 14.5 16.1 17.3 18.3 19.1 20.1 21.3 22.1 13.1 14.1 15.1 20.8 6.2".split(); assert not load(R, "q_confirm/judgement.json")["H1"]["supported"]
    add("HypCheck", str(len(check)), "*/plan.toml"); add("HypOpen", str(int(old["HypAll"]) - len(check)), "*/plan.toml"); assert old["HypFailedDelivered"] == "seventeen"; add("HypOpenFailed", "sixteen", "*/judgement.json")
    # ---- what the cut saves, by every way of counting
    big = [mv, *ds]; q = {k: P[k]["questions"] for k in NAMES}; assert sorted(NAMES, key=lambda k: -P[k]["residual queries"])[:4] == sorted(big, key=lambda k: -P[k]["residual queries"])
    cut = {k: 1 - q[k]["one cut"] / q[k]["complete search"] for k in NAMES}; both = {k: 1 - q[k]["pilot and one cut"] / q[k]["pilot and complete search"] for k in NAMES}; plain = {k: 1 - q[k]["pilot and one cut"] * P[k]["runs"] / sum(n * P[k]["ways"][w]["complete search"] for w, n in P[k]["chosen"].items()) for k in NAMES}; pc = lambda v: f"{pct(min(v))} to {pct(max(v))}"
    add("SvCut", pc([cut[k] for k in big]), F_); add("SvBothAll", pc(list(both.values())), F_); add("SvPlain", pc([plain[k] for k in big if plain[k] > 0]), F_); worse = [k for k in big if plain[k] <= 0]; assert worse == [("DBLP-Scholar", "rare")]; add("SvPlainMore", pct(-plain[worse[0]]), F_); small = [k for k in NAMES if k not in big]; assert [k for k in small if plain[k] <= 0] == [("DBLP-ACM", "name")]; add("SvPlainAcm", pct(-plain[("DBLP-ACM", "name")]), F_); fresh = {(r["pair"], r["key"]): 1 - r["questions"]["pilot and one cut"] * r["runs"] / sum(n * r["ways"][w]["complete search"] for w, n in r["chosen"].items()) for r in load(R, F_)["rows"] if r["part"] == "fresh"}; assert set(fresh) == set(NAMES) and {k for k in NAMES if fresh[k] < 0} == {("DBLP-Scholar", "rare"), ("DBLP-ACM", "name"), ("DBLP-Scholar", "free"), ("Amazon-Google", "rare")}; add("SvFreshDear", "four", F_); add("SvPlainSmall", pc([plain[k] for k in small if plain[k] > 0]), F_); assert pc([both[k] for k in big]) == old["EnSave"]
    fr = {(r["pair"], r["key"]): 1 - r["questions"]["pilot and one cut"] / r["questions"]["pilot and complete search"] for r in load(R, F_)["rows"] if r["part"] == "fresh"}; assert set(fr) == set(NAMES)
    add("SvFresh", pc([fr[k] for k in big]), F_); add("SvFreshAll", pc(list(fr.values())), F_)
    back = [P[k]["returned against best way"] for k in NAMES]; add("SvBack", f"{floor_(min(back))} to {pct(max(back))}", F_)
    # ---- a full check of titles at .6
    for X, k in (("Ds", ("DBLP-Scholar", "free")), ("Fi", ("DBLP-Scholar", "name")), ("Fu", ("DBLP-Scholar", "rare")), ("Mv", mv)):
        t = P[k]["ways"]["title 0.6"]; add(f"Sx{X}Ask", intc(t["complete search"]), F_); add(f"Sx{X}Part", intc(t["partners"]), F_)
    assert all(P[k]["ways"]["title 0.6"]["complete search"] < five[k]["questions"] for k in ds)
    # ---- a full check of titles at .5 against rankings in turn
    t5 = {k: P[k]["ways"]["title 0.5"] for k in NAMES}; cheap = [k for k in NAMES if t5[k]["complete search"] < five[k]["questions"]]; assert len(cheap) == 7 and ds[2] in cheap and [k for k in cheap if t5[k]["partners"] > five[k]["partners returned"]] == [ds[2]] and ds[2][1] == "rare"
    add("TtCheaper", "seven", F_); add("TtFuPart", intc(t5[ds[2]]["partners"]), F_); add("TtFuAsk", intc(t5[ds[2]]["complete search"]), F_); add("TtFuTurns", intc(five[ds[2]]["partners returned"])); add("TtFuTurnsAsk", intc(five[ds[2]]["questions"]))
    # ---- mean recall of the published methods with an overall target behind the strongest key of the two pairs of publications, five scores, both methods
    z = [r["rows"][m]["recall"] for r in load(R, "z_confirm/methods.json")["rows"] if r.get("rows") and r["score"] != "perfect" and (r["workload"], r["key"]) in (("DBLP-ACM", "name"), ("DBLP-Scholar", "rare")) for m in ("SUPG, similarity, public code, overall, own", "BARGAIN, overall, own")]; assert len(z) == 20
    add("StrongRec", f"{pct(min(z))} to {pct(max(z))}", "z_confirm/methods.json")
    for v in (lambda k: q[k]["pilot and one cut"], lambda k: two[k]["questions"]):
        assert [k[1] for k in ds if P[k]["ways"]["title 0.6"]["complete search"] < v(k)] == ["free", "rare"]
    p = [P[k]["ways"]["title 0.6"]["partners"] / P[k]["residual partners, all"] for k in NAMES if k[0] in ("Amazon-Google", "Abt-Buy")]; add("SxProd", pc(p), F_); add("SxMv", pct(P[mv]["ways"]["title 0.6"]["partners"] / P[mv]["residual partners, all"]), F_)
    # ---- checks: a second program and complete runs of the engine
    i = load(R, K_); assert all(x["partners"] == x["partners, program"] and abs(x["questions"] - x["questions, program"]) < 3 * x["standard error"] and x["short"] <= .05 for x in i); add("WlIndep", intc(i[0]["runs"]), K_)
    e = load(R, E_); assert len(e) == 9 and all(x["match"] for x in e); add("WlEngine", str(len(e)), E_)
    # ---- label budgets, two scores
    b = load(R, B_); rows = {r["case"]: r for r in b["rows"]}; fac = b["factors"]; ratio = {}
    T["tab_two_labels"] = []
    for c_, n in CASE.items():
        r = rows[c_]; cells = []
        for m in ("BARGAIN-U", "SUPG"):
            g = {f: r["rows"][f"{m}, residual, x{f:g}"] for f in fac}; h = {f: r["rows"][f"{m}, overall, x{f:g}"] for f in fac}; f_ = min(fac, key=lambda f: g[f]["calls"]); ratio[c_, m] = g[f_]["calls"] / r["one cut"]["calls"]
            cells += [(lambda v: v[0] if v[0] == v[1] else f"{v[0]}--{v[1]}")((up(min(x['low'] for x in h.values())), up(max(x['low'] for x in h.values())))), up(max(x["low"] for x in g.values())), r2(g[1]["calls"] / r["one cut"]["calls"]), r2(ratio[c_, m]), f"{f_:g}"]
        T["tab_two_labels"].append(f"{n} & " + " & ".join(cells) + r" \\")
    add("BuBest", f"{dec(math.floor(100 * min(ratio.values())) / 100, 2)} to {r2(max(ratio.values()))}", B_); assert min(ratio.values()) > 1; add("BuFactors", f"{fac[0]:g} to {fac[-1]:g}".replace("0.5", "half"), B_)
    add("BuShort", pct.up(max(rows[c_]["rows"][f"{m}, residual, x{f:g}"]["low"] for c_ in CASE for m in ("BARGAIN-U", "SUPG") for f in fac), 1), B_)
    for X, c_ in (("Ds", "scholar_free"), ("Mv", "movies")):
        v = [rows[c_]["rows"][f"{m}, overall, x{f:g}"]["low"] for m in ("BARGAIN-U", "SUPG") for f in fac]; add(f"Bu{X}Over", span(v), B_)
    # ---- mean recall of the published methods for Table 1 is added in ins_numbers_exp20; the table of all nine tasks follows
    T["tab_nine"], T["tab_lists"] = [], []
    total = {r["workload"]: r for r in load(R, "h_confirm/keys.json")["rows"]}; right = {(r["workload"], r["key"]): r["right"] for r in load(R, "z_confirm/methods.json")["rows"]}; right["DBLP-Scholar", "free"] = sum(s["right"] for s in total["DBLP-Scholar"]["steps"])      # share of ALL queries with a partner that the keys link correctly
    PI = {k: r2(right[k] / total[k[0]]["matchable"]) if k != mv else old["MvPiAll"] for k in NAMES}; assert all(right[k] + A[k]["residual partners, all"] <= total[k[0]]["matchable"] for k in eight)
    for k, n in NAMES.items():
        share = lambda z: r2(z[MEAN]); part = lambda z: f"{share(z)} & {up(z[ALL])} & {intc(z['questions'])}"
        T["tab_nine"].append(f"{n} & {PI[k]} & {intc(A[k]['residual queries'])} & {intc(A[k]['residual partners, all'])} & {part(two[k])} & {part(pi[k])} & {part(five[k])}" + r" \\")
        h = H[k][TURN]["cheapest search"]; T["tab_lists"].append(f"{n} & {part(st[k])} & {up(pi[k][BEST])} & {intc(four[k]['partners it holds'])} & {part(four[k])} & {intc(four[k]['complete search'])} & {intc(five[k]['partners it holds'])} & {intc(five[k]['complete search'])} & {intc(h['questions'])}" + r" \\")
