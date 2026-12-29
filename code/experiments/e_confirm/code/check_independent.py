"""Counts experiment 22 again without any code of the project: plain loops over the candidate pairs of run_e_confirm.py prepare.

    python check_independent.py --work DIR --results procedure.json --output independent_check.json

One run: search random queries in all ways until 30 partners are found; choose; sample the other queries until the size of the contract is reached; find the cut with an exact binomial test; ask every pair above it in order, each query up to its partner.
"""
import argparse, json, math, random
from pathlib import Path
from statistics import mean, stdev

import numpy as np

TASKS = (("Movies", "free"), ("DBLP-Scholar", "free"), ("Amazon-Google", "rare")); NEAR, PILOT = .95, 30


def tolerated(n):
    """largest number c of sampled partners below the cut with P(Bin(n, .05) <= c) <= .05"""
    total, c = 0., -1
    for k in range(n + 1):
        total += math.exp(math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1) + k * math.log(.05) + (n - k) * math.log(.95))
        if total > .05:
            return c
        c = k


def one(P, W, ways, count, rng):
    order = list(range(W)); rng.shuffle(order); found, asked, n, held = 0, 0, 0, dict.fromkeys(ways, 0); pilot = set()
    for r in order:
        pilot.add(r)
        for x in P["all"].get(r, ()):
            asked += 1
            if x["partner"]:
                found += 1
                for w in ways:
                    held[w] += w in x["ways"]
                break
        if found == PILOT:
            break
    top = max(held.values()); way = min((w for w in ways if held[w] >= NEAR * top), key=count.get); lists = P[way]; rest = [r for r in range(W) if r not in pilot]
    partner = {r: next((v for v, hit in lists.get(r, ()) if hit), None) for r in rest}; N = sum(v is not None for v in partner.values()); order = rest[:]; rng.shuffle(order); need, got, sample, values = None, 0, [], []
    for r in order:
        sample.append(r)
        if partner[r] is not None:
            got += 1; values.append(partner[r])
            if got == 100:
                need = max(100, math.ceil(len(rest) * 99 / (len(sample) - 1) / 40))
        if need and got >= need:
            break
    seen = set(sample); level = -math.inf
    if need and got >= need and need < N:
        level = sorted(values)[tolerated(need)]
    else:
        seen = set()                                                                    # complete search
    right = asks = 0
    for r in rest:
        for v, hit in lists.get(r, ()):
            if r not in seen and v < level:
                break                                                                   # the values fall along the list of a query
            asks += 1
            if hit:
                right += 1; break
    return asked, asks, right / N, way


def main():
    ap = argparse.ArgumentParser(); [ap.add_argument(f"--{t}", type=Path, required=True) for t in ("work", "results", "output")]; ap.add_argument("--runs", type=int, default=100); a = ap.parse_args(); rows = {(r["pair"], r["key"]): r for r in json.loads(a.results.read_text())["rows"] if r["part"] == "all"}; out = []
    for t, (pair, key) in enumerate(TASKS):
        Z = np.load(a.work / f"{pair}_{key}.npz"); W = int(Z["W"]); fields = "fields" in Z.files; ways = ["learned"] + [f"{s} {x}" for s in (("title", "fields") if fields else ("title",)) for x in (.4, .5, .6)]; col = {k: Z[k].tolist() for k in Z.files if k not in ("W", "every")}; P = {w: {} for w in ways}; P["all"] = {}
        for i, r in enumerate(col["query"]):
            score = {w: (col["trigram"][i], col["learned"][i]) if w == "learned" else (col[w.split()[0]][i],) * 2 for w in ways if (col["in learned"][i] if w == "learned" else col[w.split()[0]][i] >= float(w.split()[1]))}; P["all"].setdefault(r, []).append({"partner": col["partner"][i], "ways": set(score), "by": (-col["fields" if fields else "title"][i], -col["learned"][i], i)})
            for w, s in score.items():
                P[w].setdefault(r, []).append((-s[0], -s[1], i, col["partner"][i]))
        for q in P["all"].values():
            q.sort(key=lambda x: x["by"])
        count = {w: sum(map(len, P[w].values())) for w in ways}
        for w in ways:
            P[w] = {r: [(-x[0] / math.sqrt(j) - 1e-12 * j, x[3]) for j, x in enumerate(sorted(L), 1)] for r, L in P[w].items()}
        rng = random.Random(9000 + t); R = [one(P, W, ways, count, rng) for _ in range(a.runs)]; se = lambda i: stdev(x[i] for x in R) / math.sqrt(len(R)); s = rows[pair, key]
        out.append({"pair": pair, "key": key, "runs": len(R), "pilot": mean(x[0] for x in R), "pilot, standard error": se(0), "pilot, program": s["pilot"]["questions"], "one cut": mean(x[1] for x in R), "one cut, standard error": se(1), "one cut, program": s["questions"]["one cut"], "short": sum(x[2] < .95 for x in R), "candidates equal": all(count[w] == s["ways"][w]["candidates"] for w in ways)}); print(out[-1], flush=True)
    a.output.write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
