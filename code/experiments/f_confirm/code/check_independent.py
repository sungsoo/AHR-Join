"""Independent check of experiment 21. Written from the text of the paper; imports nothing of this project.

    python check_independent.py SOURCE PAIRS.npz OUTPUT.json          SOURCE: imdb.csv, dbpedia.csv, gt.csv as downloaded; PAIRS: pairs_fields.npz. About two minutes

The similarity by fields of all stored pairs and, for 150 random queries, of all left records is computed again from the downloaded files; then one cut with other random samples and a literal loop.
"""
import collections, json, math, re, sys, unicodedata
import numpy as np
from scipy import stats

D, P, OUT = sys.argv[1:4]
def table(f):
    rows = open(f"{D}/{f}", encoding="utf-8").read().split("\n"); return [r.split("|") for r in rows[1:] if r]
drop = lambda s: re.sub(r"\([^)]*\)", " ", s); words = lambda s: re.findall("[a-z0-9]+", unicodedata.normalize("NFKD", drop(s)).encode("ascii", "ignore").decode().lower())
left = [(words(r[1]), words(r[2]) + words(r[3])) for r in table("dbpedia.csv")]; right = [(words(r[1]), words(r[2]) + words(r[3])) for r in table("imdb.csv")]; gold = {int(a): int(b) for a, b in table("gt.csv")}
grams = lambda w: collections.Counter(f" {t} "[i:i + 3] for t in w for i in range(len(t)))          # trigrams within words, with one blank on each side; counted, not only present
L, R = [], []
for field in (0, 1):
    a, b = [grams(r[field]) for r in left], [grams(r[field]) for r in right]; df = collections.Counter(t for x in a + b for t in x); n = len(a) + len(b); idf = {t: math.log((1 + n) / (1 + k)) + 1 for t, k in df.items()}
    for out, x in ((L, a), (R, b)):
        w = [{t: k * idf[t] for t, k in v.items()} for v in x]; norm = [math.sqrt(sum(v * v for v in u.values())) or 1. for u in w]; out.append([{t: v / m for t, v in u.items()} for u, m in zip(w, norm)])
def sim(q, l):
    best = 0.
    for f in (0, 1):
        x, y = R[f][q], L[f][l]; x, y = (x, y) if len(x) < len(y) else (y, x); best = max(best, sum(v * y[t] for t, v in x.items() if t in y))
    return best
def one_cut(lists, runs, rng):
    place = [next((i for i, (_, yes) in enumerate(x) if yes), None) for x in lists]; N = sum(p is not None for p in place); scan = sum(len(x) if p is None else p + 1 for x, p in zip(lists, place)); lower = lambda s, n: stats.beta.ppf(.05, s, n - s + 1) if s else 0.; out = []; allowed = {}
    for _ in range(runs):
        hits, visited, size = 0, [], 100
        for q in rng.permutation(len(lists)):
            visited.append(q)
            if place[q] is not None:
                hits += 1
                if hits == 100: size = max(100, math.ceil(len(lists) * 99 / (len(visited) - 1) / 40))
                if hits >= size: break
        if size not in allowed:
            c = 0
            while lower(size - c - 1, size) >= .95: c += 1
            allowed[size] = c
        level = sorted(lists[q][place[q]][0] for q in visited if place[q] is not None)[allowed[size]]; seen = set(visited); calls = sum(len(lists[q]) if place[q] is None else place[q] + 1 for q in visited); found = hits
        for q, x in enumerate(lists):
            if q not in seen:
                for v, yes in x:
                    if v < level: break
                    calls += 1
                    if yes: found += 1; break
        out.append((found / N, calls))
    r = np.array(out); return {"partners": N, "scan": scan, "runs": runs, "short": float((r[:, 0] < .95).mean()), "questions": float(r[:, 1].mean()), "standard error": float(r[:, 1].std() / math.sqrt(runs))}
Z = np.load(P); res, n0, lf, sv = Z["residual"].tolist(), Z["n0"].tolist(), Z["left"].tolist(), Z["similarity"].tolist(); lists, at, big, stored = [], 0, 0., {}
for q, k in zip(res, n0):
    rows = []
    for j in range(at, at + k):
        s = sim(q, lf[j]); big = max(big, abs(s - sv[j]))
        if s >= .5: rows.append((-round(s, 12), lf[j], gold.get(q) == lf[j]))
    stored[q] = k; rows.sort(); lists.append([(-s / math.sqrt(i + 1), yes) for i, (s, _, yes) in enumerate(rows)]); at += k
rng = np.random.default_rng(78); some = rng.choice(res, 150, replace=False).tolist(); full = sum(sum(sim(q, l) >= .4 for l in range(len(left))) == stored[q] for q in some); hard = [q for q in res if q in gold]
long = lambda q, side: {w for w in side[q][0] + side[q][1] if len(w) >= 3} - {"the", "and"}
out = {"residual partners": len(hard), "that share a word of three letters": sum(bool(long(q, right) & long(gold[q], left)) for q in hard), "largest difference of a similarity": big, "queries searched completely": len(some), "with the same number of candidates": full, "by fields, floor .5": one_cut(lists, 4000, np.random.default_rng(80))}
json.dump(out, open(OUT, "w"), indent=1); print(json.dumps(out, indent=1))
