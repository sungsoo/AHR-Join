"""Independent check of experiment 20. Written from the text of the paper; imports nothing of this project.

    python check_independent.py SOURCE PAIRS.npz OUTPUT.json          SOURCE: imdb.csv, dbpedia.csv, gt.csv as downloaded; PAIRS: pairs_movies.npz (which pairs the learned score keeps, and that score). About a minute

Free links, partners, word and trigram similarities, floors, scans and one cut are computed again from the downloaded files, with other random samples and a literal loop.
"""
import collections, json, math, re, sys, unicodedata
import numpy as np
from scipy import stats

D, P, OUT = sys.argv[1:4]
def table(f):
    rows = open(f"{D}/{f}", encoding="utf-8").read().split("\n"); return [r.split("|") for r in rows[1:] if r]
drop = lambda s: re.sub(r"\([^)]*\)", " ", s); words = lambda s: re.findall("[a-z0-9]+", unicodedata.normalize("NFKD", drop(s)).encode("ascii", "ignore").decode().lower())
left = [(words(r[1]), words(r[2]) , words(r[3]), words(r[2].split(",")[0]) or (words(r[3].split(",")[0]) if not r[2].strip() else [])) for r in table("dbpedia.csv")]; right = [(words(r[1]), words(r[2]), words(r[3]), words(r[2].split(",")[0]) or (words(r[3].split(",")[0]) if not r[2].strip() else [])) for r in table("imdb.csv")]
gold = {}
for a, b in table("gt.csv"):
    gold[int(a)] = int(b)
# free keys: title, title without spaces, set of title words without function words, first three of these words and the surname
stop = set("a an and as at by for from in is its of on or the to using via with".split())
def keys(r):
    t = r[0]; c = [w for w in t if w not in stop]; g = "".join(t); yield " ".join(t) if len(t) > 1 else None; yield g if len(g) >= 12 else None; yield frozenset(c) if len(c) > 1 else None; yield (c[0], c[1], c[2], r[3][-1]) if len(c) > 2 and r[3] else None
index = [collections.defaultdict(list) for _ in range(4)]
for i, r in enumerate(left):
    for d, k in zip(index, keys(r)):
        if k is not None: d[k].append(i)
link = [next((d[k][0] for d, k in zip(index, keys(r)) if k is not None and len(d.get(k, ())) == 1), None) for r in right]; residual = [i for i, l in enumerate(link) if l is None]; ok = sum(l is not None and gold.get(i) == l for i, l in enumerate(link)); hard = [i for i in residual if i in gold]
bag = lambda r: set(r[0] + r[1] + r[2]); grams = lambda w: {f" {t} "[i:i + 3] for t in w for i in range(len(t))}
def vectors(L):
    df = collections.Counter(t for x in L for t in x); n = len(L); idf = lambda t: math.log((1 + n) / (1 + df.get(t, 0))) + 1; return idf, lambda x: math.sqrt(sum(idf(t) ** 2 for t in x)) or 1.
WL, WR = [bag(r) for r in left], [bag(r) for r in right]; GL, GR = [grams(x) for x in WL], [grams(x) for x in WR]; iw, nw = vectors(WL); ig, ng = vectors(GL); NW, NG = [nw(x) for x in WL], [ng(x) for x in GL]
cosw = lambda i, l: sum(iw(t) ** 2 for t in WR[i] & WL[l]) / nw(WR[i]) / NW[l]; cosg = lambda i, l: sum(ig(t) ** 2 for t in GR[i] & GL[l]) / ng(GR[i]) / NG[l]
share = {"words": np.mean([cosw(i, gold[i]) < .1 for i in hard]), "trigrams": np.mean([cosg(i, gold[i]) < .1 for i in hard]), "no common word": np.mean([not WR[i] & WL[gold[i]] for i in hard]), "no common trigram": np.mean([not GR[i] & GL[gold[i]] for i in hard])}
Z = np.load(P); assert list(Z["residual"]) == residual; lists, at, big = [], 0, 0.
for q, k in zip(residual, Z["n0"]):
    m = ng(GR[q]); rows = []
    for j in range(at, at + k):
        l = int(Z["left"][j]); t = sum(ig(x) ** 2 for x in GR[q] & GL[l]) / m / NG[l]; big = max(big, abs(t - Z["trigram"][j])); rows.append((-round(t, 12), -Z["similarity"][j], j, gold.get(q) == l))
    rows.sort(); lists.append([(-t / math.sqrt(i + 1), yes) for i, (t, _, _, yes) in enumerate(rows)]); at += k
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
out = {"free links": len(right) - len(residual), "right": ok, "residual partners": len(hard), "share below the floor": {k: float(v) for k, v in share.items()} | {"learned": 1 - sum(any(y for _, y in x) for x in lists) / len(hard)}, "largest difference of a similarity": big, "two scores": one_cut(lists, 1000, np.random.default_rng(77))}
json.dump(out, open(OUT, "w"), indent=1); print(json.dumps(out, indent=1))
