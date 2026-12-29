"""Independent check of experiment 19 on DBLP-Scholar behind the free keys (all queries). Written from the text of the paper; imports nothing of this project.

    python check_independent.py FOLDER_OF_DBLP_SCHOLAR FOLDER_OF_PAIRS_FILES OUTPUT.json          (tableA.csv, tableB.csv, train/valid/test.csv; about two minutes)

It takes from pairs_scholar_free.npz only which pairs the learned score keeps and that score. Trigram similarities, partners, scan and one cut are computed again, with other random samples and a literal loop.
"""
import collections, csv, json, math, re, sys, unicodedata
import numpy as np
from scipy import stats

D, P, OUT = sys.argv[1:4]; read = lambda f: list(csv.DictReader(open(f"{D}/{f}.csv", encoding="utf-8"))); A, B = read("tableA"), read("tableB"); Z = np.load(f"{P}/pairs_scholar_free.npz"); partner = collections.defaultdict(set)
for f in ("train", "valid", "test"):
    for r in read(f):
        if r["label"] == "1":
            partner[r["rtable_id"]].add(r["ltable_id"])
words = lambda r: set(re.findall("[a-z0-9]+", unicodedata.normalize("NFKD", " ".join([r["title"] or "", r["authors"] or ""])).encode("ascii", "ignore").decode().lower())); grams = lambda w: {f" {t} "[i:i + 3] for t in w for i in range(len(t))}
GA = [grams(words(r)) for r in A]; df = collections.Counter(g for x in GA for g in x); n = len(A); idf = lambda g: math.log((1 + n) / (1 + df.get(g, 0))) + 1; norm = lambda x: math.sqrt(sum(idf(g) ** 2 for g in x)) or 1.; NA = [norm(x) for x in GA]
lists, at, big = [], 0, 0.
for q, k in zip(Z["residual"], Z["n0"]):
    if k:
        g = grams(words(B[q])); m = norm(g); rows = []
        for j in range(at, at + k):
            l = Z["left"][j]; t = sum(idf(x) ** 2 for x in g & GA[l]) / m / NA[l]; big = max(big, abs(t - Z["trigram"][j])); rows.append((-round(t, 12), -Z["similarity"][j], j, A[l]["id"] in partner.get(B[q]["id"], ())))
        rows.sort(); lists.append([(-t / math.sqrt(i + 1), yes) for i, (t, _, _, yes) in enumerate(rows)]); at += k
    else:
        lists.append([])
place = [next((i for i, (_, yes) in enumerate(x) if yes), None) for x in lists]; have = [i for i, p in enumerate(place) if p is not None]; N = len(have); scan = sum(len(x) if p is None else p + 1 for x, p in zip(lists, place)); rng = np.random.default_rng(99); runs = []
lower = lambda s, n: stats.beta.ppf(.05, s, n - s + 1) if s else 0.
for _ in range(2000):
    order = rng.permutation(len(lists)); hits = 0; visited = []; size = 100
    for q in order:
        visited.append(q)
        if place[q] is not None:
            hits += 1
            if hits == 100:
                size = max(100, math.ceil(len(lists) * 99 / (len(visited) - 1) / 40))
            if hits >= size:
                break
    values = sorted(lists[q][place[q]][0] for q in visited if place[q] is not None); c = 0
    while lower(size - c - 1, size) >= .95:
        c += 1
    level = values[c]; seen = set(visited); calls = sum(len(lists[q]) if place[q] is None else place[q] + 1 for q in visited); found = hits
    for q, x in enumerate(lists):
        if q not in seen:
            for v, yes in x:
                if v < level:
                    break
                calls += 1
                if yes:
                    found += 1; break
    runs.append((found / N, calls))
r = np.array(runs); out = {"partners": N, "scan": scan, "largest difference of a similarity": big, "runs": len(r), "short": float((r[:, 0] < .95).mean()), "questions": float(r[:, 1].mean()), "standard error": float(r[:, 1].std() / math.sqrt(len(r)))}
json.dump(out, open(OUT, "w"), indent=1); print(out)
