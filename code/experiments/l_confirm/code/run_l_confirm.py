#!/usr/bin/env python3
"""l_confirm (experiment 18): a language model that errs, once as the verifier and once as the order. Protocol and criteria: ../plan.toml (locked).

    python run_l_confirm.py prepare --data PAIRS --vectors WORK --free WORK17 --profiles P14 --free-profiles P17 --output DIR     the questions of every case (questions_*.npz)
    python run_l_confirm.py ask --data PAIRS --output DIR --server URL --model NAME --case CASE                                    answers of a local model (Ollama); continues where it stopped
    python run_l_confirm.py simulate --output DIR                                                                                 all joins from the stored answers (models.json); needs no model

WORK: the folder that run_y_confirm.py --data writes; WORK17: the one of run_h_confirm.py; P14, P17: their profiles.npz. The answers are stored, so that the last step gives the same numbers everywhere.
"""
from __future__ import annotations

import argparse, hashlib, json, math, sys, time, urllib.request
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1] / f"{e}_confirm/code") for e in "hqzyxvb"]
import run_h_confirm as h  # noqa: E402

q, z, y, x, v = h.q, h.z, h.y, h.x, h.v
CASES = {"scholar": (h.HALF, "free", "learned"), "acm": ("DBLP-ACM", "name", "tfidf"), "abt": ("Abt-Buy", "rare", "tfidf")}
MODELS = ("qwen2.5:7b-instruct", "llama3.1:8b"); SEED, REPS, METHOD_REPS, EASY = 2101, 2000, 200, 1000
FIELDS = {"publication": ("title", "authors", "venue", "year"), "product": ("name", "manufacturer", "price")}
plain = lambda name: name.replace(":", "_").replace("/", "_")


# ---------------------------------------------------------------- questions
def listing(root, vec, case, key, score):
    """left record of every candidate of every residual query, best first, exactly as experiment 14 ranks them; and the similarities"""
    v.Z0 = y.FLOOR.get(score, (.10, .11))[0]; left, right, partners, *_ = v.load(root, case); sc = v.Scorer(left, h.vectors(vec, f"{case}_L", len(left))); vr = h.vectors(vec, f"{case}_R", len(right)); by_key, index = {}, {}; pos = {r[0]: i for i, r in enumerate(left)}; who, sims = [], []
    for i, r in enumerate(left):
        by_key.setdefault(r[1], []).append(i)
        for t in r[2]:
            index.setdefault(t, []).append(i)
    for a in range(0, len(right), v.CHUNK):
        part = right[a:a + v.CHUNK]; s = sc.base(part, vr[a:a + v.CHUNK])[0][score]
        for r, row in zip(part, s):
            if r[1] is not None and len(by_key.get(r[1], ())) == 1:
                continue
            own = {pos[t] for t in partners.get(r[0], ())}; asked, found = [], False
            for j in v.proposals(r[2], index) if key == "rare" else ():
                asked.append(j); found = j in own
                if found:
                    break
            if not found:
                k = np.flatnonzero(row >= v.Z0); k = np.setdiff1d(k, asked) if asked else k; k = k[np.lexsort((k, -row[k]))]; who.append(k); sims.append(row[k])
    return np.concatenate(who).astype(np.int32), np.concatenate(sims)


def prepare(a):
    for i, (tag, (case, key, score)) in enumerate(CASES.items()):
        p = np.load(a.free_profiles if key == "free" else a.profiles); g = lambda f: p[f"{case}|{key}|{f}"]; left, right, partners, *_ = v.load(a.data, case); pos = {r[0]: j for j, r in enumerate(left)}; res = np.flatnonzero(~g("exact")); n0 = p[f"{case}|{key}|{score}|n0"][res]
        sim = np.load((a.free if key == "free" else a.vectors) / f"{case}_{key}_{score}.npy"); who = np.load(a.free / f"{case}_{key}_{score}_left.npy") if key == "free" else None
        if who is None:
            who, again = listing(a.data, a.vectors, case, key, score); assert np.array_equal(sim, again)
        assert len(who) == len(sim) == n0.sum(); query = np.repeat(res, n0); truth = np.array([pos_left in own for pos_left, own in zip(who, ({pos[t] for t in partners.get(right[j][0], ())} for j in query))])
        rank = p[f"{case}|{key}|{score}|rank"][res]; start = np.cumsum(n0) - n0; first = np.full(len(res), -1); at = np.flatnonzero(truth); w = np.searchsorted(start, at, side="right") - 1; first[w[::-1]] = (at - start[w])[::-1]; assert np.array_equal(first, rank)
        hit = h.links(left, right, *h.records(a.data, case))[:, 0] if key == "free" else None                                                                 # easy pairs: right links of the exact stage (title and year elsewhere)
        if hit is None:
            by = {}
            for j, r in enumerate(left):
                by.setdefault(r[1], []).append(j)
            hit = np.array([by[r[1]][0] if r[1] is not None and len(by.get(r[1], ())) == 1 else -1 for r in right])
        ok = np.array([j for j in np.flatnonzero(hit >= 0) if left[hit[j]][0] in partners.get(right[j][0], ())]); pick = np.sort(np.random.default_rng([SEED, i]).permutation(ok)[:EASY])
        np.savez_compressed(a.output / f"questions_{tag}.npz", query=np.r_[query, pick], left=np.r_[who, hit[pick]], similarity=np.r_[sim, np.ones(len(pick))], partner=np.r_[truth, np.ones(len(pick), bool)], easy=np.r_[np.zeros(len(sim), bool), np.ones(len(pick), bool)], residual=res, n0=n0, exact_right=int((g("exact") & g("right")).sum()), exact_wrong=int((g("exact") & ~g("right")).sum()), asked=g("asked")[res], key_calls=int(g("asked")[g("exact")].sum()))
        print(tag, len(sim), "candidate pairs,", int((rank >= 0).sum()), "partners,", len(pick), "easy pairs", flush=True)


# ---------------------------------------------------------------- answers
def text(kind, r):
    got = {f: " ".join(str(r.get(f) or (r.get("title") if f == "name" else "") or "").split()) for f in FIELDS[kind]}; return ", ".join(f"{f}: {t}" for f, t in got.items() if t)


def prompt(kind, a, b):
    return f"Do the following two records refer to the same {kind}? Answer with 'Yes' if they do and 'No' if they do not.\nRecord 1: {text(kind, a)}\nRecord 2: {text(kind, b)}"


def question(server, model, message):
    """probabilities of yes and of no as the first word of the answer"""
    body = {"model": model, "stream": False, "think": False, "logprobs": True, "top_logprobs": 10, "keep_alive": "10m", "options": {"temperature": 0, "num_predict": 1, "num_ctx": 1024, "num_batch": 2048}, "messages": [{"role": "system", "content": "You compare records."}, {"role": "user", "content": message}]}
    r = json.load(urllib.request.urlopen(urllib.request.Request(server + "/api/chat", json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=300)); p = {"yes": 0., "no": 0.}
    for t in r["logprobs"][0]["top_logprobs"]:
        w = t["token"].strip().lower()
        if w in p:
            p[w] += math.exp(t["logprob"])
    return p["yes"], p["no"]


def ask(a):
    case = CASES[a.case][0]; kind = "publication" if case.startswith("DBLP") else "product"; Q = np.load(a.output / f"questions_{a.case}.npz"); left, right, *_ = v.load(a.data, case); A, B = h.records(a.data, case); f = a.output / f"answers_{plain(a.model)}_{a.case}.npz"
    done = np.load(f)["p"] if f.exists() else np.zeros((0, 2)); n = len(Q["query"]); t0 = time.time(); send = lambda i: question(a.server, a.model, prompt(kind, A[left[Q["left"][i]][0]], B[right[Q["query"][i]][0]]))
    with ThreadPoolExecutor(16) as ex:
        while len(done) < n:
            done = np.r_[done, np.array(list(ex.map(send, range(len(done), min(n, len(done) + 2000)))))]; np.savez_compressed(f, p=done); print(a.model, a.case, len(done), "of", n, round(time.time() - t0), "s", flush=True)
    tags = json.load(urllib.request.urlopen(a.server + "/api/tags")); own = next(m for m in tags["models"] if m["name"] == a.model); version = json.load(urllib.request.urlopen(a.server + "/api/version"))["version"]
    (a.output / f"model_{plain(a.model)}.json").write_text(json.dumps({"model": a.model, "digest": own["digest"], "details": own["details"], "ollama": version, "example": prompt(kind, A[left[Q["left"][0]][0]], B[right[Q["query"][0]][0]])}, indent=1))


# ---------------------------------------------------------------- joins
class Residual:
    """what x.Case and q.Orders need, for candidates in the order of a given score (ties: the similarity, then the place in the similarity list)"""

    def __init__(self, Q, score):
        m = ~Q["easy"]; self.n0, self.W = Q["n0"], len(Q["n0"]); start = np.cumsum(self.n0) - self.n0; who = np.repeat(np.arange(self.W), self.n0); sim, truth = Q["similarity"][m], Q["partner"][m]; o = np.lexsort((np.arange(len(sim)), -sim, -score, who)); self.order, self.start, self.who = o, start, who
        self.sim, truth = np.asarray(score, float)[o], truth[o]; place = np.arange(len(o)) - start[who]; at = np.flatnonzero(truth); self.rank = np.full(self.W, -1); self.rank[who[at][::-1]] = place[at][::-1]; self.has = self.rank >= 0; self.N = int(self.has.sum()); self.asked, self.key_calls = Q["asked"], int(Q["key_calls"])
        self.right, self.wrong = int(Q["exact_right"]), int(Q["exact_wrong"]); self.scan = self.asked + np.where(self.has, self.rank + 1, self.n0); self.truth = truth; self.pi = self.right / (self.right + self.N)

    draw = x.Case.draw


def spread(c, base):
    """the mixed order as one number per pair, without ties: score / sqrt(place), then the similarity"""
    j = np.arange(len(c.sim)) - c.start[c.who]; o = np.lexsort((np.arange(len(j)), -base[c.order], -q.order_value(c.sim, j))); w = np.empty(len(o)); w[o] = np.arange(len(o), 0, -1.); return w


class Cut(q.Orders):
    def __init__(self, c, value):
        self.c = c; at = c.start[c.has] + c.rank[c.has]; w = np.full(c.W, -np.inf); w[c.has] = value[at]; j = np.arange(len(value)) - c.start[c.who]; use = j <= np.where(c.has, c.rank, x.NEVER)[c.who]; self.partner, self.q, self.sel = {"mixed": w}, c.who[use], {"mixed": value[use]}


def believed(c, value, yes, rng):
    """one join with one cut in which the answers of the model are the oracle: (recall of true partners, questions, share of wrong links, did it certify?)"""
    first = np.full(c.W, x.NEVER); at = np.flatnonzero(yes); first[c.who[at][::-1]] = (at - c.start[c.who[at]])[::-1]; found = first < c.n0; full = np.where(found, first + 1, c.n0); right = np.zeros(c.W, bool); right[found] = c.truth[c.start[found] + first[found]]
    order = rng.permutation(c.W); seen = np.cumsum(found[order]); M = int(np.searchsorted(seen, 100)) + 1; n = max(100, math.ceil(c.W * 99 / (M - 1) / 40)) if seen[-1] >= 100 else 0
    if not n or n >= seen[-1]:
        get, calls = found, full.sum()
    else:
        drawn = order[:int(np.searchsorted(seen, n)) + 1]; s = drawn[found[drawn]]; vis = np.zeros(c.W, bool); vis[drawn] = True; level = q.cut(value[c.start[s] + first[s]], n); size = np.bincount(c.who[value >= level], minlength=c.W); get = np.where(vis, found, first < size); calls = np.where(vis, full, np.minimum(first + 1, size)).sum()
    return (get & right).sum() / c.N, int(calls) + int(c.asked.sum()) + c.key_calls, (get & ~right).sum() / max(1, get.sum()), n


def told(r):
    a = np.array(r, float); return {"runs": len(a), "low": float((a[:, 0] < q.GOAL).mean()), "recall": float(a[:, 0].mean()), "p05": float(np.percentile(a[:, 0], 5)), "calls": float(a[:, 1].mean())}


def joins(job):
    out, tag = job; Q = dict(np.load(out / f"questions_{tag}.npz")); easy = Q["easy"]; base = Q["similarity"][~easy]; P = {m: np.load(out / f"answers_{plain(m)}_{tag}.npz")["p"] for m in MODELS}; assert all(len(p) == len(easy) for p in P.values()); i = list(CASES).index(tag)
    chance = {m: (p[:, 0] + 1e-12) / (p.sum(1) + 2e-12) for m, p in P.items()}; yes = {m: p[:, 0] > p[:, 1] for m, p in P.items()}; both = np.logical_and(*yes.values()); either = np.logical_or(*yes.values()); hard = Q["partner"] & ~easy; other = ~Q["partner"]
    c0 = Residual(Q, base); value0 = spread(c0, base); O0 = Cut(c0, value0); res = {"case": tag, "workload": CASES[tag], "queries": c0.W, "partners": c0.N, "pi": c0.pi, "pairs": len(base), "scan": int(c0.scan.sum()) + c0.key_calls, "models": {}}
    firstpair = np.zeros(len(easy), bool); firstpair[np.flatnonzero(~easy)[c0.start[c0.has] + c0.rank[c0.has]]] = True                                                                              # one partner per query
    rng = np.random.default_rng([SEED, i, 0]); D = [c0.draw(rng) for _ in range(REPS)]; assert None not in D

    def certified(c, O):
        r = []
        for n, drawn in D:                                                              # the same samples for every order
            s = drawn[c.has[drawn]]; vis = np.zeros(c.W, bool); vis[drawn] = True; r.append(O.deliver("mixed", q.cut(O.partner["mixed"][s], n), vis))
        return told(r)
    res["order: similarity"] = certified(c0, O0); res["budget"] = int(np.mean([c0.scan[d].sum() for _, d in D]))
    for name, ok in (*yes.items(), ("both say yes", both), ("one says yes", either)):
        rng = np.random.default_rng([SEED, i, 1]); r = [believed(c0, value0, ok[~easy][c0.order], rng) for _ in range(REPS)]; a = np.array(r, float)
        res["models"].setdefault(name, {})["verifier"] = told(r) | {"wrong": float(a[:, 2].mean()), "overlooked, hard": float(1 - ok[firstpair].mean()), "overlooked, easy": float(1 - ok[easy].mean()), "false yes": float(ok[other].mean()), "false yes, count": int(ok[other].sum()), "one minus target": .05}
    for m in MODELS:
        c = Residual(Q, chance[m][~easy]); value = spread(c, base); res["models"][m]["order"] = certified(c, Cut(c, value)) | {"scan": int(c.scan.sum()) + c.key_calls}; s1 = int(np.mean([c.scan[d].sum() for _, d in D]))
        rng = np.random.default_rng([SEED, i, 2, MODELS.index(m)])
        for goal, right, extra in (("overall", c.right, c.wrong), ("residual", 0, 0)):
            u = y.Whole(c.n0, c.rank, value / (len(value) + 1.), right, extra); L = len(u.a); r = {"BARGAIN": [], "SUPG": []}; p = chance[m][~easy][c.order]; w = y.Whole(c.n0, c.rank, p, right, extra)
            for _ in range(METHOD_REPS):
                S = np.sort(rng.integers(0, L, s1)); pick = u.o[S]; t = z.threshold(rng.permutation(S[u.full[pick]])) if u.full[pick].any() else None; got, more, lab, fin = u.verify(L if t is None else t + 1, pick); r["BARGAIN"].append((got[c.has].mean(), lab + more + int(c.asked[~fin].sum()) + c.key_calls))
                S, mass = w.sample(s1, rng); pick = w.o[S]; got, more, lab, fin = w.verify(y.supg_count(w.a, w.full[pick], S, mass, z.COEF["official"], q.GOAL, public=True), pick); r["SUPG"].append((got[c.has].mean(), lab + more + int(c.asked[~fin].sum()) + c.key_calls))
            for k, t in r.items():
                b = told(t); res["models"][m][f"{k}, {goal}"] = b | {"overall": (c.right + b["recall"] * c.N) / (c.right + c.N)}
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument("step", choices=("prepare", "ask", "simulate")); ap.add_argument("--output", type=Path, required=True)
    for o in ("data", "vectors", "free", "profiles", "free-profiles"):
        ap.add_argument(f"--{o}", type=Path)
    ap.add_argument("--server", default="http://127.0.0.1:11434"); ap.add_argument("--model", choices=MODELS); ap.add_argument("--case", choices=CASES); a = ap.parse_args(); plan = (HERE.parent / "plan.toml").read_bytes(); d = hashlib.sha256(plan).hexdigest()
    if d != json.loads((HERE.parent / "plan.lock.json").read_text())["sha256"]:
        sys.exit("plan.toml differs from the lock")
    a.output.mkdir(parents=True, exist_ok=True)
    if a.step == "simulate":
        with ProcessPoolExecutor(3) as ex:
            rows = list(ex.map(joins, [(a.output, t) for t in CASES]))
        (a.output / "models.json").write_text(json.dumps({"plan_sha256": d, "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), "rows": rows}, indent=1)); print("saved")
    else:
        {"prepare": prepare, "ask": ask}[a.step](a)


if __name__ == "__main__":
    main()
