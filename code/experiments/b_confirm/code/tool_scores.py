#!/usr/bin/env python3
"""Splink와 Dedupe로 쌍의 점수를 구한다. 도구만 설치한 가상환경에서 run_b_confirm.py가 부른다.

  python -I tool_scores.py in.npz out.npz

입력에는 학습 쌍의 라벨만 있다. RDKit 유사도(pair_sim)는 도구 안에서 계산한 값과 대조할 때만 쓴다(G4).
설정의 근거는 ../PLAN_KO.md 3절, 계획서에 없어서 정한 것은 README_KO.md.
"""
import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"  # 여러 시드를 동시에 실행하므로 한 실행은 한 코어만 쓴다

import json  # noqa: E402
import logging  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402
from importlib.metadata import version  # noqa: E402

import numpy as np  # noqa: E402

BINS = (.9, .8, .7, .6, .5, .4, .3, .2)
SEED = 1
U_PAIRS = 1e7
DEDUPE_MAX = 5000
TANIMOTO = "(bit_count(fp_l & fp_r)::DOUBLE / bit_count(fp_l | fp_r))"


def text(v):
    return [str(x) if x else None for x in v]


def requests(z):
    for k in z.files:
        if k.startswith("train_"):
            tag = k[len("train_"):]
            yield tag.replace("_", "|"), z[k], z["label_" + tag], z["score_" + tag]


# ---------------------------------------------------------------- Splink
class Splink:
    def __init__(self, z, q, li):
        import duckdb
        import pyarrow as pa
        import splink.comparison_level_library as cll
        import splink.comparison_library as cl
        from splink import DuckDBAPI, SettingsCreator, block_on
        self.pa, self.q, self.li = pa, q, li
        self.con = duckdb.connect()
        self.con.execute("SET threads=1")
        for side, name in (("L", "a_left"), ("R", "b_right")):
            n = len(z[side + "_target"])
            self.con.register("raw", pa.table({
                "unique_id": np.arange(n), **{c: pa.array(text(z[f"{side}_{c}"]), pa.string())
                                              for c in ("target", "inchikey", "connectivity", "smiles", "fp")}}))
            self.con.execute(f"create table {name} as select * exclude (fp), fp::BIT as fp from raw")
        self.table("pairs", {"i": np.arange(len(q)), "l": li, "r": q})
        api = DuckDBAPI(self.con)
        self.inputs = [api.register(n, dataset_display_name=n) for n in ("a_left", "b_right")]
        level = cll.CustomLevel
        self.settings = SettingsCreator(
            link_type="link_only", blocking_rules_to_generate_predictions=[block_on("target")],
            retain_matching_columns=False, retain_intermediate_calculation_columns=False,
            comparisons=[
                cl.CustomComparison(output_column_name="inchikey", comparison_levels=[
                    cll.NullLevel("inchikey"), cll.ExactMatchLevel("inchikey"),
                    level("connectivity_l = connectivity_r", "same connectivity"), cll.ElseLevel()]),
                cl.CustomComparison(output_column_name="smiles", comparison_levels=[
                    cll.NullLevel("smiles"), cll.ExactMatchLevel("smiles"),
                    cll.JaroWinklerLevel("smiles", .9), cll.ElseLevel()]),
                cl.CustomComparison(output_column_name="fp", comparison_levels=[
                    cll.NullLevel("fp"), *[level(f"{TANIMOTO} >= {b}", f"tanimoto {b}") for b in BINS],
                    cll.ElseLevel()])])
        base = self.linker(self.settings)
        base.training.estimate_u_using_random_sampling(max_pairs=U_PAIRS, seed=SEED)
        self.base = base.misc.save_model_to_json()  # m을 배우기 전의 모형. 학습마다 여기서 새로 시작한다

    def linker(self, settings):
        from splink import Linker
        return Linker(self.inputs, settings, log_level=None)

    def table(self, name, cols):
        self.con.register("raw", self.pa.table(cols))
        self.con.execute(f"create or replace table {name} as select * from raw")

    def similarity(self):
        r = self.con.execute(
            f"select i, coalesce({TANIMOTO}, 0) from (select i, a.fp as fp_l, b.fp as fp_r from pairs "
            "join a_left a on a.unique_id = l join b_right b on b.unique_id = r) order by i").fetchnumpy()
        return np.asarray(list(r.values())[1], float)

    def fit_labels(self, train, lab):
        """문서의 estimate_m_from_pairwise_labels. 이 함수는 짝만 받는다."""
        t = train[lab]
        self.table("labels", {"source_dataset_l": ["a_left"] * len(t), "unique_id_l": self.li[t],
                              "source_dataset_r": ["b_right"] * len(t), "unique_id_r": self.q[t]})
        lk = self.linker(self.base)
        lk.training.estimate_m_from_pairwise_labels("labels")
        return lk

    def fit_em(self):
        lk = self.linker(self.base)
        lk.training.estimate_parameters_using_expectation_maximisation("l.target = r.target")
        return lk

    def untrained(self, lk):
        return [f"{c.output_column_name}:{v.label_for_charts}" for c in lk._settings_obj.comparisons
                for v in c.comparison_levels if not v._is_trained]

    def score(self, lk):
        """모든 쌍의 match weight. 확률은 1에 가까우면 값이 뭉개지므로 쓰지 않는다. 점수가 없으면 nan."""
        d = lk.inference.predict()
        r = self.con.execute(f"select i, match_weight from pairs join {d.physical_name} d on "
                             "d.unique_id_l = l and d.unique_id_r = r").fetchnumpy()
        d.drop_table_from_database_and_remove_from_cache()
        out = np.full(len(self.q), np.nan)
        out[r["i"]] = r["match_weight"]
        return out


# ---------------------------------------------------------------- Dedupe
def bits(a, b):
    return (a & b).bit_count() / (a | b).bit_count()


class Dedupe:
    def __init__(self, z, q, li):
        import dedupe
        from dedupe import variables as v
        self.api, self.v, self.q, self.li = dedupe, v, q, li
        self.rec = {}
        for side in "LR":
            c = {k: text(z[f"{side}_{k}"]) for k in ("inchikey", "connectivity", "smiles", "fp")}
            c["fp"] = [int(x, 2) if x else None for x in c["fp"]]
            self.rec[side] = [dict(zip(c, row)) for row in zip(*c.values())]

    def pair(self, i):
        return self.rec["L"][self.li[i]], self.rec["R"][self.q[i]]

    def similarity(self):
        from dedupe.datamodel import DataModel
        m = DataModel([self.v.Exact("inchikey"), self.v.Custom("fp", bits)])
        out = [m.distances([self.pair(i) for i in part])[:, 1] for part in np.array_split(np.arange(len(self.q)), 50)]
        return np.concatenate(out).astype(float)

    def fit(self, train, lab, seed):
        rng = np.random.default_rng([SEED, seed])
        pos, neg = train[lab], train[~lab]
        neg = rng.permutation(neg)[:max(0, DEDUPE_MAX - len(pos))]
        m = self.api.RecordLink([
            self.v.Exact("inchikey", has_missing=True), self.v.Exact("connectivity", has_missing=True),
            self.v.String("smiles", has_missing=True), self.v.Custom("fp", bits, has_missing=True)], num_cores=1)
        m.mark_pairs({"match": [self.pair(i) for i in pos], "distinct": [self.pair(i) for i in neg]})
        # train()의 분류기 학습 부분과 같다. 나머지는 블록 규칙을 배우는 부분인데 후보 쌍을 직접 주므로 쓰지 않는다
        examples, y = self.api.api.flatten_training(m.training_pairs)
        m.classifier.set_params(n_jobs=1)  # 결과는 같고 코어 하나만 쓴다
        m.classifier.fit(m.data_model.distances(examples), y)
        return m, len(y)

    def score(self, m, idx):
        s = m.score(((int(self.li[i]), self.rec["L"][self.li[i]]), (int(self.q[i]), self.rec["R"][self.q[i]]))
                    for i in idx)
        n = len(self.rec["L"])
        have = s["pairs"][:, 1].astype(np.int64) * n + s["pairs"][:, 0]
        o = np.argsort(have)
        want = self.q[idx].astype(np.int64) * n + self.li[idx]
        at = np.minimum(np.searchsorted(have[o], want), len(o) - 1)
        out = np.array(s["score"], float)[o][at]
        missing = have[o][at] != want  # 도구는 확률이 0인 쌍을 돌려주지 않는다
        out[missing] = 0.0
        return out, int(missing.sum())


def main(src, dst):
    warnings.filterwarnings("ignore")
    logging.disable(logging.CRITICAL)
    z = np.load(src, allow_pickle=False)
    q, li, ref = z["pair_q"], z["pair_l"], z["pair_sim"]
    out, info = {}, {}

    t0 = time.time()
    s = Splink(z, q, li)
    setup = time.time() - t0
    err = float(np.abs(s.similarity() - ref).max())
    fits, untrained = [], {}
    for tag, train, lab, idx in requests(z):
        t = time.time()
        lk = s.fit_labels(train, lab)
        fits.append(time.time() - t)
        untrained.setdefault(tag.split("|")[1], set()).update(s.untrained(lk))
        out["splink|" + tag] = s.score(lk)[idx]
    info["splink"] = dict(max_similarity_error=err, setup_seconds=setup, max_fit_seconds=max(fits),
                          total_seconds=time.time() - t0, untrained_levels={k: sorted(v) for k, v in untrained.items()})
    t1 = time.time()
    lk = s.fit_em()  # 라벨을 쓰지 않으므로 한 번만 배운다
    fit, em = time.time() - t1, s.score(lk)
    for tag, _, _, idx in requests(z):
        out["splink_em|" + tag] = em[idx]
    info["splink_em"] = dict(max_similarity_error=err, max_fit_seconds=fit, total_seconds=time.time() - t1,
                             untrained_levels=sorted(s.untrained(lk)))

    t0 = time.time()
    d = Dedupe(z, q, li)
    err = float(np.abs(d.similarity() - ref).max())
    fits, zero, most = [], 0, 0
    for k, (tag, train, lab, idx) in enumerate(requests(z)):
        t = time.time()
        m, n = d.fit(train, lab, k)
        fits.append(time.time() - t)
        most = max(most, n)
        out["dedupe|" + tag], miss = d.score(m, idx)
        zero += miss
    info["dedupe"] = dict(max_similarity_error=err, max_fit_seconds=max(fits), total_seconds=time.time() - t0,
                          max_training_pairs=most, zero_probability_pairs=zero)
    info["versions"] = {k: version(k) for k in ("splink", "duckdb", "dedupe", "affinegap", "scikit-learn", "numpy")}
    np.savez(dst, info=np.array(json.dumps(info)), **out)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
