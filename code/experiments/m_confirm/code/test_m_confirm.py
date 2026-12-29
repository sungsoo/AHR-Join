"""python -m pytest test_m_confirm.py   small checks of experiment 20 on made-up tables (no data needed)"""
import argparse, csv, json

import numpy as np

import original_bargain as b
import run_m_confirm as m


def write(path, head, rows):
    with open(path, "w", encoding="utf-8") as f:
        f.write("|".join(head) + "\n" + "".join("|".join(r) + "\n" for r in rows))


def made_up(tmp_path):
    src, work = tmp_path / "src", tmp_path / "work"; src.mkdir()
    write(src / "dbpedia.csv", ("id", "title", "actor name", "director name", "year", "genre"), [("0", "The Long Road (1950 film)", "Ann Lee", "Bob Ray", "1950", ""), ("1", "Last Night Train (1959 film)", "Cy Fox", "", "1959", ""), ("2", "Last Night Train (2009 film)", "Di Orr", "", "2009", "")])
    write(src / "imdb.csv", ("id", "title", "starring", "writer", "editor"), [("0", "The Long Road", "Lee, Ann (I)", "Ray, Bob", ""), ("1", "Last Night Train", "Cy Fox", "", ""), ("2", "", "Orr, Di", "", "")]); write(src / "gt.csv", ("D1", "D2"), [("0", "0"), ("1", "1"), ("2", "2")]); m.convert(argparse.Namespace(source=src, work=work)); return work


def test_parentheses_and_years_leave_the_tables(tmp_path):
    work = made_up(tmp_path); a, b_ = (list(csv.DictReader(open(work / f"table{t}.csv", encoding="utf-8"))) for t in "AB")
    assert a[0] == {"id": "0", "title": "The Long Road", "authors": "Ann Lee, Bob Ray"} and b_[0]["authors"] == "Lee, Ann, Ray, Bob" and b_[2]["title"] == ""


def test_an_ambiguous_title_and_an_empty_title_stay_in_the_residual(tmp_path):
    work = made_up(tmp_path); (left, right), raw = m.tables(work); link = m.h.links(left, right, *raw)
    assert link[0, 0] == 0 and link[1, 0] == 1 and link[2, 0] == -1      # the title of query 1 is shared by two records; its first words with the surname are not


def test_partners_below_the_floor_are_counted_apart(tmp_path):
    work = made_up(tmp_path); np.savez(work / "links.npz", link=np.array([[0, 1], [-1, -1], [-1, -1]]), residual=np.array([1, 2])); np.savez(work / "candidates_trigram.npz", n0=np.array([2, 0]), left=np.array([1, 2]), jaccard=np.array([.6, .4]), tfidf=np.array([.6, .4]), trigram=np.array([.7, .3]), learned=np.array([.5, .1]))
    Q, _, f = m.questions(work, "trigram"); c = m.lm.Residual(Q, Q["similarity"]); assert c.N == 1 and f["residual partners, all"] == 2 and f["of these without a title"] == 1 and f["right links"] == 1 and f["wrong links"] == 0


def test_the_variance_of_the_public_code_is_the_plain_formula():
    rng = np.random.default_rng(1); al = .05
    for n, p, t in ((60, .99, .95), (200, .97, .95), (80, .9, .95)):
        x = (rng.random(n) < p).astype(float); K, best = 0., -np.inf
        for i in range(1, n + 1):
            past = x[:i - 1]; mean = (.5 + past.sum()) / i; var = (.25 + ((past - mean) ** 2).sum()) / i; lam = min(np.sqrt(2 * np.log(2 / al) / (n * var)), .75 / t); K += np.log1p(lam * (x[i - 1] - t)); best = max(best, K)
        assert b.literal(x, t, al) == (best >= np.log(1 / al))


def test_the_plan_is_the_locked_one():
    import hashlib
    p = m.HERE.parent; assert hashlib.sha256((p / "plan.toml").read_bytes()).hexdigest() == json.loads((p / "plan.lock.json").read_text())["sha256"]
