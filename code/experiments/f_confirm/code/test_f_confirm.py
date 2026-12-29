"""python -m pytest test_f_confirm.py   small checks of experiment 21 on made-up tables (no data needed)"""
import argparse, csv, json

import numpy as np

import run_f_confirm as f

LEFT = [{"title": "The Long Road", "authors": "Ann Lee, Bob Ray"}, {"title": "Last Night Train", "authors": "Cy Fox"}, {"title": "Harbour Lights", "authors": "Di Orr"}]


def test_the_larger_field_decides_and_a_missing_field_gives_nothing():
    right = [{"title": "", "authors": "Orr, Di"}, {"title": "The Long Road", "authors": ""}, {"title": "", "authors": ""}]
    r, c, s = f.by_fields(LEFT, right, np.arange(3)); got = {(i, j): v for i, j, v in zip(r.tolist(), c.tolist(), s.tolist())}
    assert abs(got[0, 2] - 1) < 1e-12 and abs(got[1, 0] - 1) < 1e-12 and not (r == 2).any()          # trigrams stay within words, so the order of the names does not matter


def test_candidates_come_best_first_and_respect_the_floor():
    right = [{"title": "Long Night Train Road", "authors": ""}] * 2; r, c, s = f.by_fields(LEFT, right, np.arange(2), low=.1)
    assert (np.diff(r) >= 0).all() and all((np.diff(s[r == i]) <= 0).all() for i in (0, 1)) and s.min() >= .1 and len(f.by_fields(LEFT, right, np.arange(2), low=.99)[0]) == 0


def test_the_halves_are_disjoint_and_complete():
    link = np.full((101, 4), -1); link[:31] = 0; h = f.halves({"link": link, "residual": np.arange(31, 101)}); a, b = set(h["explored"].tolist()), set(h["fresh"].tolist())
    assert not a & b and a | b == set(range(101)) and len([i for i in a if i >= 31]) == 35 and len([i for i in b if i < 31]) == 16


def test_function_words_and_short_words_are_no_common_word():
    assert f.words("The Road of an Émile and II") == {"road", "emile"}


def test_the_pilot_shows_a_large_difference_and_no_equal_one():
    rng = np.random.default_rng(1); n = 5000; a = np.zeros(n, bool); a[:900] = True; b = np.zeros(n, bool); b[:1800] = True; old = f.REPEATS
    try:
        f.REPEATS = 400; assert f.compare(a, b, rng)["shown"] > .99 and f.compare(a, a, rng)["shown"] == 0 and f.compare(b, a, rng)["shown"] == 0
    finally:
        f.REPEATS = old


def test_prepare_and_reach_on_made_up_tables(tmp_path):
    work, out = tmp_path / "w20", tmp_path / "w21"; work.mkdir(); right = [("The Long Road", ""), ("Harbour Lights", ""), ("", "Fox Cy"), ("Something Else", "")]
    for t, rows in (("A", [(r["title"], r["authors"]) for r in LEFT]), ("B", right)):
        with open(work / f"table{t}.csv", "w", newline="") as g:
            w = csv.writer(g); w.writerow(("id", "title", "authors")); w.writerows((i, *r) for i, r in enumerate(rows))
    (work / "reference.csv").write_text("D1|D2\n0|0\n1|2\n2|1\n3|0\n"); np.savez(work / "links.npz", link=np.array([[0, 0], [-1, -1], [-1, -1], [-1, -1]]), residual=np.array([1, 2, 3])); n = 1
    np.savez(work / "candidates_learned.npz", n0=np.array([1, 0, 0]), left=np.array([2]), **{k: np.array([.9]) for k in f.m.SCORES[:4]}); f.prepare(argparse.Namespace(work=work, output=out)); r = f.reach(out / "all")
    assert json.loads((out / "all/counts.json").read_text())["candidates"] == {"learned": 1, "fields5": 2, "fields4": 2}
    assert (r["residual partners, all"], r["share a word"], r["with a title"], r["learned"]["partners"], r["fields5"]["partners"]) == (3, 2, 2, 1, 2)          # the partner of query 3 shares no word with it
