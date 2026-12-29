import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_h_confirm as h  # noqa: E402

rec = lambda i, title, authors="", year="": (i, None, frozenset())
raw = lambda *rows: {i: {"id": i, "title": t, "authors": a} for i, t, a in rows}


def test_chain_from_strict_to_loose():
    k = h.chain(("a b", 1999), "Mining the Web: A Survey", "J. Ullman, A. Aho")
    assert k == (("a b", 1999), "mining the web a survey", "miningthewebasurvey", frozenset({"mining", "web", "survey"}), ("mining", "web", "survey", "ullman"))
    assert h.chain(None, "Editorial", "") == (None, None, None, None, None)


def test_a_key_needs_exactly_one_hit_and_the_first_such_key_decides():
    left = [rec("l1", ""), rec("l2", ""), rec("l3", "")]; right = [rec(f"r{i}", "") for i in range(5)]
    L = raw(("l1", "Query processing in sensor networks", "A Smith"), ("l2", "Book review column", "K Ross"), ("l3", "Book review column", "M Jones"))
    R = raw(("r0", "Query Processing in Sensor Networks", ""), ("r1", "Queryprocessing in sensornetworks", ""), ("r2", "sensor networks: query processing", ""), ("r3", "Query processing sensor databases", "B Lee, A Smith"), ("r4", "Book review column", "K. Ross"))
    out = h.links(left, right, L, R); assert out[:, 0].tolist() == [0, 0, 0, -1, 1] and out[:, 1].tolist() == [1, 2, 3, -1, 4]


def test_surname_of_the_first_author():
    left, right = [rec("l", "")], [rec("r", "")]
    assert h.links(left, right, raw(("l", "Adaptive join processing in main memory", "Anna Maria Lopez, B Kim")), raw(("r", "Adaptive join processing revisited", "am lopez, x y")))[0].tolist() == [0, 4]
