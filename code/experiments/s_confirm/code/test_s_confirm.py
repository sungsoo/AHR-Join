import numpy as np

import run_s_confirm as s


def test_skeleton_ignores_tautomers_but_not_atoms():
    f = s.skeleton
    assert f("O=c1cccc[nH]1") == f("Oc1ccccn1") and f("CC(=O)CC(C)=O") == f("CC(O)=CC(C)=O")           # lactam/lactim, keto/enol
    assert f("CCO") != f("COC") and f("CCO") != f("CC=O") and f("C[C@H](N)O") == f("C[C@@H](N)O")      # atoms and formula count, stereo does not
    assert f("CC(=O)O.[Na+]") != f("CCC(=O)O") and f("CC(=O)[O-].[Na+]") == f("CC(=O)O") and f("not a molecule") is None


def test_setting_is_restored():
    before = (s.MoleculeCanonicalizer.canonicalize, s.AHRJoinEngine.__init__, s.rr.c1.make_contract, s.mix.mixed_alias)
    with s.setting("skeleton", "skeleton", "score"):
        m = s.MoleculeCanonicalizer(); a, b = m.canonicalize("O=c1cccc[nH]1"), m.canonicalize("Oc1ccccn1")
        assert m.tanimoto(a, b) == 1.0 and a.inchikey == s._canonicalize(m, "O=c1cccc[nH]1").inchikey
        assert s.rr.c1.make_contract(1, (.5,)).tautomer_tier == "verify_collisions"
    assert before == (s.MoleculeCanonicalizer.canonicalize, s.AHRJoinEngine.__init__, s.rr.c1.make_contract, s.mix.mixed_alias)


def test_pattern_rule_sees_the_pattern_only():
    rng = np.random.default_rng(1); has = rng.random(20000) < .05; order = rng.permutation(len(has)); n, seen = s.sizes(has, order, len(has))
    assert n["n100"] == 100 and n["eq5"] == 500 and n["pattern"] == 100
    assert s.sizes(np.ones(20000, bool), order, 20000)[0]["pattern"] == 500
    m = int(np.searchsorted(seen, 100)) + 1; other = has.copy(); other[order[m:]] = ~has[order[m:]]      # later queries do not matter
    assert s.sizes(other, order, len(has))[0]["pattern"] == n["pattern"]


def test_pattern_rule_keeps_alpha():
    """recall just below the goal, many partnerless queries: at most 5% of the samples may certify"""
    rng = np.random.default_rng(2); N, M = 1100, 14000; bad = 0
    for _ in range(4000):
        order = rng.permutation(M); has = order < N; fail = order < int(np.floor(.05 * N)) + 1      # ids below N have a partner, the first of them are misses
        c = np.cumsum(has); m = int(np.searchsorted(c, 100)) + 1; n = max(100, int(np.ceil(M * 99 / (m - 1) / 10)))      # divisor 10 so that n varies
        d = slice(0, int(np.searchsorted(c, n)) + 1); k = s.select(np.ones(n), np.where(fail[d][has[d]], 99, 0), .11, .95); bad += k is not None and k != 0 and k <= 50
    assert bad / 4000 <= .05


def test_floor_is_restored():
    f = (s.rn.FLOOR, s.rw.FLOOR, s.rr.c1.FLOOR, s.rr.c1.COARSE); assert s.at_floor(.2, lambda: (s.rn.FLOOR, min(s.rr.c1.COARSE))) == (.2, .3)
    assert f == (s.rn.FLOOR, s.rw.FLOOR, s.rr.c1.FLOOR, s.rr.c1.COARSE)
