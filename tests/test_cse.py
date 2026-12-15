"""Tests of the shared-sub-sum search. Run with: python -m pytest tests (needs g++ or clang++)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ftqnn_tools import cse as C  # noqa: E402


def test_csd_digits_rebuild_the_integer():
    for v in range(-128, 129):
        assert sum(d * 2 ** k for d, k in C.csd(abs(v))) == abs(v)


def test_shared_pair_saves_adders_and_stays_exact():
    # three neurons that all contain x0 + 2*x1 (weights 1 and 2 on inputs 0 and 1)
    Q = np.array([[1, 1, 1], [2, 2, 2], [0, 4, 1]])
    terms = C.layer_terms(Q)
    patterns, after = C.run_cse(terms, Q.shape[0], C.build_binary(), topk=1)
    before = sum(len(t) for t in terms)
    adders = sum(len(t) for t in after) + len(patterns)
    assert adders < before
    assert C.check_exact(Q, patterns, after)


def test_random_layers_stay_exact():
    rng = np.random.default_rng(0)
    for _ in range(5):
        Q = rng.integers(-127, 128, size=(12, 8))
        patterns, after = C.run_cse(C.layer_terms(Q), Q.shape[0], C.build_binary(), topk=1)
        assert C.check_exact(Q, patterns, after)


def test_exactness_check_catches_a_wrong_weight():
    Q = np.array([[3, 3], [5, 5]])
    patterns, after = C.run_cse(C.layer_terms(Q), 2, C.build_binary(), topk=1)
    Q_wrong = Q.copy()
    Q_wrong[0, 0] += 1
    assert not C.check_exact(Q_wrong, patterns, after)


def test_lifting_is_exact_and_saves_adders():
    # rows 1 and 2 repeat 2x row 0 (plus a little), so x0 <- x0 + 2 x1 style steps pay off
    rng = np.random.default_rng(1)
    base = rng.integers(-60, 61, size=(1, 10))
    Q = np.vstack([base, 2 * base + 1, -base, rng.integers(-127, 128, size=(3, 10))])
    M, rows, cols = C.run_lift(Q, 1, 1, C.build_lift_binary())
    assert C.naf_weight(M).sum() + len(rows) + len(cols) < C.naf_weight(Q).sum()
    assert C.check_lift(Q, M, rows, cols, 2 ** 13)


def test_lifting_random_layers_stay_exact():
    rng = np.random.default_rng(2)
    for _ in range(5):
        Q = rng.integers(-127, 128, size=(9, 7))
        M, rows, cols = C.run_lift(Q, 2, 1, C.build_lift_binary())
        assert C.check_lift(Q, M, rows, cols, 4095)


def test_naf_weight_matches_csd():
    v = np.arange(-4096, 4097)
    assert all(C.naf_weight(v)[i] == len(C.csd(abs(int(x)))) for i, x in enumerate(v))
