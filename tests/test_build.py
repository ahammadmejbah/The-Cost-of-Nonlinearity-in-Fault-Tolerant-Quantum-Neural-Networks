"""Tests of the gate-level network builder. Run with: python -m pytest tests (needs g++ or clang++)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ftqnn_tools import build as B  # noqa: E402
from ftqnn_tools import cse as C  # noqa: E402


class CopyActivation:
    """Stand-in for the DPWL-0 circuit: out = the low 12 bits of the 14-bit input, by CNOTs."""
    toffoli = 0

    def __call__(self, v):
        return np.asarray(v, dtype=np.int64) & 0xFFF

    def apply(self, sim, xin, out, reverse=False, keep=None):
        for j in range(12):
            sim.cx(xin[j], out[j])
        return []


def test_adder_exhaustive_small_widths():
    for w in range(1, 6):
        for n in range(1, w + 1):
            for signed in (True, False):
                for shift in range(-2, w):
                    for sign in (1, -1):
                        T = np.repeat(np.arange(1 << w), 1 << n)
                        S = np.tile(np.arange(1 << n), 1 << w)
                        sim = B.Sim(len(T))
                        t, s = sim.alloc(w), sim.alloc(n)
                        sim.load(t, T)
                        sim.load(s, S)
                        B.add_shifted(sim, t, s, signed, shift, sign)
                        sv = np.where((S >> (n - 1)) & 1, S - (1 << n), S) if signed else S
                        term = sv >> -shift if shift < 0 else sv << shift
                        assert (sim.read(t, False).astype(np.int64) == (T + sign * term) % (1 << w)).all()
                        assert sim.live == w + n


def test_clamp_exhaustive_and_self_inverse():
    for W, drop in [(14, 0), (16, 0), (17, 2)]:
        vals = np.arange(-(1 << (W - 1)), 1 << (W - 1))
        sim = B.Sim(len(vals))
        a, y = sim.alloc(W), sim.alloc(14)
        sim.load(a, vals)
        B.clamp(sim, a, drop, y)
        assert (sim.read(y).astype(np.int64) == np.clip(vals >> drop, -8192, 8191)).all()
        B.clamp(sim, a, drop, y)
        assert all(sim.v[q] == 0 for q in y)


def _layers(variant, acc_frac, rng):
    Q1 = C.quantise(rng.normal(0, 0.5, size=(5, 6)))
    Q2 = C.quantise(rng.normal(0, 0.5, size=(6, 3)))
    b1, b2 = rng.normal(0, 0.3, 6), rng.normal(0, 0.3, 3)
    lift, cse = C.build_lift_binary(), C.build_binary()
    return [B.plan_layer(Q1, b1, -6, 8, None, None, variant, 2, cse, lift, True, acc_frac),
            B.plan_layer(Q2, b2, -6, 12, None, None, variant, 2, cse, lift, False, acc_frac)]


def test_small_network_all_variants():
    rng = np.random.default_rng(3)
    X0 = rng.integers(-3000, 3000, size=(5, 40))
    act = CopyActivation()
    for acc_frac in (None, 8):
        logits = []
        for variant in ("original", "lift", "lift+share", "share"):
            L = _layers(variant, acc_frac, np.random.default_rng(3))
            r = B.run_network(L, act, X0)
            assert r["restored"] and r["clean"]
            assert (r["logits"] == B.reference(L, act, X0)).all()
            logits.append(r["logits"])
        if acc_frac is None:   # exact arithmetic: every variant computes the same integers
            assert all((lg == logits[0]).all() for lg in logits)
