"""Shared sub-sums (common-subexpression elimination) for coherent linear layers.

A coherent neuron adds one shifted copy of an input per non-zero canonical-signed-digit (CSD)
digit of its weights, so a layer costs one adder per digit. When a pair of such terms appears,
with the same relative shift and sign, in several neurons of a layer, it can be computed once into
its own register and added to each of those neurons as one term. This module builds the terms of
a layer from its integer weights, runs the greedy search in ``cse/cse.cpp`` and checks the result
exactly: expanding every pattern must give back every weight of the layer.

It also factorises a layer into in-place shift-add ("lifting") steps, run by ``cse/lift.cpp``.
On reversible hardware x_a <- x_a + s 2^d x_b is a bijection, so a sub-sum can be formed in an
input (or output) register itself, with no new register; ``apply_lift`` checks such a
factorisation exactly.
"""
import math
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

QMAX = 127  # 8-bit signed weights
SOURCE = Path(__file__).resolve().parents[1] / "cse" / "cse.cpp"
LIFT_SOURCE = SOURCE.parent / "lift.cpp"


def build_binary(folder=None, source=None):
    """Compile cse/cse.cpp (or another source in cse/) once with g++ or clang++; return the executable's path."""
    source = Path(source) if source else SOURCE
    folder = Path(folder) if folder else source.parent
    exe = folder / (source.stem + (".exe" if sys.platform.startswith("win") else ""))
    if not exe.exists() or exe.stat().st_mtime < source.stat().st_mtime:
        cxx = shutil.which("g++") or shutil.which("clang++")
        if not cxx:
            raise RuntimeError(f"a C++ compiler (g++ or clang++) is needed to build {source.name}")
        subprocess.run([cxx, "-O3", "-o", str(exe), str(source)], check=True)
    return exe


def build_lift_binary(folder=None):
    """Compile cse/lift.cpp once and return the executable's path."""
    return build_binary(folder, LIFT_SOURCE)


def quantise(W, bits=8):
    """8-bit integer weights with one power-of-two scale per layer, as in the paper (Sec. 4.7)."""
    W = np.asarray(W, float)
    qmax = 2 ** (bits - 1) - 1
    m = np.abs(W).max()
    s = math.ceil(math.log2(m / qmax)) if m > 0 else 0
    return np.round(W / 2.0 ** s).astype(np.int64)


def csd(v):
    """Canonical signed digits of an integer: list of (sign, position)."""
    v, k, out = int(v), 0, []
    while v:
        if v & 1:
            d = 2 - (v & 3)
            out.append((d, k))
            v -= d
        v >>= 1
        k += 1
    return out


def project(Q, k):
    """Nearest 8-bit value with at most k non-zero CSD digits (E22 of the paper); None keeps Q."""
    if k is None:
        return Q
    values = np.array([v for v in range(-128, 129) if len(csd(abs(v))) <= k])
    idx = np.abs(values[None, :] - Q.ravel()[:, None]).argmin(1)
    return values[idx].reshape(Q.shape)


def layer_terms(Q):
    """Terms of every neuron (column) of an integer weight matrix: (input, shift, sign)."""
    neurons = []
    for j in range(Q.shape[1]):
        t = []
        for i in range(Q.shape[0]):
            w = int(Q[i, j])
            for d, pos in csd(abs(w)):
                t.append((i, pos, d * (1 if w > 0 else -1)))
        neurons.append(t)
    return neurons


def run_cse(neurons, n_inputs, binary, topk=64, min_use=2):
    """Run the greedy search; return (patterns, neurons_after). Pattern ids start at n_inputs."""
    lines = [f"{n_inputs} {len(neurons)}"]
    for t in neurons:
        lines.append(str(len(t)))
        lines.extend(f"{s} {h} {g}" for s, h, g in t)
    res = subprocess.run([str(binary), str(topk), str(min_use)], input="\n".join(lines), capture_output=True, text=True, check=True)
    patterns, after, cur = {}, [], None
    for line in res.stdout.splitlines():
        f = line.split()
        if f[0] == "PATTERN":
            patterns[int(f[1])] = tuple(int(v) for v in f[2:])
        elif f[0] == "NEURON":
            cur = []
            after.append(cur)
        elif f[0] == "ADDERS":
            pass
        else:
            cur.append(tuple(int(v) for v in f))
    return patterns, after


def expand(sym, patterns, cache):
    """Coefficient of every input in a symbol's value, as a dict input -> integer."""
    if sym not in patterns:
        return {sym: 1}
    if sym in cache:
        return cache[sym]
    s1, o1, s2, o2, sp = patterns[sym]
    out = {}
    for s, o, g in ((s1, o1, 1), (s2, o2, sp)):
        for i, c in expand(s, patterns, cache).items():
            out[i] = out.get(i, 0) + g * c * (1 << o)
    cache[sym] = out
    return out


def check_exact(Q, patterns, after):
    """True if every neuron still computes exactly sum_i Q[i, j] * x_i."""
    cache = {}
    for j, terms in enumerate(after):
        coef = {}
        for sym, sh, g in terms:
            for i, c in expand(sym, patterns, cache).items():
                coef[i] = coef.get(i, 0) + g * c * (1 << sh)
        for i in range(Q.shape[0]):
            if coef.get(i, 0) != int(Q[i, j]):
                return False
        if any(i >= Q.shape[0] for i in coef if coef[i] != 0):
            return False
    return True


def pattern_qubits(patterns, input_max_abs):
    """Total width of the pattern registers of a layer (two's complement, worst case over inputs).

    input_max_abs is one bound for every input, or a sequence with one bound per input."""
    bound = {}

    def b(sym):
        if sym not in patterns:
            return int(input_max_abs[sym]) if hasattr(input_max_abs, "__len__") else input_max_abs
        if sym not in bound:
            s1, o1, s2, o2, _ = patterns[sym]
            bound[sym] = (b(s1) << o1) + (b(s2) << o2)
        return bound[sym]

    return sum(math.ceil(math.log2(b(p) + 1)) + 1 for p in patterns)


def naf_weight(Q):
    """Number of non-zero CSD digits of every entry of an integer array."""
    v = np.abs(np.asarray(Q, dtype=np.int64))
    h = v >> 1
    a = h ^ (v + h)
    n = np.zeros(v.shape, dtype=np.int64)
    while a.any():
        n += a & 1
        a = a >> 1
    return n


def run_lift(Q, row_cost, col_cost, binary, dmax=7):
    """Greedy in-place factorisation of a layer (cse/lift.cpp).

    Returns (M, row_steps, col_steps): y = W^T x equals, exactly, the column steps applied in reverse
    order to M^T x', where x' is x after the row steps in order. Steps are (a, b, d, s)."""
    n, m = Q.shape
    data = f"{n} {m}\n" + "\n".join(" ".join(str(int(v)) for v in row) for row in Q)
    res = subprocess.run([str(binary), str(row_cost), str(col_cost), str(dmax)], input=data,
                         capture_output=True, text=True, check=True)
    rows, cols, M, reading = [], [], [], False
    for line in res.stdout.splitlines():
        f = line.split()
        if not f:
            continue
        if reading:
            M.append([int(v) for v in f])
        elif f[0] == "R":
            rows.append(tuple(int(v) for v in f[1:]))
        elif f[0] == "C":
            cols.append(tuple(int(v) for v in f[1:]))
        elif f[0] == "M":
            reading = True
    return np.array(M, dtype=np.int64).reshape(n, m), rows, cols


def apply_lift(M, rows, cols, x):
    """Evaluate a lifted layer on integer inputs x (n x batch) with exact integers."""
    x = np.asarray(x).astype(object).copy()
    for a, b, d, s in rows:
        x[a] = x[a] + s * (1 << d) * x[b]
    y = M.T.astype(object).dot(x)
    for a, b, d, s in reversed(cols):
        y[b] = y[b] + s * (1 << d) * y[a]
    return y


def check_lift(Q, M, rows, cols, input_max_abs, trials=64, seed=0):
    """Exactness of a lifted layer: identical outputs on the basis vectors and on random inputs."""
    n = Q.shape[0]
    rng = np.random.default_rng(seed)
    x = np.concatenate([np.eye(n, dtype=np.int64) * input_max_abs,
                        rng.integers(-input_max_abs, input_max_abs + 1, size=(n, trials))], axis=1)
    return bool((apply_lift(M, rows, cols, x) == Q.T.astype(object).dot(x.astype(object))).all())


def lift_bounds(Q, M, rows, cols, input_max_abs):
    """Worst-case magnitudes after lifting: (input register bounds, extra accumulator bits).

    The row steps widen the input registers; accumulators of M^T x' may need more bits than those
    of W^T x, both before and between the column steps."""
    n, m = Q.shape
    bx = np.full(n, int(input_max_abs), dtype=object)
    for a, b, d, s in rows:
        bx[a] = bx[a] + (1 << d) * bx[b]
    old = np.abs(Q).astype(object).T.dot(np.full(n, int(input_max_abs), dtype=object))
    acc = np.abs(M).astype(object).T.dot(bx)
    cur = acc.copy()
    worst = acc.copy()
    for a, b, d, s in reversed(cols):
        cur[b] = cur[b] + (1 << d) * cur[a]
        worst[b] = max(worst[b], cur[b])
    bits = lambda v: math.ceil(math.log2(int(v) + 1))
    extra = sum(max(0, bits(worst[j]) - bits(old[j])) for j in range(m))
    return bx, extra
