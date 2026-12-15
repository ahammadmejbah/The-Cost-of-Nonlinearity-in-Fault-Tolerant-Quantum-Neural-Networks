"""Gate-level builder and simulator for the linear layers of coherent networks.

This module builds a whole coherent MLP from X, CNOT and Toffoli gates, as the paper describes
(Sec. 4.7): every CSD digit is one in-place Gidney adder of a shifted, sign-extended copy of an
input into an accumulator, the bias is loaded with X gates, the accumulator is clamped into the
activation's 14-bit input, the activation is the released DPWL-0 circuit, and the hidden layers
are uncomputed after the output layer (Bennett). It also builds the two variants of Sec. 5.7:
shared sub-sum registers, and in-place lifting steps on the input registers and accumulators.

Every gate is simulated on a batch of inputs at once (one Python integer per qubit, one bit per
input). Temporary ANDs are computed onto fresh qubits and uncomputed by measurement; the simulator
checks that each one is uncomputed correctly and that every ancilla is returned clean, and it
counts Toffolis (temporary ANDs and full Toffolis; measurement-based uncomputes cost none).

Two arithmetics are built. Exact: accumulators keep every fractional bit, so all variants compute
identical integers and the rounding happens once, when the accumulator is clamped. Rounding (the
paper's): accumulators keep 8 fractional bits and each shifted term is rounded down as it is added,
with the expected rounding error added to the bias; the variants then round differently, and each is
checked against its own bit-exact reference (``reference``).

It shares no code with ftqact.
"""
import math
from pathlib import Path

import numpy as np

from . import cse as C
from .qasm import read_qasm2, simulate

ACT_IN_BITS, ACT_IN_FRAC = 14, 8    # activation input: 14-bit two's complement, f = 8
ACT_OUT_BITS = 12                   # DPWL-0 output: 12-bit unsigned, all fractional


def bitlen(v):
    return int(v).bit_length()


def signed_width(bound):
    """Bits of a two's-complement register that holds every integer in [-bound, bound]."""
    return bitlen(bound) + 1


class Sim:
    """Qubits as Python integers over a batch of inputs, with allocation and Toffoli counting."""

    def __init__(self, batch):
        self.batch = batch
        self.mask = (1 << batch) - 1
        self.v = []
        self.free_list = []
        self.live = 0
        self.peak = 0
        self.toffoli = 0          # magic-state Toffolis: temporary ANDs and full Toffolis
        self.and_count = 0
        self.mbu_count = 0
        self.counter = {}         # Toffolis per tag
        self.tag = "other"

    # allocation -------------------------------------------------------------------------
    def alloc(self, n):
        out = []
        for _ in range(n):
            if self.free_list:
                q = self.free_list.pop()
            else:
                q = len(self.v)
                self.v.append(0)
            out.append(q)
        self.live += n
        self.peak = max(self.peak, self.live)
        return out

    def free(self, qs):
        for q in qs:
            if self.v[q] != 0:
                raise AssertionError("ancilla not clean when freed")
            self.free_list.append(q)
        self.live -= len(qs)

    # gates ------------------------------------------------------------------------------
    def x(self, q):
        self.v[q] ^= self.mask

    def cx(self, c, t):
        self.v[t] ^= self.v[c]

    def _count(self, n=1):
        self.toffoli += n
        self.counter[self.tag] = self.counter.get(self.tag, 0) + n

    def ccx(self, a, b, t):
        """Full Toffoli onto an arbitrary target."""
        self.v[t] ^= self.v[a] & self.v[b]
        self._count()

    def and_(self, a, b):
        """Temporary logical AND onto a fresh qubit (4 T)."""
        (t,) = self.alloc(1)
        self.v[t] = self.v[a] & self.v[b]
        self.and_count += 1
        self._count()
        return t

    def mbu(self, a, b, t):
        """Measurement-based uncomputation of a temporary AND (no T); checks it is correct."""
        if self.v[t] != self.v[a] & self.v[b]:
            raise AssertionError("measurement-based uncompute of a wrong AND")
        self.v[t] = 0
        self.mbu_count += 1
        self.free([t])

    # registers --------------------------------------------------------------------------
    def load(self, qs, values):
        """Set fresh qubits to per-input integer values (used only for the network inputs)."""
        for bit, q in enumerate(qs):
            word = 0
            for i, val in enumerate(values):
                word |= ((int(val) >> bit) & 1) << i
            self.v[q] = word

    def read(self, qs, signed=True):
        vals = []
        n = len(qs)
        for i in range(self.batch):
            u = 0
            for bit, q in enumerate(qs):
                u |= ((self.v[q] >> i) & 1) << bit
            if signed and (u >> (n - 1)) & 1:
                u -= 1 << n
            vals.append(u)
        return np.array(vals, dtype=object)


# arithmetic primitives ------------------------------------------------------------------------
def gidney_add(sim, a, b):
    """a += b (mod 2^w) for registers of equal width w: w-1 temporary ANDs, measured away."""
    w = len(a)
    if w == 0:
        return
    if w == 1:
        sim.cx(b[0], a[0])
        return
    c = [None] * w
    c[1] = sim.and_(a[0], b[0])
    for i in range(1, w - 1):
        sim.cx(c[i], a[i])
        sim.cx(c[i], b[i])
        c[i + 1] = sim.and_(a[i], b[i])
        sim.cx(c[i], c[i + 1])
    sim.cx(b[w - 1], a[w - 1])
    sim.cx(c[w - 1], a[w - 1])
    for i in range(w - 2, 0, -1):
        sim.cx(c[i], c[i + 1])
        sim.mbu(a[i], b[i], c[i + 1])
        sim.cx(b[i], a[i])
        sim.cx(c[i], b[i])
        sim.cx(c[i], a[i])
    sim.mbu(a[0], b[0], c[1])
    sim.cx(b[0], a[0])


def add_shifted(sim, target, src, src_signed, shift, sign):
    """target += sign * src * 2^shift, src sign-extended (if signed) to the target's width.

    A copy of the shifted source is made with CNOTs, added with a Gidney adder over the target's
    bits from `shift` up (a subtraction complements the target around the addition), and cleared.
    A negative shift adds floor(src * 2^shift): the low bits of the source are simply not copied."""
    if shift < 0:
        k = -shift
        n = len(src)
        if k >= n:
            if not src_signed:
                return
            src = src[n - 1:]
        else:
            src = src[k:]
        shift = 0
    a = target[shift:]
    w = len(a)
    if w <= 0:
        return
    cp = sim.alloc(w)
    n = len(src)
    for j in range(w):
        if j < n:
            sim.cx(src[j], cp[j])
        elif src_signed:
            sim.cx(src[n - 1], cp[j])
    if sign < 0:
        for q in a:
            sim.x(q)
    gidney_add(sim, a, cp)
    if sign < 0:
        for q in a:
            sim.x(q)
    for j in range(w):
        if j < n:
            sim.cx(src[j], cp[j])
        elif src_signed:
            sim.cx(src[n - 1], cp[j])
    sim.free(cp)


def load_constant(sim, target, value):
    w = len(target)
    u = int(value) & ((1 << w) - 1)
    for bit in range(w):
        if (u >> bit) & 1:
            sim.x(target[bit])


def clamp(sim, acc, drop, out):
    """out ^= saturate(acc >> drop) to a 14-bit two's-complement register (self-inverse).

    With V = acc >> drop of width W', the h = W' - 14 bits above V's bit 13 must equal its sign;
    their agreement is one AND chain of h-1 temporary ANDs, and the 13 low output bits take the
    saturation value through 13 Toffolis. Floor rounding is free: the dropped bits are not read."""
    V = acc[drop:]
    Wp = len(V)
    n = len(out)
    sgn = V[-1]
    if Wp <= n:
        for j in range(n):
            sim.cx(V[min(j, Wp - 1)], out[j])
        return
    high = V[n - 1:Wp - 1]              # must all equal the sign when there is no overflow
    for q in high:                      # q ^= sgn, then NOT: 1 where the bit agrees with the sign
        sim.cx(sgn, q)
        sim.x(q)
    chain = []
    ok = high[0]
    for q in high[1:]:
        t = sim.and_(ok, q)
        chain.append((ok, q, t))
        ok = t
    # ok = 1 when there is no overflow. out = V's low bits if ok, else the saturation value.
    sim.cx(sgn, out[n - 1])             # the output sign is the sign in both cases
    for j in range(n - 1):
        # out_j = ok ? V_j : NOT sgn  =  NOT sgn  XOR  ok AND (V_j XOR NOT sgn)
        sim.cx(sgn, out[j])
        sim.x(out[j])
        sim.cx(sgn, V[j])
        sim.x(V[j])
        sim.ccx(ok, V[j], out[j])
        sim.x(V[j])
        sim.cx(sgn, V[j])
    for (a, b, t) in reversed(chain):
        sim.mbu(a, b, t)
    for q in high:
        sim.x(q)
        sim.cx(sgn, q)


class Activation:
    """The released DPWL-0 sigmoid circuit (n = 14), applied gate by gate."""

    def __init__(self, path):
        self.c = read_qasm2(path)
        self.x = self.c.registers["x"]
        self.out = self.c.registers["out"]
        anc = [q for q in range(self.c.n_qubits) if q not in self.x and q not in self.out]
        state = simulate(self.c)       # all 2^14 inputs: which ancillas end clean, and the function
        self.dirty = [q for q in anc if state[q].any()]
        self.clean = [q for q in anc if not state[q].any()]
        self.table = np.zeros(1 << len(self.x), dtype=np.int64)
        u = np.zeros(state.shape[1], dtype=np.int64)
        for bit, q in enumerate(self.out):
            u |= state[q].astype(np.int64) << bit
        pattern = np.arange(state.shape[1])
        signed = pattern - ((pattern >> (len(self.x) - 1)) & 1) * (1 << len(self.x))
        self.table[signed + (1 << (len(self.x) - 1))] = u   # index: signed input + 8192
        self.toffoli = sum(1 for k, _, z in self.c.gates if k == "ccx" and not z)

    def __call__(self, signed_input):
        return self.table[np.asarray(signed_input, dtype=np.int64) + (1 << (len(self.x) - 1))]

    def apply(self, sim, xin, out, reverse=False, keep=None):
        """Run the circuit (or its reverse) with x -> xin and out -> out; dirty ancillas in keep."""
        if not reverse:
            anc_clean = sim.alloc(len(self.clean))
            keep = sim.alloc(len(self.dirty))
        else:
            anc_clean = sim.alloc(len(self.clean))
        m = {}
        m.update(zip(self.x, xin))
        m.update(zip(self.out, out))
        m.update(zip(self.dirty, keep))
        m.update(zip(self.clean, anc_clean))
        gates = self.c.gates if not reverse else list(reversed(self.c.gates))
        for kind, qs, _ in gates:
            if kind == "x":
                sim.x(m[qs[0]])
            elif kind == "cx":
                sim.cx(m[qs[0]], m[qs[1]])
            else:
                a, b, t = (m[q] for q in qs)
                sim.v[t] ^= sim.v[a] & sim.v[b]   # counted below, as the paper does
        sim.free(anc_clean)
        if reverse:
            sim.free(keep)
        return keep


# layers and networks -------------------------------------------------------------------------
class Reg:
    """A register: its qubits, whether it is two's complement, and a bound on |value|."""

    def __init__(self, qs, signed, bound):
        self.qs, self.signed, self.bound = qs, signed, bound


def plan_layer(Q, bias, S, F_in, in_bound, in_signed, variant, min_use=None, cse_bin=None,
               lift_bin=None, hidden=True, acc_frac=None):
    """Decide what a layer adds: weights M, lifting steps, shared patterns and neuron terms.

    By default (acc_frac None) accumulators count in units of 2^(S - F_in), so that
    acc_j = B_j + sum_i Q_ij X_i exactly. With acc_frac = e they keep e fractional bits, and each
    term below that is rounded down as it is added (the paper's arithmetic for e = 8); the expected
    rounding error is then added to the bias, as in the paper's bias correction."""
    n_in, n_out = Q.shape
    e = F_in - S if acc_frac is None else acc_frac
    B = np.array([int(round(float(b) * 2.0 ** e)) for b in bias], dtype=object)
    rows, cols, M = [], [], Q
    if variant in ("lift", "lift+share"):
        M, rows, cols = C.run_lift(Q, 1 if hidden else 2, 1, lift_bin)
    P, terms = {}, C.layer_terms(M)
    if variant in ("share", "lift+share"):
        P, terms = C.run_cse(terms, n_in, cse_bin, topk=1, min_use=min_use)
    # term shifts relative to the accumulator's lowest bit
    off = S - F_in + e
    terms = [[(sym, sh + off, g) for sym, sh, g in t] for t in terms]
    # biases loaded before the column steps, so that the steps produce the original biases;
    # with rounding, each accumulator's expected rounding error is added back before the steps
    Bp = B.copy()
    for a, b, d, s in cols:
        Bp[b] -= s * (1 << d) * Bp[a]
    for j, t in enumerate(terms):
        Bp[j] += int(round(sum(g * (1 - 2.0 ** k) / 2 for _, k, g in t if k < 0)))
    return dict(Q=Q, M=M, rows=rows, cols=cols, P=P, terms=terms, B=B, Bp=Bp, S=S, F_in=F_in,
                e=e, drop=e - ACT_IN_FRAC, hidden=hidden, n_in=n_in, n_out=n_out,
                exact=acc_frac is None)


def reference(layers, act, X0):
    """Integer forward pass that the circuits must reproduce, bit for bit: logits for every input.

    It follows each plan step by step (lifting steps, shared patterns, every term with its
    rounding, column steps, clamp, activation); for exact plans it equals B + Q^T X."""
    X = [np.asarray(r, dtype=object) for r in np.asarray(X0, dtype=object)]
    for L in layers:
        val = {i: X[i].copy() for i in range(len(X))}
        for a, b, d, s in L["rows"]:
            val[a] = val[a] + s * (1 << d) * val[b]
        for pid in sorted(L["P"]):
            s1, o1, s2, o2, sp = L["P"][pid]
            val[pid] = val[s1] * (1 << o1) + sp * val[s2] * (1 << o2)
        acc = []
        for j, t in enumerate(L["terms"]):
            a = np.full(len(X[0]), L["Bp"][j], dtype=object)
            for sym, k, g in t:
                v = val[sym]
                a = a + g * (np.array([int(u) >> -k for u in v], dtype=object) if k < 0 else v * (1 << k))
            acc.append(a)
        for a, b, d, s in reversed(L["cols"]):
            acc[b] = acc[b] + s * (1 << d) * acc[a]
        acc = np.array(acc, dtype=object)
        if not L["hidden"]:
            return acc
        v = np.array([[int(a) >> L["drop"] for a in row] for row in acc], dtype=np.int64)
        v = np.clip(v, -(1 << (ACT_IN_BITS - 1)), (1 << (ACT_IN_BITS - 1)) - 1)
        X = list(act(v).astype(object))


def _forward_layer(sim, L, xin):
    """Row steps, shared patterns, accumulation and column steps; returns the state to undo."""
    st = {"ext": [], "pat": {}, "acc": []}
    regs = {i: r for i, r in enumerate(xin)}
    # widen and lift the inputs in place
    bx = {i: r.bound for i, r in regs.items()}
    for a, b, d, s in L["rows"]:
        bx[a] = bx[a] + (1 << d) * bx[b]
    for a in sorted({r[0] for r in L["rows"]}):
        r = regs[a]
        w = signed_width(bx[a])
        extra = sim.alloc(max(0, w - len(r.qs)))
        if r.signed:
            for q in extra:
                sim.cx(r.qs[-1], q)
        st["ext"].append((a, r, extra))
        regs[a] = Reg(r.qs + extra, True, bx[a])
    sim.tag = "row steps"
    for a, b, d, s in L["rows"]:
        add_shifted(sim, regs[a].qs, regs[b].qs, regs[b].signed, d, s)
    # shared patterns
    sim.tag = "patterns"
    for pid in sorted(L["P"]):
        s1, o1, s2, o2, sp = L["P"][pid]
        bound = (regs[s1].bound << o1) + (regs[s2].bound << o2)
        qs = sim.alloc(signed_width(bound))
        for j in range(len(qs)):            # P = s1 * 2^o1 by CNOT copies (no Toffoli)
            k = j - o1
            if 0 <= k < len(regs[s1].qs):
                sim.cx(regs[s1].qs[k], qs[j])
            elif k >= len(regs[s1].qs) and regs[s1].signed:
                sim.cx(regs[s1].qs[-1], qs[j])
        add_shifted(sim, qs, regs[s2].qs, regs[s2].signed, o2, sp)
        regs[pid] = Reg(qs, True, bound)
        st["pat"][pid] = regs[pid]
    # accumulators: bounds, then bias, terms and column steps
    bounds = []
    for j, t in enumerate(L["terms"]):
        bounds.append(abs(int(L["Bp"][j])) + sum((regs[sym].bound << sh) if sh >= 0 else
                                                  (regs[sym].bound >> -sh) + 1 for sym, sh, _ in t))
    worst = list(bounds)
    cur = list(bounds)
    for a, b, d, s in reversed(L["cols"]):
        cur[b] = cur[b] + (cur[a] << d)
        worst[b] = max(worst[b], cur[b])
    sim.tag = "linear"
    accs = []
    for j, t in enumerate(L["terms"]):
        qs = sim.alloc(signed_width(worst[j]))
        load_constant(sim, qs, L["Bp"][j])
        for sym, sh, g in t:
            add_shifted(sim, qs, regs[sym].qs, regs[sym].signed, sh, g)
        accs.append(qs)
    sim.tag = "column steps"
    for a, b, d, s in reversed(L["cols"]):
        add_shifted(sim, accs[b], accs[a], True, d, s)
    st.update(acc=accs, regs=regs)
    return st


def _undo_patterns_and_rows(sim, L, st):
    regs = st["regs"]
    sim.tag = "patterns"
    for pid in sorted(L["P"], reverse=True):
        s1, o1, s2, o2, sp = L["P"][pid]
        qs = regs[pid].qs
        add_shifted(sim, qs, regs[s2].qs, regs[s2].signed, o2, -sp)
        for j in range(len(qs)):
            k = j - o1
            if 0 <= k < len(regs[s1].qs):
                sim.cx(regs[s1].qs[k], qs[j])
            elif k >= len(regs[s1].qs) and regs[s1].signed:
                sim.cx(regs[s1].qs[-1], qs[j])
        sim.free(qs)
    sim.tag = "row steps"
    for a, b, d, s in reversed(L["rows"]):
        add_shifted(sim, regs[a].qs, regs[b].qs, regs[b].signed, d, -s)
    for a, r, extra in reversed(st["ext"]):
        if r.signed:
            for q in extra:
                sim.cx(r.qs[-1], q)
        sim.free(extra)


def _undo_accumulators(sim, L, st):
    regs, accs = st["regs"], st["acc"]
    sim.tag = "column steps"
    for a, b, d, s in L["cols"]:
        add_shifted(sim, accs[b], accs[a], True, d, -s)
    sim.tag = "linear"
    for j, t in enumerate(L["terms"]):
        for sym, sh, g in reversed(t):
            add_shifted(sim, accs[j], regs[sym].qs, regs[sym].signed, sh, -g)
        load_constant(sim, accs[j], L["Bp"][j])
        sim.free(accs[j])


def run_network(layers, act, X0, input_bits=14):
    """Build and simulate the whole coherent network on a batch of inputs.

    Returns the logits, whether the inputs were restored, the Toffoli counts by part, the peak
    number of logical qubits and the number of temporary ANDs uncomputed by measurement."""
    X0 = np.asarray(X0)
    n_in, batch = X0.shape
    sim = Sim(batch)
    xin = []
    for i in range(n_in):
        qs = sim.alloc(input_bits)
        sim.load(qs, X0[i])
        xin.append(Reg(qs, True, 1 << (input_bits - 1)))
    stack = []
    for L in layers:
        st = _forward_layer(sim, L, xin)
        if not L["hidden"]:
            logits = [sim.read(q) for q in st["acc"]]
            # logits stay; patterns and lifted inputs of the output layer are undone now
            _undo_patterns_and_rows(sim, L, st)
            out_acc = st["acc"]
            break
        sim.tag = "clamp"
        ys, outs, keeps = [], [], []
        for q in st["acc"]:
            y = sim.alloc(ACT_IN_BITS)
            clamp(sim, q, L["drop"], y)
            o = sim.alloc(ACT_OUT_BITS)
            keeps.append(act.apply(sim, y, o))
            ys.append(y)
            outs.append(o)
        stack.append((L, st, ys, outs, keeps, xin))
        xin = [Reg(o, False, (1 << ACT_OUT_BITS) - 1) for o in outs]
    # Bennett: reverse the hidden layers
    for L, st, ys, outs, keeps, xprev in reversed(stack):
        for q, y, o, k in zip(st["acc"], ys, outs, keeps):
            act.apply(sim, y, o, reverse=True, keep=k)
            sim.free(o)
            sim.tag = "clamp"
            clamp(sim, q, L["drop"], y)
            sim.free(y)
        _undo_accumulators(sim, L, st)
        _undo_patterns_and_rows(sim, L, st)
    # inputs restored: compare their registers with the loaded values
    restored = True
    for i in range(n_in):
        if not np.array_equal(sim.read(list(range(i * input_bits, (i + 1) * input_bits))).astype(np.int64),
                              np.asarray(X0[i], dtype=np.int64)):
            restored = False
    hidden_neurons = sum(L["n_out"] for L in layers if L["hidden"])
    counts = dict(sim.counter)
    counts["activation"] = 2 * act.toffoli * hidden_neurons     # compute and reversal (paper: 35 + 35)
    n_logit_qubits = sum(len(q) for q in out_acc)
    clean = sim.live == n_in * input_bits + n_logit_qubits
    return dict(logits=np.array(logits, dtype=object), restored=restored, clean=clean,
                counts=counts, toffoli=sum(counts.values()), peak_qubits=sim.peak,
                ands=sim.and_count, mbus=sim.mbu_count)

