"""Read and simulate the reversible circuits released with the paper.

The OpenQASM 2 files contain only X, CNOT and Toffoli gates (measurement-based
uncomputations are written as their unitary Toffoli equivalent), so each one
is a reversible classical circuit. This module simulates such a circuit on
every computational-basis input at once, as one bit vector per qubit.

It shares no code with the compiler that built the circuits.
"""
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

_GATE = re.compile(r"^(x|cx|ccx)\s+(.+);$")
_QUBIT = re.compile(r"q\[(\d+)\]")
_QREG = re.compile(r"^qreg\s+q\[(\d+)\];$")
_REGISTER = re.compile(r"^//\s*register\s+(\w+):\s*q\[(\d+)\.\.(\d+)\]")
_COUNTS = re.compile(r"^//\s*(.+?):\s*(\d+)\s+Toffoli.*T-count\s+(\d+)")
_RESET = re.compile(r"^//\s*measurement-based reset of q\[(\d+)\]")


@dataclass
class Circuit:
    """A reversible circuit read from an OpenQASM 2 file."""
    name: str
    n_qubits: int
    gates: list                     # (kind, qubit indices, zero_t) in program order;
                                    # zero_t marks a Toffoli that stands for a
                                    # measurement-based uncompute or reset (0 T)
    registers: dict                 # register name -> list of qubit indices
    design: str = ""
    toffoli_header: int = -1        # Toffoli count stated in the file header
    t_count_header: int = -1        # T-count stated in the file header
    extra: dict = field(default_factory=dict)


def read_qasm2(path):
    """Parse one of the released OpenQASM 2 files."""
    path = Path(path)
    n_qubits, gates, registers = None, [], {}
    reset_target = None             # qubit being reset by the block that follows a reset comment
    design, tof, tcount = "", -1, -1
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line:
            continue
        m = _COUNTS.match(line)
        if m:
            design, tof, tcount = m.group(1), int(m.group(2)), int(m.group(3))
            continue
        m = _RESET.match(line)
        if m:
            reset_target = int(m.group(1))
            continue
        m = _REGISTER.match(line)
        if m:
            lo, hi = int(m.group(2)), int(m.group(3))
            registers[m.group(1)] = list(range(lo, hi + 1))
            continue
        if line.startswith("//") or line.startswith("OPENQASM") or line.startswith("include"):
            continue
        m = _QREG.match(line)
        if m:
            n_qubits = int(m.group(1))
            continue
        comment = ""
        if "//" in line:
            line, comment = (part.strip() for part in line.split("//", 1))
        m = _GATE.match(line)
        if not m:
            raise ValueError(f"{path.name}: unsupported line: {line}")
        qubits = tuple(int(q) for q in _QUBIT.findall(m.group(2)))
        expected = {"x": 1, "cx": 2, "ccx": 3}[m.group(1)]
        if len(qubits) != expected or len(set(qubits)) != expected:
            raise ValueError(f"{path.name}: malformed gate: {line}")
        if reset_target is not None and qubits[-1] != reset_target:
            reset_target = None
        zero_t = m.group(1) == "ccx" and ("uncompute" in comment or reset_target is not None)
        gates.append((m.group(1), qubits, zero_t))
    if n_qubits is None:
        raise ValueError(f"{path.name}: no qreg declaration")
    if "x" not in registers or "out" not in registers:
        raise ValueError(f"{path.name}: header does not name the x and out registers")
    return Circuit(path.stem, n_qubits, gates, registers, design, tof, tcount)


def simulate(circuit):
    """Run the circuit on all 2^n inputs of register x.

    Returns a (n_qubits, 2^n) uint8 array: row q holds the final value of
    qubit q for each input, inputs in increasing order of their n-bit pattern
    (qubit x[0] is the least significant bit).
    """
    x = circuit.registers["x"]
    n_inputs = 1 << len(x)
    state = np.zeros((circuit.n_qubits, n_inputs), dtype=np.uint8)
    pattern = np.arange(n_inputs, dtype=np.int64)
    for bit, q in enumerate(x):
        state[q] = (pattern >> bit) & 1
    for kind, qs, _ in circuit.gates:
        if kind == "x":
            state[qs[0]] ^= 1
        elif kind == "cx":
            state[qs[1]] ^= state[qs[0]]
        else:
            state[qs[2]] ^= state[qs[0]] & state[qs[1]]
    return state


def register_value(state, qubits, signed=False):
    """Integer value of a register for every input (qubits[0] = least significant)."""
    value = np.zeros(state.shape[1], dtype=np.int64)
    for bit, q in enumerate(qubits):
        value |= state[q].astype(np.int64) << bit
    if signed:
        value -= (value >> (len(qubits) - 1) & 1) << len(qubits)
    return value


def toffoli_count(circuit):
    """Toffolis that cost a magic state: every ccx except measurement-based uncomputes and resets."""
    return sum(1 for kind, _, zero_t in circuit.gates if kind == "ccx" and not zero_t)


def count_qasm3(path):
    """Count gates in an OpenQASM 3 file: T and T-dagger gates, and measurements."""
    text = Path(path).read_text()
    t = len(re.findall(r"^\s*t\s+q\[", text, flags=re.M))
    tdg = len(re.findall(r"^\s*tdg\s+q\[", text, flags=re.M))
    meas = len(re.findall(r"measure", text))
    return {"t": t, "tdg": tdg, "t_count": t + tdg, "measurements": meas}
