"""Unit tests for the circuit reader and simulator. Run with: python -m pytest tests"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ftqnn_tools import read_qasm2, register_value, simulate, toffoli_count  # noqa: E402

# A two-bit AND computed into out, with a scratch copy made by a temporary AND
# and removed by a measurement-based uncompute (written as its unitary ccx).
TINY = """OPENQASM 2.0;
include "qelib1.inc";
// TEST: 2 Toffoli (temporary AND), T-count 8
qreg q[4];
// register x: q[0..1]
// register out: q[2..2]
ccx q[0],q[1],q[3];
cx q[3],q[2];
ccx q[0],q[1],q[3]; // uncompute (measurement-based, 0 T)
x q[0];
x q[0];
ccx q[0],q[1],q[2];
ccx q[0],q[1],q[2]; // uncompute (measurement-based, 0 T)
"""


def write(tmp_path, text, name="relu_test.qasm"):
    path = tmp_path / name
    path.write_text(text)
    return path


def test_reads_header_and_registers(tmp_path):
    c = read_qasm2(write(tmp_path, TINY))
    assert c.n_qubits == 4
    assert c.registers == {"x": [0, 1], "out": [2]}
    assert c.toffoli_header == 2 and c.t_count_header == 8
    assert len(c.gates) == 7


def test_counts_only_toffolis_that_cost_t_gates(tmp_path):
    c = read_qasm2(write(tmp_path, TINY))
    assert toffoli_count(c) == 2


def test_simulates_and_on_all_inputs(tmp_path):
    c = read_qasm2(write(tmp_path, TINY))
    s = simulate(c)
    assert np.array_equal(register_value(s, c.registers["x"]), np.arange(4))   # input restored
    assert np.array_equal(s[2], np.array([0, 0, 0, 1], dtype=np.uint8))         # AND of the two bits
    assert not s[3].any()                                                      # scratch qubit clean


def test_signed_register_value():
    state = np.array([[1, 0, 1, 1], [1, 1, 0, 1], [1, 0, 0, 1]], dtype=np.uint8)  # 3-bit patterns 7, 2, 1, 7
    assert register_value(state, [0, 1, 2]).tolist() == [7, 2, 1, 7]
    assert register_value(state, [0, 1, 2], signed=True).tolist() == [-1, 2, 1, -1]


def test_rejects_unknown_gates(tmp_path):
    bad = TINY.replace("x q[0];\nx q[0];", "h q[0];")
    try:
        read_qasm2(write(tmp_path, bad))
    except ValueError as err:
        assert "unsupported line" in str(err)
    else:
        raise AssertionError("an H gate should be refused")
