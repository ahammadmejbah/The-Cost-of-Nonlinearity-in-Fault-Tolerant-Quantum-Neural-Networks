#!/usr/bin/env python3
"""Verify the released activation circuits independently of the compiler that built them.

For every OpenQASM 2 circuit in FTQNN_data/circuits/openqasm2 this script
  1. simulates it on all 2^n basis inputs (X, CNOT and Toffoli only),
  2. checks that the input register is restored and every ancilla returns to 0,
  3. counts the Toffolis that cost a magic state and compares them with the file header,
  4. measures the maximum and mean error of the output against the ideal function,
  5. counts T gates in the matching OpenQASM 3 file (explicit Clifford+T) and checks T = 4 x Toffoli,
  6. if a results folder is given, compares errors and Toffolis with Table 1 of the paper (e18).

Usage:
    python scripts/verify_circuits.py path/to/FTQNN_data [--csv verification.csv]

Exit status 1 if any check fails.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ftqnn_tools import count_qasm3, read_qasm2, simulate, toffoli_count  # noqa: E402
from ftqnn_tools.functions import IDEAL, decode, function_of  # noqa: E402


def table1(results):
    """Table 1 of the paper (n = 14), keyed by (function, design)."""
    path = Path(results) / "e18_single_table.json"
    if not path.exists():
        return {}
    data = json.loads(path.read_text())
    return {(fn, r["design"]): r for fn in ("sigmoid", "tanh") for r in data.get(fn, [])}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("data", help="the FTQNN_data folder from Zenodo (holds circuits/ and results/)")
    ap.add_argument("--csv", help="write one row per circuit to this CSV file")
    args = ap.parse_args()

    data = Path(args.data)
    q2 = sorted((data / "circuits" / "openqasm2").glob("*.qasm"))
    q3dir = data / "circuits" / "openqasm3"
    paper = table1(data / "results")
    if not q2:
        sys.exit(f"no circuits found in {data / 'circuits' / 'openqasm2'}")

    rows, failures = [], 0
    header = f"{'circuit':32s} {'n':>3s} {'qubits':>6s} {'Tof':>5s} {'T(qasm3)':>8s} {'max err':>10s} {'mean err':>10s}  checks"
    print(header)
    print("-" * len(header))
    for path in q2:
        c = read_qasm2(path)
        s = simulate(c)
        n = len(c.registers["x"])
        fn = function_of(c.name)

        restored = bool(np.array_equal(s[c.registers["x"]],
                                       simulate_inputs(c, n)))
        kept = set(c.registers["x"]) | set(c.registers["out"]) | set(c.registers.get("out_sign", []))
        ancillas = [q for q in range(c.n_qubits) if q not in kept]
        clean = bool((s[ancillas] == 0).all())

        tof = toffoli_count(c)
        tof_ok = tof == c.toffoli_header and 4 * tof == c.t_count_header

        x, y = decode(c, s)
        err = np.abs(y - IDEAL[fn](x))
        max_err, mean_err = float(err.max()), float(err.mean())
        if fn == "relu":
            exact_ok = max_err == 0.0
        else:
            exact_ok = True

        q3 = q3dir / path.name
        t3 = count_qasm3(q3)["t_count"] if q3.exists() else None
        t3_ok = t3 is None or t3 == 4 * tof

        ref = paper.get((fn, c.design)) if n == 14 else None
        paper_ok = True
        if ref is not None:
            paper_ok = ref["toffoli"] == tof and abs(ref["max_err"] - max_err) <= 1e-9

        checks = {"input restored": restored, "ancillas clean": clean, "Toffoli = header": tof_ok,
                  "T(qasm3) = 4 x Toffoli": t3_ok, "ReLU exact": exact_ok, "matches Table 1": paper_ok}
        bad = [k for k, ok in checks.items() if not ok]
        failures += bool(bad)
        notes = "OK" if not bad else "FAIL: " + ", ".join(bad)
        if ref is not None and not bad:
            notes += " (= Table 1)"
        print(f"{c.name:32s} {n:3d} {c.n_qubits:6d} {tof:5d} {str(t3) if t3 is not None else '-':>8s} "
              f"{max_err:10.3e} {mean_err:10.3e}  {notes}")
        rows.append({"circuit": c.name, "design": c.design, "function": fn, "n": n, "qubits": c.n_qubits,
                     "toffoli": tof, "toffoli_header": c.toffoli_header, "t_count_qasm3": t3,
                     "max_err": max_err, "mean_err": mean_err, "input_restored": restored,
                     "ancillas_clean": clean, "table1_toffoli": ref["toffoli"] if ref else None,
                     "table1_max_err": ref["max_err"] if ref else None, "passed": not bad})

    # OpenQASM 3 files with no OpenQASM 2 twin (the SELECT-SWAP table with
    # measurement-based clean-up): report their T-count; there is nothing to compare it with.
    names2 = {p.name for p in q2}
    for q3 in sorted(q3dir.glob("*.qasm")):
        if q3.name not in names2:
            t3 = count_qasm3(q3)
            print(f"{q3.stem:32s} OpenQASM 3 only: T-count {t3['t_count']} "
                  f"({t3['t_count'] / 4:g} Toffolis), {t3['measurements']} measurements; not simulated")

    if args.csv:
        with open(args.csv, "w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print(f"\n{len(rows) - failures} of {len(rows)} circuits passed every check")
    return 1 if failures else 0


def simulate_inputs(circuit, n):
    """The bits that register x must hold at the end: its starting pattern."""
    pattern = np.arange(1 << n, dtype=np.int64)
    return np.array([(pattern >> b) & 1 for b in range(n)], dtype=np.uint8)


if __name__ == "__main__":
    sys.exit(main())
