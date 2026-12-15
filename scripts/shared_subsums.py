#!/usr/bin/env python3
"""Shared sub-sums in the linear layers of the paper's coherent networks.

For each of the 20 trained networks on Zenodo (fold 0, sigmoid, DPWL-0), this script
  1. quantises the weights as the paper does (8-bit integers, one power-of-two scale per layer)
     and checks that the number of CSD digits equals the paper's count (E22);
  2. runs the greedy search for shared sub-sums (cse/cse.cpp) on every layer;
  3. checks exactly that every neuron still computes the same weighted sum;
  4. reports adders before and after, the number of shared registers and their qubits, and an
     estimate of total Toffolis at the network's own average cost per adder (from E22);
  5. repeats this on the two-digit weights of E22, and sweeps the minimum number of uses of a
     shared sub-sum, which trades adders for registers.

Usage:
    python scripts/shared_subsums.py path/to/FTQNN_data [--skip-mnist]

Writes reports/shared_subsums.csv and reports/shared_subsums_sweep.csv.
Needs NumPy and a C++ compiler (g++), which builds cse/cse.cpp on first use.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ftqnn_tools import cse as C  # noqa: E402

INPUT_MAX = 2 ** 13     # first layer: 14-bit two's-complement inputs
HIDDEN_MAX = 2 ** 12 - 1  # later layers: 12-bit unsigned activation outputs
THRESHOLDS = [2, 3, 4, 6, 8, 12, 16]


def build_binary():
    return C.build_binary()


def network(data, ds, k, binary, topk, min_use):
    m = np.load(data / "models" / f"{ds}_sigmoid_fold0.npz")
    n_layers = (len(m.files) - 1) // 2
    digits, adders, patterns, qubits, exact = [], [], [], [], True
    for l in range(n_layers):
        Q = C.project(C.quantise(m[f"arr_{l}"]), k)
        terms = C.layer_terms(Q)
        P, after = C.run_cse(terms, Q.shape[0], binary, topk=topk, min_use=min_use)
        exact &= C.check_exact(Q, P, after)
        digits.append(sum(len(t) for t in terms))
        adders.append(sum(len(t) for t in after) + len(P))
        patterns.append(len(P))
        qubits.append(C.pattern_qubits(P, INPUT_MAX if l == 0 else HIDDEN_MAX))
    return digits, adders, patterns, qubits, exact


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("data", help="the FTQNN_data folder from Zenodo")
    ap.add_argument("--skip-mnist", action="store_true", help="leave out MNIST, whose first layer takes much longer")
    args = ap.parse_args()
    data = Path(args.data)
    e22 = json.loads((data / "results" / "e22_digit_budget.json").read_text())
    e15 = json.loads((data / "results" / "e15_network_resources.json").read_text())["datasets"]
    binary = build_binary()
    (ROOT / "reports").mkdir(exist_ok=True)

    rows, sweep = [], []
    for ds in e15:
        if ds == "mnist" and args.skip_mnist:
            continue
        topk = 256 if ds == "mnist" else 1
        for k in (None, 2):
            key = "inf" if k is None else str(k)
            digits, adders, patterns, qubits, exact = network(data, ds, k, binary, topk, 2)
            if sum(digits) != e22[ds][key]["digits"]:
                sys.exit(f"{ds}, k={key}: {sum(digits)} CSD digits, the paper has {e22[ds][key]['digits']}")
            lin, act, tot = (e22[ds][key][f] for f in ("linear", "activation", "toffoli"))
            weighted = lambda a: 2 * sum(a[:-1]) + a[-1]  # hidden layers are computed and reversed
            lin_after = lin / weighted(digits) * weighted(adders)
            rows.append({"dataset": ds, "weights": "8-bit" if k is None else "2 digits", "exact": exact,
                         "adders_before": sum(digits), "adders_after": sum(adders), "shared_registers": sum(patterns),
                         "adder_ratio": round(sum(digits) / sum(adders), 3),
                         "toffoli_before": tot, "toffoli_after_est": round(act + lin_after),
                         "toffoli_ratio_est": round(tot / (act + lin_after), 3),
                         "extra_qubits_max_layer": max(qubits),
                         "peak_qubits_paper": e15[ds]["rows"]["DPWL-0"].get("peak_logical_qubits", ""),
                         "accuracy": e22[ds][key]["acc"]})
            print(f"{ds:36s} {rows[-1]['weights']:8s} adders {sum(digits):6d} -> {sum(adders):6d} "
                  f"({rows[-1]['adder_ratio']:.2f}x), Toffolis ~{rows[-1]['toffoli_ratio_est']:.2f}x, "
                  f"+{max(qubits)} qubits, exact={exact}", flush=True)
        if ds != "mnist":
            for mu in THRESHOLDS:
                digits, adders, patterns, qubits, exact = network(data, ds, None, binary, 1, mu)
                lin, act, tot = (e22[ds]["inf"][f] for f in ("linear", "activation", "toffoli"))
                lin_after = lin / (2 * sum(digits[:-1]) + digits[-1]) * (2 * sum(adders[:-1]) + adders[-1])
                sweep.append({"dataset": ds, "min_use": mu, "exact": exact, "adders_after": sum(adders),
                              "toffoli_ratio_est": round(tot / (act + lin_after), 3),
                              "extra_qubits_max_layer": max(qubits),
                              "peak_qubits_paper": e15[ds]["rows"]["DPWL-0"].get("peak_logical_qubits", "")})

    for name, table in (("shared_subsums.csv", rows), ("shared_subsums_sweep.csv", sweep)):
        with open(ROOT / "reports" / name, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(table[0]))
            w.writeheader()
            w.writerows(table)
    bad = [r for r in rows + sweep if not r["exact"]]
    print(f"\n{len(rows)} network runs and {len(sweep)} sweep runs; {len(bad)} not exact")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
