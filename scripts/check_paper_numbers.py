#!/usr/bin/env python3
"""Recompute the paper's headline numbers from the raw results on Zenodo.

Paper: "The Cost of Nonlinearity in Fault-Tolerant Quantum Neural Networks"
Data:  https://doi.org/10.5281/zenodo.24948805

Usage:
    python scripts/check_paper_numbers.py path/to/FTQNN_data/results

Needs Python 3.8+ and NumPy. Each check prints PASS or FAIL beside the value
that the paper states. The exit status is 1 if any check fails.
"""
import json
import sys
from pathlib import Path

import numpy as np

FAILS = []


def check(label, got, want, tol=0.0):
    ok = abs(got - want) <= tol
    if not ok:
        FAILS.append(label)
    print(f"{'PASS' if ok else 'FAIL'}  {label}: data {got:g}, paper {want:g}")


def main(results):
    R = Path(results)
    load = lambda name: json.loads((R / name).read_text())

    # E1: exhaustive verification (Sec. 5.1)
    e1 = load("e1_summary.json")
    check("E1 circuits verified", e1["circuits_verified"], 152)
    check("E1 basis inputs", e1["total_basis_inputs_simulated"], 2_465_792)
    check("E1 mismatches", e1["total_mismatches"], 0)

    # E18: single activations at n = 14 (Table 1)
    sig = {r["design"]: r for r in load("e18_single_table.json")["sigmoid"]}
    check("Table 1 DPWL-0 Toffolis", sig["DPWL-0"]["toffoli"], 35)
    check("Table 1 DPWL-0 max error", sig["DPWL-0"]["max_err"], 1.89e-2, 5e-5)
    check("Table 1 DPWL-SM(K=2,t=5,abs) Toffolis", sig["DPWL-SM(K=2,t=5,abs)"]["toffoli"], 424)

    # E15: activation share of all Toffolis in the 20 networks (Sec. 5.6)
    ds = load("e15_network_resources.json")["datasets"]
    rows = lambda a: [v["rows"][a] for v in ds.values()]
    for act, want in [("LUT (unary)", 78.4), ("LUT (SELECT-SWAP, MBU)", 23.3),
                      ("PWL-QROM", 10.3), ("DPWL-SM(K=2,t=2)", 7.1), ("DPWL-0", 1.5)]:
        med = np.median([r["share"] for r in rows(act)]) * 100
        check(f"median activation share, {act} (%)", round(med, 1), want)
    tot = lambda a: np.array([r["total_toffoli"] for r in rows(a)])
    vs_unary = tot("LUT (unary)") / tot("DPWL-0")
    vs_sswap = tot("LUT (SELECT-SWAP, MBU)") / tot("DPWL-0")
    check("whole-network saving vs unary, median (x)", round(np.median(vs_unary), 1), 4.6)
    check("whole-network saving vs unary, max (x)", round(vs_unary.max(), 1), 9.8)
    check("whole-network saving vs SELECT-SWAP, median (x)", round(np.median(vs_sswap), 2), 1.28)
    check("whole-network saving vs SELECT-SWAP, max (x)", round(vs_sswap.max(), 2), 1.70)

    # E22: two-digit weight budget (Sec. 5.6)
    e22 = {k: v for k, v in load("e22_digit_budget.json").items() if k != "_summary"}
    red = [v["inf"]["toffoli"] / v["2"]["toffoli"] for v in e22.values()]
    dacc = [(v["2"]["acc"] - v["inf"]["acc"]) * 100 for v in e22.values()]
    check("k=2 Toffoli reduction, median (x)", round(np.median(red), 2), 1.21)
    check("k=2 worst accuracy change (pp)", round(min(dacc), 2), -0.88)
    check("k=2 networks losing at most 0.5 pp", sum(d >= -0.5 for d in dacc), 18)

    # E11c: compiler's choice against the SELECT-SWAP table at 16-bit input (Sec. 5.3)
    for act, lo, hi in [("sigmoid", 4.5, 10), ("tanh", 4.9, 14)]:
        sweep = load(f"e11c_sweep_palette_{act}.json")[act]
        ratios = []
        for r in sweep:
            best = min(r[f]["toffoli"] for f in ("DPWL-0", "DPWL-SM", "PWL-QROM") if r.get(f))
            ratios.append(r["table"]["selectswap_mbu"] / best)
        check(f"{act} sweep, min ratio to SELECT-SWAP (x)", round(min(ratios), 1), lo)
        check(f"{act} sweep, max ratio to SELECT-SWAP (x)", round(max(ratios)), hi)

    # E12: spread of floating-point accuracy across folds (Sec. 5.4)
    st = load("e12_stats.json")
    check("median fold-to-fold SD (pp)", round(st["float_fold_sd_pp_median"], 2), 1.29)

    print(f"\n{len(FAILS)} check(s) failed" if FAILS else "\nAll checks passed")
    return 1 if FAILS else 0


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    sys.exit(main(sys.argv[1]))
