#!/usr/bin/env python3
"""Build the paper's coherent networks gate by gate, with and without lifting and shared sub-sums.

For each trained network on Zenodo (fold 0, sigmoid, DPWL-0) this script
  1. rebuilds the fold-0 test set (stratified 5-fold split with seed 0, training-fold median
     imputation and standardisation) and encodes it in the 14-bit input format (f = 8);
  2. builds the complete coherent network from X, CNOT and Toffoli gates (ftqnn_tools/build.py):
     Gidney adders for the CSD digits, the clamp, the released DPWL-0 circuit, and the Bennett
     reversal of the hidden layers, in four variants:
       original      one adder per CSD digit,
       lift          in-place lifting steps first (cse/lift.cpp),
       lift+share    lifting, then shared sub-sum registers used at least m times,
       share         shared sub-sum registers alone;
     with exact accumulators (default) or, with --rounding, in the paper's arithmetic, where each
     term is rounded down as it is added and the expected error is added to the bias;
  3. simulates every gate on all test inputs and checks the logits against a bit-exact integer
     reference of that build, that the inputs are restored and that every ancilla is returned clean;
  4. counts Toffolis by part and the peak number of logical qubits, and compares the original
     with ftqact's count for the same network (E21).

Usage:
    python scripts/build_networks.py path/to/FTQNN_data [--rounding] [--m 8] [--datasets iris phoneme]

Writes reports/<--out> (default built_networks.csv).
"""
import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ftqnn_tools import build as B  # noqa: E402
from ftqnn_tools import cse as C  # noqa: E402


def fold0(data, ds):
    df = pd.read_csv(data / "datasets" / f"{ds}.tsv.gz", sep="\t")
    y = df["target"].to_numpy()
    X = df.drop(columns=["target"]).to_numpy(dtype=float)
    _, y = np.unique(y, return_inverse=True)
    train, test = next(StratifiedKFold(5, shuffle=True, random_state=0).split(X, y))
    med = np.nanmedian(X[train], axis=0)
    X = np.where(np.isnan(X), med, X)
    mu, sd = X[train].mean(0), X[train].std(0)
    sd[sd == 0] = 1.0
    return (X[test] - mu) / sd, y[test]


def float_accuracy(m, Z, y):
    n = (len(m.files) - 1) // 2
    h = Z
    for l in range(n):
        h = h @ m[f"arr_{l}"] + m[f"arr_{n + l}"]
        if l < n - 1:
            h = 1 / (1 + np.exp(-h))
    return float((h.argmax(1) == y).mean())


def plans(m, variant, mu, cse_bin, lift_bin, acc_frac=None):
    n = (len(m.files) - 1) // 2
    out = []
    for l in range(n):
        W = m[f"arr_{l}"]
        S = math.ceil(math.log2(np.abs(W).max() / 127))
        out.append(B.plan_layer(C.quantise(W), m[f"arr_{n + l}"], S, 8 if l == 0 else 12,
                                None, None, variant, mu, cse_bin, lift_bin, hidden=l < n - 1,
                                acc_frac=acc_frac))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("data", help="the FTQNN_data folder from Zenodo")
    ap.add_argument("--datasets", nargs="*", help="default: the 19 networks other than MNIST")
    ap.add_argument("--m", type=int, default=8, help="minimum uses of a shared sub-sum (default 8)")
    ap.add_argument("--max-test", type=int, default=0, help="simulate at most this many test inputs")
    ap.add_argument("--rounding", action="store_true",
                    help="round each term down as it is added, into accumulators with 8 fractional bits, "
                         "with the expected error added to the bias (the paper's arithmetic); "
                         "default: exact accumulators")
    ap.add_argument("--out", default="built_networks.csv", help="file name in reports/")
    args = ap.parse_args()
    data = Path(args.data)
    e21 = json.loads((data / "results" / "e21_symbolic_networks_dpwl0.json").read_text())["networks"]
    e15 = json.loads((data / "results" / "e15_network_resources.json").read_text())["datasets"]
    e22 = json.loads((data / "results" / "e22_digit_budget.json").read_text())
    act = B.Activation(data / "circuits" / "openqasm2" / "sigmoid_DPWL-0_n14.qasm")
    cse_bin, lift_bin = C.build_binary(), C.build_lift_binary()
    names = args.datasets or [d for d in e15 if d != "mnist"]
    rows = []
    (ROOT / "reports").mkdir(exist_ok=True)
    for ds in names:
        m = np.load(data / "models" / f"{ds}_sigmoid_fold0.npz")
        Z, y = fold0(data, ds)
        if args.max_test:
            Z, y = Z[:args.max_test], y[:args.max_test]
        X0 = np.clip(np.round(Z * 256), -8192, 8191).astype(np.int64).T
        e = 8 if args.rounding else None
        base = None
        for variant in ("original", "lift", "lift+share", "share"):
            t0 = time.time()
            L = plans(m, variant, args.m, cse_bin, lift_bin, e)
            ref = B.reference(L, act, X0)          # each variant against its own bit-exact reference
            if base is None:
                base = ref
            r = B.run_network(L, act, X0)
            exact = bool((r["logits"] == ref).all())
            acc = float((np.argmax(r["logits"].astype(float), axis=0) == y).mean())
            row = {"dataset": ds, "variant": variant, "min_use": args.m if "share" in variant else "",
                   "arithmetic": "rounding" if args.rounding else "exact",
                   "same_logits_as_original": bool((ref == base).all()),
                   "test_inputs": len(y), "logits_exact": exact, "inputs_restored": r["restored"],
                   "ancillas_clean": r["clean"], "accuracy_built": round(acc, 4),
                   "accuracy_paper_dpwl0": round(e22[ds]["inf"]["acc"], 4),
                   "accuracy_float": round(float_accuracy(m, Z, y), 4),
                   "toffoli": r["toffoli"], "peak_qubits": r["peak_qubits"],
                   "toffoli_ftqact": e21[ds]["toffoli_built"], "peak_qubits_ftqact": e21[ds]["peak_qubits"],
                   **{f"toffoli_{k.replace(' ', '_')}": v for k, v in sorted(r["counts"].items())},
                   "seconds": round(time.time() - t0, 1)}
            rows.append(row)
            print(f"{ds:34s} {variant:10s} Toffolis {r['toffoli']:8d}  qubits {r['peak_qubits']:6d}  "
                  f"exact={exact} restored={r['restored']} clean={r['clean']} acc={acc:.4f}  "
                  f"({row['seconds']}s)", flush=True)
    keys = sorted({k for r in rows for k in r}, key=lambda k: list(rows[0]).index(k) if k in rows[0] else 99)
    with open(ROOT / "reports" / args.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    bad = [r for r in rows if not (r["logits_exact"] and r["inputs_restored"] and r["ancillas_clean"])]
    print(f"\n{len(rows)} builds; {len(bad)} failed a check")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
