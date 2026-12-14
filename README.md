# The Cost of Nonlinearity in Fault-Tolerant Quantum Neural Networks: open tools

This repository holds open code for checking the paper **"The Cost of Nonlinearity in Fault-Tolerant Quantum Neural Networks"** by M. Ahammad, T. Islam, M. S. U. Miah and M. M. Rahman (arXiv:2612.14542). It works with the data, models, results and circuits on Zenodo: [10.5281/zenodo.24948805](https://doi.org/10.5281/zenodo.24948805).

It provides two checks that anyone can run in seconds:

- **`scripts/verify_circuits.py`** verifies every released activation circuit independently of the compiler that built it. It simulates each circuit on all 2^n inputs and checks that the input is restored and every ancilla is clean. It counts the Toffolis that cost magic states, measures the error against the ideal sigmoid, tanh or ReLU, counts T gates in the explicit Clifford+T (OpenQASM 3) version, and compares the results with Table 1 of the paper.
- **`scripts/check_paper_numbers.py`** recomputes 23 headline numbers of the paper from the raw results.

> **The `ftqact` compiler** that generated the circuits and ran the experiments is not in this release yet. It will be added here when the authors publish it. Until then, the tools here check its outputs without using any of its code.

## Install

Python 3.8 or later, and NumPy:

```bash
git clone https://github.com/ahammadmejbah/The-Cost-of-Nonlinearity-in-Fault-Tolerant-Quantum-Neural-Networks
cd The-Cost-of-Nonlinearity-in-Fault-Tolerant-Quantum-Neural-Networks
pip install -r requirements.txt
```

Download `FTQNN_data` from [Zenodo](https://doi.org/10.5281/zenodo.24948805) and unzip it.

## Run

```bash
python scripts/verify_circuits.py path/to/FTQNN_data --csv reports/verification_results.csv
python scripts/check_paper_numbers.py path/to/FTQNN_data/results
python -m pytest tests        # 5 unit tests of the reader and simulator (needs pytest)
```

Both scripts print PASS, OK or FAIL for every check and exit with status 1 if any check fails.

## What the circuit check found

All 29 released circuits pass every check (`reports/verification_results.csv`):

- **Input and ancillas.** Every circuit restores its input register and returns every ancilla to 0 on all inputs. That is 16,384 inputs for n = 14 and 256 for n = 8.
- **Toffoli counts.** The number of Toffolis that cost a magic state equals the count in each file's header. The T-count of every OpenQASM 3 twin is exactly 4 × that number.
- **Agreement with Table 1.** For the 12 circuits at n = 14 that appear in Table 1, the Toffoli count and the maximum error over all inputs equal the paper's values. Two examples are DPWL-0 sigmoid (35 Toffolis, 1.894×10^-2) and exact-magnitude DPWL-SM sigmoid (424 Toffolis, 2.590×10^-4).
- **ReLU** is exact on all inputs.

The file `sigmoid_LUT_selectswap_MBU_n8.qasm` exists only in OpenQASM 3, because it uses mid-circuit measurements. The script reports its T-count (400) but does not simulate it.

## Number formats

These follow Sec. 3 of the paper. The input is an n-bit two's-complement register with f = n − 6 fractional bits, and qubit `x[0]` is the least significant bit. The output register is read as follows:

| Circuit | Output |
|---|---|
| ReLU | unsigned, f fractional bits |
| sigmoid (all designs) | unsigned, every bit fractional |
| tanh with an `out_sign` qubit (DPWL) | two's complement of (`out_sign`, `out`), with `out`'s width as fractional bits |
| tanh without one (hard and table circuits) | two's complement of `out`, width − 1 fractional bits |

## Layout

```
ftqnn_tools/    reader and bit-vector simulator for the released circuits (qasm.py),
                number formats and ideal functions (functions.py)
scripts/        verify_circuits.py, check_paper_numbers.py
tests/          unit tests
reports/        verification_results.csv, the output of verify_circuits.py
docs/           README_zenodo.md, the corrected README for the Zenodo record
```

## Licence

The code is under the MIT licence (`LICENSE`). The Zenodo data are under CC BY 4.0, and the datasets keep their original licences.

## How to cite

Please cite the paper and the data record (see `CITATION.cff`).
