<div align="center">

# The Cost of Nonlinearity in Fault-Tolerant Quantum Neural Networks

**Open tools that check every released circuit and headline number of the paper on every input, without using the compiler that built them**

[![arXiv](https://img.shields.io/badge/arXiv-2612.14542-b31b1b.svg)](https://arxiv.org/abs/2612.14542)
[![Data DOI](https://img.shields.io/badge/data%20DOI-10.5281%2Fzenodo.24948805-1682D4.svg)](https://doi.org/10.5281/zenodo.24948805)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Python 3.8+](https://img.shields.io/badge/python-3.8%2B-3776AB.svg)](requirements.txt)
[![Circuits verified](https://img.shields.io/badge/circuits%20verified-29%2F29-brightgreen.svg)](reports/verification_results.csv)
[![Paper numbers](https://img.shields.io/badge/paper%20numbers%20checked-23%2F23-brightgreen.svg)](scripts/check_paper_numbers.py)

[Mejbah Ahammad](https://orcid.org/0000-0002-8759-0589) · [Tashin Islam](https://orcid.org/0009-0004-6930-3314) · [Md. Saef Ullah Miah](https://orcid.org/0000-0003-4587-4636) · [M. Mostafizur Rahman](https://orcid.org/0000-0002-3788-1118)

American International University–Bangladesh

</div>

---

## Contents

- [The paper in one minute](#the-paper-in-one-minute)
- [What this repository does](#what-this-repository-does)
- [Quick start](#quick-start)
- [Verified circuits](#verified-circuits)
- [How the verifier works](#how-the-verifier-works)
- [Number formats](#number-formats)
- [Repository layout](#repository-layout)
- [Citation](#citation)
- [Licence](#licence)

## The paper in one minute

Running a neural network *coherently*, for example as the oracle of a Grover search or inside amplitude estimation, requires every activation to be a reversible Clifford+T circuit. The paper builds a precision-adaptive compiler that returns the cheapest such circuit for a target error, and a symbolic simulator that proves each circuit correct for all inputs and all mid-circuit measurement outcomes.

| Finding | Number |
|---|---|
| Sigmoid at 16-bit input, loose tolerances | **19–27 Toffolis** (DPWL-0) |
| Saving against a measurement-cleaned SELECT-SWAP table | **4.5–14×** fewer Toffolis |
| Accuracy on 20 benchmark datasets (5-fold cross-validation) | Equivalent to floating point within **±0.25 pp** |
| Activations' share of all Toffolis in 20 MLPs (median) | **1.5%** compiled, against 23.3% for the strongest table and 78.4% for unary tables |
| Activations' share in CNNs | **about 1%** compiled, against 16–75% for tables |
| CIFAR-10 CNN (53,760 activations) | **0.31%** of all Toffolis compiled, against 42% for unary tables |

The main finding is a shift of the bottleneck. Once activations are compiled, they are a few percent of the cost or less, and the cost of coherent inference lies in the linear layers and, in attention, the products of quantum registers.

## What this repository does

```mermaid
flowchart LR
    Z[("Zenodo record<br/>FTQNN_data")] --> C["circuits/<br/>29 OpenQASM 2<br/>25 OpenQASM 3"]
    Z --> R["results/<br/>raw results E1–E26"]
    C --> V["verify_circuits.py<br/>simulate all 2^n inputs"]
    R --> V
    R --> N["check_paper_numbers.py<br/>recompute 23 numbers"]
    V --> O1["29/29 circuits pass<br/>12 match Table 1 exactly"]
    N --> O2["23/23 numbers match<br/>the manuscript"]
```

| Tool | What it checks |
|---|---|
| [`scripts/verify_circuits.py`](scripts/verify_circuits.py) | Every released activation circuit on **every** input: the input is restored, every ancilla returns to 0, the Toffoli count matches the file, the Clifford+T version has exactly 4 T gates per Toffoli, and the error against the ideal sigmoid, tanh or ReLU equals Table 1 of the paper |
| [`scripts/check_paper_numbers.py`](scripts/check_paper_numbers.py) | 23 headline numbers of the paper, recomputed from the raw results: verification totals, Table 1, activation shares, whole-network savings, the 16-bit sweep and the two-digit weight budget |
| [`ftqnn_tools/`](ftqnn_tools) | A small reader and bit-vector simulator for reversible circuits, usable on its own |

> [!NOTE]
> The `ftqact` compiler that generated the circuits and ran the experiments is not in this release yet. The tools here check its outputs **independently**: they share no code with it.

## Quick start

```bash
# 1. Get the code
git clone https://github.com/ahammadmejbah/The-Cost-of-Nonlinearity-in-Fault-Tolerant-Quantum-Neural-Networks
cd The-Cost-of-Nonlinearity-in-Fault-Tolerant-Quantum-Neural-Networks
pip install -r requirements.txt

# 2. Get the data: download FTQNN_data from https://doi.org/10.5281/zenodo.24948805 and unzip it here

# 3. Verify every circuit (about one second)
python scripts/verify_circuits.py FTQNN_data --csv reports/verification_results.csv

# 4. Recompute the paper's headline numbers
python scripts/check_paper_numbers.py FTQNN_data/results

# 5. Run the unit tests
python -m pytest tests
```

Expected output of step 3 (shortened):

```text
circuit                            n qubits   Tof T(qasm3)    max err   mean err  checks
----------------------------------------------------------------------------------------
relu_n14                          14     39    13        -  0.000e+00  0.000e+00  OK
sigmoid_DPWL-0_n14                14    113    35      140  1.894e-02  1.640e-03  OK (= Table 1)
sigmoid_DPWL-SM_K2_t5_abs_n14     14   1053   424     1696  2.590e-04  1.178e-04  OK (= Table 1)
tanh_DPWL-0_n14                   14    112    35      140  3.788e-02  1.669e-03  OK (= Table 1)
...
29 of 29 circuits passed every check
```

Each script exits with status 1 if any check fails, so both can run in continuous integration.

## Verified circuits

The circuits at 14-bit input (f = 8 fractional bits), each simulated on all 16,384 inputs. The full list of 29, including the 8-bit circuits and the lookup tables, is in [`reports/verification_results.csv`](reports/verification_results.csv).

| Function | Design | Toffolis | T-count | Qubits | Max error | Table 1 |
|---|---|---:|---:|---:|---:|:---:|
| ReLU | reference | 13 | – | 39 | exact | ✓ |
| sigmoid | HardSigmoid | 12 | 48 | 45 | 1.19×10⁻¹ | ✓ |
| sigmoid | DPWL-0 | 35 | 140 | 113 | 1.89×10⁻² | ✓ |
| sigmoid | DPWL-SM (K=1, t=2) | 78 | 312 | 216 | 7.71×10⁻³ | ✓ |
| sigmoid | DPWL-SM (K=2, t=2) | 131 | 524 | 365 | 2.21×10⁻³ | ✓ |
| sigmoid | DPWL-SM (K=2, t=3) | 258 | 1,032 | 722 | 1.02×10⁻³ | ✓ |
| sigmoid | DPWL-SM (K=2, t=5, exact \|x\|) | 424 | 1,696 | 1,053 | 2.59×10⁻⁴ | ✓ |
| tanh | HardTanh | 12 | 48 | 43 | 2.38×10⁻¹ | ✓ |
| tanh | DPWL-0 | 35 | 140 | 112 | 3.79×10⁻² | ✓ |
| tanh | DPWL-SM (K=1, t=2) | 72 | 288 | 198 | 1.59×10⁻² | ✓ |
| tanh | DPWL-SM (K=2, t=2) | 116 | 464 | 320 | 4.91×10⁻³ | ✓ |
| tanh | DPWL-SM (K=2, t=3) | 292 | 1,168 | 824 | 2.53×10⁻³ | ✓ |
| tanh | DPWL-SM (K=2, t=5, exact \|x\|) | 509 | 2,036 | 1,277 | 4.14×10⁻⁴ | ✓ |

"Qubits" is the register size in the released file, before qubit reuse. ✓ means the Toffoli count and the maximum error equal Table 1 of the paper.

## How the verifier works

The OpenQASM 2 files contain only X, CNOT and Toffoli gates. Measurement-based uncomputations are written there as their unitary equivalent, a Toffoli marked as costing 0 T gates. Each file is therefore a reversible classical circuit, and the verifier:

1. **Reads** the circuit, its register layout and the counts stated in its header.
2. **Simulates** it on all 2^n inputs at once, holding one bit vector per qubit. This takes under a second even for the largest circuit, which has 1,277 qubits.
3. **Checks** that register `x` holds its starting value and that every qubit outside `x` and the output is 0 again.
4. **Counts** the Toffolis that cost a magic state, which excludes measurement-based uncomputes and resets. It compares this count with the header and with the T gates of the explicit Clifford+T file in `openqasm3/`.
5. **Decodes** the output register in the paper's fixed-point format and measures the error against the ideal function.
6. **Compares** the Toffoli count and the maximum error with Table 1 of the paper (`results/e18_single_table.json`).

The phases of the measurement-based version are proved in the paper by its symbolic simulator, which is not part of this check. The one file that exists only in OpenQASM 3, `sigmoid_LUT_selectswap_MBU_n8.qasm`, is counted (400 T gates) but not simulated.

## Number formats

These follow Sec. 3 of the paper. The input is an n-bit two's-complement register with f = n − 6 fractional bits, and qubit `x[0]` is the least significant bit.

| Circuit | How the output register is read |
|---|---|
| ReLU | unsigned, f fractional bits |
| sigmoid (all designs) | unsigned, every bit fractional |
| tanh with an `out_sign` qubit (DPWL designs) | two's complement of (`out_sign`, `out`), with `out`'s width as fractional bits |
| tanh without one (hard and table circuits) | two's complement of `out`, with width − 1 fractional bits |

## Repository layout

```text
.
├── ftqnn_tools/
│   ├── qasm.py              # reader and bit-vector simulator for reversible circuits
│   └── functions.py         # number formats and ideal functions
├── scripts/
│   ├── verify_circuits.py   # checks all released circuits on every input
│   └── check_paper_numbers.py
├── tests/
│   └── test_qasm.py         # 5 unit tests
├── reports/
│   └── verification_results.csv
├── docs/
│   └── README_zenodo.md     # README of the Zenodo data record
├── CITATION.cff
├── LICENSE
└── requirements.txt
```

## Citation

If you use this code or the data, please cite the paper and the data record:

```bibtex
@article{ahammad2026cost,
  title   = {The Cost of Nonlinearity in Fault-Tolerant Quantum Neural Networks},
  author  = {Ahammad, Mejbah and Islam, Tashin and Miah, Md. Saef Ullah and Rahman, M. Mostafizur},
  journal = {arXiv preprint arXiv:2612.14542},
  year    = {2026}
}

@dataset{ahammad2026data,
  title     = {Data for: The Cost of Nonlinearity in Fault-Tolerant Quantum Neural Networks},
  author    = {Ahammad, Mejbah},
  publisher = {Zenodo},
  version   = {1.0},
  doi       = {10.5281/zenodo.24948805},
  year      = {2026}
}
```

GitHub also offers these as "Cite this repository", from [`CITATION.cff`](CITATION.cff).

## Licence

The code is released under the [MIT licence](LICENSE). The data on Zenodo are under CC BY 4.0, and each benchmark dataset keeps the licence of its original source.

For questions, contact the corresponding author at [ahammadmejbah@aiub.edu](mailto:ahammadmejbah@aiub.edu).
