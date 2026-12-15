# Changelog

## 2.0.0 (16 December 2026), with arXiv:2612.14542v2

**Added**
- `ftqnn_tools/build.py` builds and simulates whole coherent networks gate by gate. It builds:
  - Gidney adders;
  - the clamp;
  - the released DPWL-0 circuit;
  - the Bennett reversal;
  - shared sub-sum registers and in-place lifting steps.

  It has two arithmetics: exact accumulators, and the paper's term-by-term rounding with a bias correction.
- `scripts/build_networks.py` builds the 19 smaller networks in five variants and checks every build on its full test set: bit-exact logits, inputs restored, every ancilla clean. All 304 builds pass.
- `reports/built_{rounding,exact}_m{8,2}.csv` hold the per-network results.
- Shared sub-sums: `cse/cse.cpp`, `ftqnn_tools/cse.py` and `scripts/shared_subsums.py` (adder counts).
- In-place lifting steps: `cse/lift.cpp`.
- Tests: `tests/test_cse.py` and `tests/test_build.py`. There are 15 tests in all.

**Removed**
- The first lifting estimate (`scripts/lifting.py`, `reports/lifting.csv`). The gate-level builds supersede it.

## 1.0.0

- The QASM reader and bit-vector simulator, `verify_circuits.py` (29/29 circuits) and `check_paper_numbers.py` (23/23 numbers).
