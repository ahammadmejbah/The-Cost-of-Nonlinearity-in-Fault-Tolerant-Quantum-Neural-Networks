# Data for "The Cost of Nonlinearity in Fault-Tolerant Quantum Neural Networks"

Mejbah Ahammad (ORCID 0000-0002-8759-0589), Department of Computer Science,
American International University–Bangladesh. Contact: ahammadmejbah@aiub.edu

This record holds the data behind every table and figure of the paper: the 20 benchmark
datasets as used, the trained network weights, the raw experimental results, and the
verified circuits exported as OpenQASM.

## What is new in version 2 (16 December 2026)

Version 2 accompanies arXiv:2612.14542v2. Every file of version 1 is unchanged. Two folders and this README are new:

| Folder | What it holds |
|---|---|
| `results_v2/` | The linear-layer study of Sec. 5.7 (Table 5): `built_{rounding,exact}_m{8,2}.csv` for the 19 smaller networks built gate by gate in five variants, each simulated on its full fold-0 test set (all 304 builds exact, inputs restored and ancillas clean); `shared_subsums.csv` and `shared_subsums_sweep.csv` (adder counts of the shared sub-sum search); `verification_results.csv` (independent check of the 29 released circuits, Sec. 5.1). |
| `code/` | `ftqnn_tools-v2.0.0.zip`, a snapshot of the open tools that produced `results_v2/` (also on GitHub: https://github.com/ahammadmejbah/The-Cost-of-Nonlinearity-in-Fault-Tolerant-Quantum-Neural-Networks, release v2.0.0). |

## Contents


| Folder | What it holds |
|---|---|
| `datasets/` | The 20 benchmark datasets as used (PMLB tab-separated format, gzip): features, then the class label in the column `target`. |
| `models/` | Trained fold-0 networks (NumPy `.npz`), one per dataset and hidden activation (sigmoid, tanh): weight matrices `arr_0`–`arr_2`, biases `arr_3`–`arr_5`, hidden widths `hidden`. |
| `results/` | Raw results of experiments E1–E26 (JSON/CSV) and per-dataset cross-validation results (`e12_per_dataset/`). The results of E27–E34 are given in full in Tables 2, 6–10, 15 and 16 of the paper. |
| `circuits/openqasm3/` | Verified activation circuits in OpenQASM 3 with explicit Clifford+T gates and mid-circuit measurements. |
| `circuits/openqasm2/` | The same circuits in OpenQASM 2; measurement-based uncomputations are written as their unitary equivalent (`ccx`), as noted in each file header. |
| `results_v2/`, `code/` | New in version 2; see above. |
| `MANIFEST.sha256` | SHA-256 checksum of every file. |

## Results files and where they appear in the paper

| File | Paper |
|---|---|
| `e1_summary.json`, `e1_verification.csv` | Exhaustive verification of 152 circuit variants (Sec. 5.1) |
| `e2_scaling.*` | Cost scaling with input width |
| `e3_design_space.csv`, `e3_pareto_compiler.json` | Design space and compiler Pareto front |
| `e11c_sweep_palette_{sigmoid,tanh}.json` | Cost against target error at 16-bit input (Fig. 12) |
| `e11d_matched_palette_{sigmoid,tanh}.json` | Scaling at matched error (Fig. 23 and the table in Appendix B.2) |
| `e11_error_sweep.json`, `e11b_sweep_truncation.json` | Earlier sweeps without slope caps (superseded by e11c/e11d; kept for completeness) |
| `e12_per_dataset/`, `e12_stats.json` | 20-dataset accuracy study and equivalence statistics (Tables 3 and 14, Figs. 13 and 26) |
| `e13_qiskit_check.json` | Qiskit Aer cross-check of 27 circuits |
| `e14_gru.json` | GRU experiment (Sec. 5.5, Appendix B.3) |
| `e15_network_resources.json` | Whole-network resources and activation shares (Table 4, Fig. 14) |
| `e16_applications.json` | Grover search, amplitude-estimation cost per call and calibration (Fig. 24, Appendix B.4) |
| `e17_palette_gap.json` | Palette-cap analysis for DPWL-SM |
| `e18_single_table.json` | Single-activation comparison at n = 14 (Table 1, Fig. 11) |
| `e20_input_clipping.json` | Input saturation of the default 14-bit format, range [−32, 32) (Sec. 5.4) |
| `e21_symbolic_sweep.json`, `e21_symbolic_networks.json` | Proof over all measurement outcomes for the 45 sweep winners and the 19 complete networks |
| `e20b_clipping_effect.json` | Effect of input saturation on predictions |
| `e21_symbolic_networks_dpwl0.json` | The 19 networks built with DPWL-0 activations and proved for all outcomes |
| `e22_digit_budget.json` | Linear layers: weights limited to k non-zero CSD digits (Sec. 5.6) |
| `e23_qualtran_crosscheck.json` | Primitive costs against Qualtran (Table 12) |
| `e24_amplitude_compare.json` | Comparison with QSVT polynomial nonlinearities (Discussion) |
| `e25_runtime_sensitivity.json` | Surface-code runtime sensitivity (Table 13) |
| `e26_sm_cost_check.json` | Proposition 3 checked on every DPWL-SM sweep design (Table 11) |
| `e7_circuits.json`, `e7b_neuron_figure.json`, `e7c_gallery_panels.json` | Resource counts of the drawn circuits (Figs. 6, 10 and 16–22) |
| `e4_nn_accuracy.json`, `e5_end_to_end.json`, `e8_*.json`, `e9_cost20.json` | Earlier experiments, superseded by E12 and E15; kept for completeness |

## Datasets

All datasets were obtained through the Penn Machine Learning Benchmarks (PMLB) collection
(Olson et al., 2017; Romano et al., 2022) and are redistributed unchanged. Each keeps the
licence of its original source; please cite the original source when you use it.

| File | Dataset | Samples | Features | Classes | Original source | Licence |
|---|---|---|---|---|---|---|
| `breast_cancer_wisconsin_diagnostic.tsv.gz` | Breast Cancer Wisconsin (Diagnostic) | 569 | 30 | 2 | UCI | CC BY 4.0 |
| `credit_approval_australia.tsv.gz` | Statlog (Australian Credit Approval) | 690 | 15 | 2 | UCI | CC BY 4.0 |
| `credit_approval_germany.tsv.gz` | Statlog (German Credit Data) | 1000 | 20 | 2 | UCI | CC BY 4.0 |
| `heart_disease_cleveland.tsv.gz` | Heart Disease (Cleveland) | 303 | 13 | 2 | UCI | CC BY 4.0 |
| `ionosphere.tsv.gz` | Ionosphere | 351 | 34 | 2 | UCI | CC BY 4.0 |
| `iris.tsv.gz` | Iris | 150 | 4 | 3 | UCI | CC BY 4.0 |
| `letter.tsv.gz` | Letter Recognition | 20000 | 16 | 26 | UCI | CC BY 4.0 |
| `magic.tsv.gz` | MAGIC Gamma Telescope | 19020 | 10 | 2 | UCI | CC BY 4.0 |
| `mnist.tsv.gz` | MNIST handwritten digits | 70000 | 784 | 10 | LeCun, Cortes & Burges | CC BY-SA 3.0 |
| `optdigits.tsv.gz` | Optical Recognition of Handwritten Digits | 5620 | 64 | 10 | UCI | CC BY 4.0 |
| `pendigits.tsv.gz` | Pen-Based Recognition of Handwritten Digits | 10992 | 16 | 10 | UCI | CC BY 4.0 |
| `phoneme.tsv.gz` | Phoneme | 5404 | 5 | 2 | ELENA project (via KEEL/OpenML) | see source |
| `satimage.tsv.gz` | Statlog (Landsat Satellite) | 6435 | 36 | 6 | UCI | CC BY 4.0 |
| `segmentation.tsv.gz` | Image Segmentation | 2310 | 19 | 7 | UCI | CC BY 4.0 |
| `sonar.tsv.gz` | Connectionist Bench (Sonar, Mines vs. Rocks) | 208 | 60 | 2 | UCI | CC BY 4.0 |
| `spambase.tsv.gz` | Spambase | 4601 | 57 | 2 | UCI | CC BY 4.0 |
| `vehicle.tsv.gz` | Statlog (Vehicle Silhouettes) | 846 | 18 | 4 | UCI | CC BY 4.0 |
| `waveform_40.tsv.gz` | Waveform Database Generator (Version 2) | 5000 | 40 | 3 | UCI | CC BY 4.0 |
| `wine_recognition.tsv.gz` | Wine | 178 | 13 | 3 | UCI | CC BY 4.0 |
| `yeast.tsv.gz` | Yeast | 1479 | 8 | 9 | UCI | CC BY 4.0 |

The 5-fold cross-validation protocol, preprocessing and training settings are described in the paper
(Sec. 5.4 and Table 17, Appendix D).

## Licence

The results, trained models and circuit files in this record are released under the
Creative Commons Attribution 4.0 International licence (CC BY 4.0; see `LICENSE`).
The files in `datasets/` keep the licences of their original sources, listed above.
The code snapshot in `code/` is released under the MIT licence (the `LICENSE` file inside the zip).

## Checking the paper's numbers

`check_paper_numbers.py` (in the code repository) recomputes the paper's headline numbers from `results/` and prints PASS or FAIL for each.

## How to cite

Please cite the paper and this record (see `CITATION.cff`).
