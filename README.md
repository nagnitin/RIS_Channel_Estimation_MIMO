# RIS-Assisted MIMO Channel Estimation with Transfer Learning

<p align="center">
  <img src="https://img.shields.io/badge/MATLAB-R2022b%2B-blue?logo=mathworks&logoColor=white" />
  <img src="https://img.shields.io/badge/License-MIT-green" />
  <img src="https://img.shields.io/badge/Status-Research%20Code-orange" />
  <img src="https://img.shields.io/badge/Conference-EM3I%202027-blueviolet" />
</p>

---

> **Paper:** *SNR-Generalization Limits and Transfer Learning for LS-Initialized Deep Channel Estimation in RIS-Assisted MIMO Systems*
> Nag, N. R., Alam, N. T., Saikia, B., Das, D., Medhi, J. P., and Bhattacharjya, U.
> *EM3I 2027* — DOI / proceedings details to be updated upon publication.

---

## Overview

This repository contains the **complete MATLAB simulation code** for the above conference paper. The work empirically investigates two key questions in deep-learning-based channel estimation for **Reconfigurable Intelligent Surface (RIS)-assisted MIMO systems**:

1. **SNR Generalization** — How do classical (LS, LMMSE) and neural estimators (DNN, CNN, Autoencoder, ChannelNet-style SRCNN+DnCNN) behave across an SNR sweep of 0–30 dB?
2. **Transfer Learning** — How much target-domain training data is needed when adapting a pre-trained estimator between VehA and SUI-5 channel models?

### Key Findings
- SNR-agnostic neural estimators improve over LS only at 0 dB and do not outperform the LMMSE baseline in the evaluated SNR range.
- Transfer learning significantly reduces the amount of target-domain data needed for comparable performance versus training from scratch.
- Forward and reverse transfer pairs (VehA → SUI-5 and SUI-5 → VehA) show asymmetric generalization gaps.

---

## Repository Structure

```
RIS_ChannelNet_IEEE_Repository/
│
├── matlab_code/                        # Main experiment scripts (run in order)
│   ├── PHASE_1_DATA_AND_CLASSICAL_ESTIMATORS.m
│   ├── PHASE_2_NEURAL_ESTIMATORS_AND_SNR.m
│   ├── PHASE_3_TRANSFER_LEARNING.m
│   ├── PHASE_4_REVERSE_AND_ROBUSTNESS.m
│   ├── plot_snr_nmse_comparison.m      # Plot Fig. 2 from CSV (no training needed)
│   └── export_results_for_latex.m     # Export .mat results → CSV files
│
├── functions/                          # Shared MATLAB helper functions
│   ├── generate_SV_channel.m
│   ├── generate_VehA_channel.m
│   ├── generate_SUI5_channel.m
│   ├── complex_to_real_input.m
│   ├── compute_metrics.m
│   └── compute_QPSK_BER.m
│
├── data/                               # Pre-computed result CSVs (camera-ready values)
│   ├── table1_nmse_vs_snr.csv          # NMSE vs. SNR for 6 estimators
│   ├── table2_transfer_vs_scratch.csv  # Transfer vs. scratch NMSE comparison
│   └── table3_gap_fwd_rev.csv          # Forward/reverse transfer gap
│
├── results/                            # Generated .mat outputs (git-ignored)
├── checkpoints/                        # Trained network checkpoints (git-ignored)
├── docs/
│   └── CODE_REVIEW_AND_REPRODUCIBILITY.md
├── .gitignore
├── LICENSE
└── README.md
```

---

## Requirements

| Requirement | Details |
|---|---|
| **MATLAB** | R2022b or later (R2023b+ recommended) |
| **Toolbox** | Deep Learning Toolbox (for `dlnetwork`, `dlarray`, Adam optimizer) |
| **GPU** | Optional — experiments were designed for CPU; GPU accelerates training |
| **Python** | Not required |

---

## Quick Start

### Option A — Plot the SNR–NMSE figure only (no training required)

This is the fastest way to verify the data and reproduce Figure 2 from the pre-computed CSVs.

1. Open MATLAB and set the current folder to the **repository root**.
2. Run:

```matlab
run(fullfile('matlab_code', 'plot_snr_nmse_comparison.m'))
```

This validates the CSV, plots all six estimator curves, and saves the figure to `figures/`.

---

### Option B — Run the full experiment pipeline

Execute the four phases **in order**. Each phase depends on outputs from the previous one.

```matlab
run(fullfile('matlab_code', 'PHASE_1_DATA_AND_CLASSICAL_ESTIMATORS.m'))
run(fullfile('matlab_code', 'PHASE_2_NEURAL_ESTIMATORS_AND_SNR.m'))
run(fullfile('matlab_code', 'PHASE_3_TRANSFER_LEARNING.m'))
run(fullfile('matlab_code', 'PHASE_4_REVERSE_AND_ROBUSTNESS.m'))
```

| Phase | Script | Purpose | Output |
|---|---|---|---|
| 1 | `PHASE_1_DATA_AND_CLASSICAL_ESTIMATORS.m` | Generate RIS/SV, VehA, SUI-5 datasets; compute LS & LMMSE | `data/phase1_data.mat` |
| 2 | `PHASE_2_NEURAL_ESTIMATORS_AND_SNR.m` | Train DNN, CNN, Autoencoder, ChannelNet; evaluate vs. SNR | `results/phase2_results.mat`, `checkpoints/` |
| 3 | `PHASE_3_TRANSFER_LEARNING.m` | VehA pretraining → SUI-5 transfer-vs-scratch sweep | `results/phase3_results.mat`, `checkpoints/` |
| 4 | `PHASE_4_REVERSE_AND_ROBUSTNESS.m` | Reverse transfer (SUI-5 → VehA), pilot & impairment robustness | `results/phase4_results.mat`, `checkpoints/` |

After all phases complete, regenerate the CSVs with:

```matlab
run(fullfile('matlab_code', 'export_results_for_latex.m'))
```

> **Note:** This overwrites the files in `data/`. Back up the existing CSVs first if you want to preserve the camera-ready values for comparison.

---

## Data Files

| File | Description |
|---|---|
| `data/table1_nmse_vs_snr.csv` | NMSE at 0, 10, 20, 30 dB for LS, LMMSE, DNN, CNN, Autoencoder, ChannelNet |
| `data/table2_transfer_vs_scratch.csv` | Mean ± std NMSE for 5 target-set sizes, transfer vs. from-scratch |
| `data/table3_gap_fwd_rev.csv` | NMSE gap (transfer − scratch) for forward and reverse channel-model pairs |

> The distributed CSVs correspond to the camera-ready manuscript values and have **not** been independently regenerated by running the included pipeline. See [`docs/CODE_REVIEW_AND_REPRODUCIBILITY.md`](docs/CODE_REVIEW_AND_REPRODUCIBILITY.md) for details.

---

## Reproducibility Notice

> [!IMPORTANT]
> The MATLAB pipeline has **not yet been executed and validated end-to-end**. The distributed CSV files and reported values correspond to those submitted with the camera-ready manuscript — they are not evidence that the scripts as included will reproduce those values without modification. A static code review identified several potential issues (e.g., `dlnetwork` construction, layer freezing, dimension mismatches). Please read [`docs/CODE_REVIEW_AND_REPRODUCIBILITY.md`](docs/CODE_REVIEW_AND_REPRODUCIBILITY.md) before describing this code as fully reproducible or using it as a basis for new experiments.

---

## Citation

If you use this code or data in your work, please cite:

```bibtex
@inproceedings{nag2027ris,
  title     = {SNR-Generalization Limits and Transfer Learning for LS-Initialized
               Deep Channel Estimation in RIS-Assisted MIMO Systems},
  author    = {Nag, Nitin Ranjan and Alam, N. T. and Saikia, B. and
               Das, D. and Medhi, J. P. and Bhattacharjya, U.},
  booktitle = {Proceedings of EM3I 2027},
  year      = {2027},
  note      = {DOI to be updated upon publication}
}
```

---

## License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.
