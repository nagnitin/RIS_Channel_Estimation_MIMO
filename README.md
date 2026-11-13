# SNR-Generalization Limits and Transfer Learning for RIS-Assisted MIMO Channel Estimation

MATLAB and IEEE LaTeX project for the accepted conference paper:

> **SNR-Generalization Limits and Transfer Learning for LS-Initialized Deep Channel Estimation in RIS-Assisted MIMO Systems**

The repository contains the manuscript source, the camera-ready PDF, MATLAB experiment scripts, helper functions, the CSV result files used by the manuscript figures, and the figure assets.

> [!IMPORTANT]
> **Reproducibility status:** The MATLAB experiment pipeline in this repository has not yet been executed and validated end-to-end. The CSV files and the camera-ready figures currently correspond to the values distributed with the manuscript; they are not evidence that the included MATLAB scripts have regenerated those values. A static code review also identified several potential MATLAB execution and implementation issues. Read [`docs/CODE_REVIEW_AND_REPRODUCIBILITY.md`](docs/CODE_REVIEW_AND_REPRODUCIBILITY.md) before describing the code as fully reproducible or relying on it for new experiments.

## Repository contents

```text
.
├── README.md
├── IEEEtran.cls
├── main.tex
├── paper/
│   └── camera_ready.pdf
├── matlab_code/
│   ├── PHASE_1_DATA_AND_CLASSICAL_ESTIMATORS.m
│   ├── PHASE_2_NEURAL_ESTIMATORS_AND_SNR.m
│   ├── PHASE_3_TRANSFER_LEARNING.m
│   ├── PHASE_4_REVERSE_AND_ROBUSTNESS.m
│   ├── plot_snr_nmse_comparison.m
│   └── export_results_for_latex.m
├── functions/
│   ├── generate_SV_channel.m
│   ├── generate_VehA_channel.m
│   ├── generate_SUI5_channel.m
│   ├── complex_to_real_input.m
│   ├── compute_metrics.m
│   └── compute_QPSK_BER.m
├── data/
│   ├── table1_nmse_vs_snr.csv
│   ├── table2_transfer_vs_scratch.csv
│   └── table3_gap_fwd_rev.csv
├── figures/
│   ├── fig1_pipeline.tex / .pdf
│   ├── fig_snr_nmse_comparison.pdf / .eps / .png
│   ├── fig3_transfer_vs_scratch.tex / .pdf
│   └── fig4_reverse_gap.tex / .pdf
├── results/       # Generated .mat experiment outputs; not included in Git
├── checkpoints/   # Generated trained-network checkpoints; not included in Git
└── docs/
    └── CODE_REVIEW_AND_REPRODUCIBILITY.md
```

The helper `.m` files are grouped in `functions/` for clarity. The four phase scripts have been given a small repository-root bootstrap so their relative `data/`, `results/`, `figures/` and `checkpoints/` paths resolve from the repository root. The experiment logic and reported result values have not been changed as part of this packaging work.

## Research overview

The paper empirically studies two questions for deep-learning channel estimation in a simulated RIS-assisted MIMO setting:

1. How LS, LMMSE and neural estimators behave over an SNR sweep from 0 to 30 dB.
2. How much target-domain training data is needed when adapting a ChannelNet-style estimator between the VehA and SUI-5 channel models.

The evaluated estimators are LS, LMMSE, DNN, CNN, autoencoder and an LS-initialized ChannelNet-style SRCNN+DnCNN estimator. The principal setup uses a 64-coefficient effective channel, an 8 × 8 RIS representation and block pilots. The paper reports that the SNR-agnostic neural estimators improve over LS only at 0 dB and do not outperform the LMMSE baseline in the evaluated SNR range. The transfer-learning study reports three-seed descriptive results for forward and reverse channel-model/SNR pairs.

All conclusions are bounded by the simulated configurations and limitations described in the paper. The project does not contain real-world RIS measurements or hardware validation.

## Quick start: regenerate the SNR–NMSE figure

This is the simplest workflow and does **not** train neural networks. It plots the six estimator series stored in `data/table1_nmse_vs_snr.csv` and writes vector and raster copies of the figure.

1. Open MATLAB.
2. Set the current folder to the repository root.
3. Run:

```matlab
run(fullfile('matlab_code', 'plot_snr_nmse_comparison.m'))
```

The script validates the CSV dimensions, SNR grid and values against the values encoded in the plotting script. It writes:

- `figures/fig_snr_nmse_comparison.pdf` — vector PDF for LaTeX.
- `figures/fig_snr_nmse_comparison.eps` — vector EPS.
- `figures/fig_snr_nmse_comparison.png` — 300-DPI preview.

This plotting script does not run the experiments and does not update the CSV data.

## MATLAB environment

The neural-estimator phases use MATLAB Deep Learning Toolbox APIs, including `dlnetwork`, `dlarray`, automatic differentiation and Adam updates. The original project notes specify MATLAB R2022b or later and recommend a newer release (R2023b+). Treat that as a starting point rather than a verified compatibility guarantee; the complete scripts still require execution testing in the MATLAB release you intend to use.

A GPU is not required by the paper's described CPU setup, although training may take substantially longer on CPU. The full transfer-learning sweeps can be computationally expensive. No Python or PyTorch dependency is intended by the supplied MATLAB scripts.

## Running the experiment phases

The intended execution order is:

| Order | Script | Purpose | Main output |
|---|---|---|---|
| 1 | `matlab_code/PHASE_1_DATA_AND_CLASSICAL_ESTIMATORS.m` | Generate RIS/SV, VehA and SUI-5 datasets; calculate classical LS/LMMSE estimates and covariance information | `data/phase1_data.mat` |
| 2 | `matlab_code/PHASE_2_NEURAL_ESTIMATORS_AND_SNR.m` | Train DNN, CNN, autoencoder and ChannelNet-style estimators; evaluate across SNR | `results/phase2_results.mat`, `checkpoints/` |
| 3 | `matlab_code/PHASE_3_TRANSFER_LEARNING.m` | VehA pretraining and VehA → SUI-5 transfer-versus-scratch sweep | `results/phase3_results.mat`, `checkpoints/` |
| 4 | `matlab_code/PHASE_4_REVERSE_AND_ROBUSTNESS.m` | Reverse SUI-5 → VehA study and the pilot, multi-user and impairment simulations | `results/phase4_results.mat`, `checkpoints/` |

To launch a phase from the MATLAB Command Window, with the repository root as the current folder:

```matlab
run(fullfile('matlab_code', 'PHASE_1_DATA_AND_CLASSICAL_ESTIMATORS.m'))
run(fullfile('matlab_code', 'PHASE_2_NEURAL_ESTIMATORS_AND_SNR.m'))
run(fullfile('matlab_code', 'PHASE_3_TRANSFER_LEARNING.m'))
run(fullfile('matlab_code', 'PHASE_4_REVERSE_AND_ROBUSTNESS.m'))
```

Run them one at a time and inspect the MATLAB output and saved files after each phase. Later phases depend on files produced by earlier phases. **Because the pipeline has not yet passed an end-to-end MATLAB validation, do not assume these commands will complete successfully without code corrections.** Potential blockers and checks are documented in the code-review note linked above.

### Exporting result CSV files after a validated run

After all required phases have completed successfully, run:

```matlab
run(fullfile('matlab_code', 'export_results_for_latex.m'))
```

This script reads the generated `.mat` result files and **overwrites** the three tracked CSV files in `data/`. Back up the currently distributed CSVs before running it if you need to preserve the camera-ready values. Compare the newly generated CSVs with the paper and document any differences; do not change the manuscript to force agreement with an unverified run.

## Building the paper PDF

The repository includes `IEEEtran.cls`, all figure PDFs referenced by `main.tex`, and the inline bibliography. No separate `.bib` file is needed.

With a LaTeX distribution such as TeX Live or MiKTeX installed, from the repository root run:

```bash
pdflatex main.tex
pdflatex main.tex
```

The second pass resolves cross-references. The final PDF is written as `main.pdf`. The current camera-ready PDF supplied with this project is stored at `paper/camera_ready.pdf`.

The standalone TikZ/PGFPlots source files for Figures 1, 3 and 4 are in `figures/`. They can be rebuilt from that directory using `pdflatex` and a TeX installation that includes the `standalone`, `tikz` and `pgfplots` packages. Figure 2 (SNR versus NMSE) is generated by the MATLAB plotting script rather than a PGFPlots source file.

## Result CSVs

| File | Contents | Used by |
|---|---|---|
| `data/table1_nmse_vs_snr.csv` | Six-estimator NMSE across 0, 10, 20 and 30 dB | MATLAB SNR–NMSE plotting script |
| `data/table2_transfer_vs_scratch.csv` | Transfer and scratch means and standard deviations for five target-set sizes | Figure 3 source (`figures/fig3_transfer_vs_scratch.tex`) |
| `data/table3_gap_fwd_rev.csv` | Forward and reverse transfer-minus-scratch NMSE gaps | Figure 4 source (`figures/fig4_reverse_gap.tex`) |

The name `table1_nmse_vs_snr.csv` is retained for continuity with the original data/export workflow. The camera-ready manuscript presents the SNR sweep as Figure 2 and discusses the numerical values in the text; it does not contain the former redundant NMSE table.

## Important scientific and reproducibility notes

- The values in the distributed CSVs are the values supplied with the camera-ready manuscript package. They have not been independently regenerated by running the included MATLAB pipeline.
- Some parameters are implementation choices because the paper does not specify them completely. The MATLAB scripts mark many such choices with `[NOT SPECIFIED IN PAPER]` comments.
- The simulation normalizes each channel realization to a fixed energy. The paper explains that this removes realization-to-realization large-scale fading variation.
- The VehA/SUI-5 transfer experiments change channel model and SNR together; the effects are not independently isolated.
- The reported transfer results use three seeds and are descriptive; the paper does not claim formal statistical significance.
- The paper is simulation-based and does not report over-the-air or physical RIS hardware validation.
- Read [`docs/CODE_REVIEW_AND_REPRODUCIBILITY.md`](docs/CODE_REVIEW_AND_REPRODUCIBILITY.md) before releasing claims about code execution or exact reproducibility.

## GitHub setup

Create an empty repository on GitHub, then from this project directory run:

```bash
git init
git add .
git status
git commit -m "Initial release: RIS-assisted MIMO channel estimation study"
git branch -M main
git remote add origin https://github.com/<YOUR-USERNAME>/<YOUR-REPOSITORY>.git
git push -u origin main
```

Replace the remote URL with the URL of the repository you create. Review `git status` before committing; generated `.mat` datasets and trained checkpoints are excluded by `.gitignore` because they can be large and are regenerable. The manuscript source, camera-ready PDF, CSV files and publication figures are included.

### License

No software license was supplied with the source package, so this repository intentionally does not add one. Before making the repository public, choose a license with your co-authors' agreement. Without an explicit license, others do not automatically receive permission to reuse, modify or redistribute the code.

## Paper citation

Nag, N. R., Alam, N. T., Saikia, B., Das, D., Medhi, J. P., and Bhattacharjya, U., “SNR-Generalization Limits and Transfer Learning for LS-Initialized Deep Channel Estimation in RIS-Assisted MIMO Systems,” accepted conference paper, camera-ready version included in `paper/camera_ready.pdf`.

Please add the final conference name, year, DOI or proceedings details here once they are available.
