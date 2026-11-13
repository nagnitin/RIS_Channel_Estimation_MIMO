# Code review and reproducibility notes

## Scope

These notes preserve the warnings supplied with the MATLAB project and summarize a static inspection performed while packaging the repository. MATLAB was not available in the packaging environment, so none of the four experiment phases was executed here. These observations are **potential issues to verify**, not claims that a specific MATLAB release will necessarily fail in every case.

## Potential execution and implementation issues to resolve

1. **`dlnetwork` construction in Phase 2.** The original code notes flag network builders that appear to construct a `dlnetwork` from a layer graph containing a `regressionLayer`. Verify this against the target MATLAB release. `dlnetwork` workflows generally require a network graph without a terminal output/loss layer; if the constructor rejects it, remove the output layer from the graph and calculate the loss in the custom training loop.

2. **Prediction/target dimensions in ChannelNet loss.** The original notes flag a possible mismatch between the prediction layout and target `dlarray` layout in `channelnet_loss`. Confirm that prediction and target have identical dimensions and labels immediately before calculating MSE. Add a small-batch shape check before launching a long training run.

3. **Freezing the first SRCNN layer.** The original notes flag the use of a `Frozen` field assignment and/or removal of rows from the learnables table as a possible incorrect freezing mechanism. Confirm that the intended layer parameters are truly excluded from optimizer updates while remaining part of the forward graph. A parameter-update mask or explicit selective update logic may be needed. Verify by comparing the frozen layer weights before and after fine-tuning.

4. **Final ReLU activations in ChannelNet.** The implementation appears to place ReLU activations after the last SRCNN and DnCNN convolutions. This makes both terms in the residual subtraction non-negative. The manuscript notes this behavior, but it may not be the intended output activation for a complex-valued channel estimate. Do not change it casually: any architecture change must be treated as a methodology change and its results must be regenerated.

5. **Training options object.** The original notes report an unused `trainingOptions` object whose validation data may be set to the training data, while the actual custom training loop performs the updates. Remove or correct misleading unused configuration only after confirming it does not affect the active training path.

6. **Phase 4 robustness interpretation.** The original notes flag a simplified LMMSE calculation for the identity-pilot case and NMSE measured against the quantized channel in one impairment path. Confirm that the simulated metric and the paper's description refer to the same reference channel before reusing or extending these results.

## Before claiming reproduction

A proper validation pass should:

- Run Phase 1 and verify the saved dataset dimensions, SNR labels and channel normalization.
- Run a short, small-sample smoke test for each network before starting a full training run.
- Verify prediction/target dimensions in each loss function.
- Verify that the intended transfer layer remains unchanged during fine-tuning.
- Confirm that each phase writes the expected `.mat` outputs and that later phases load those exact files.
- Run the full phases in sequence using the documented MATLAB release and record the MATLAB version, toolbox version, operating system, CPU/GPU and random seeds.
- Regenerate the CSVs with `export_results_for_latex.m`, compare them with the distributed CSVs and investigate discrepancies.
- Regenerate the SNR–NMSE plot and the LaTeX figures, then compile the manuscript.

Do not report that the published numerical values have been independently reproduced until this process has been completed and the outputs have been checked.

## Packaging changes

The source archive placed helper `.m` files flat beside the phase scripts even though the original README described a `functions/` directory. The repository now stores these helpers under the top-level `functions/` directory. The four phase scripts resolve the repository root from their own file location, change to that root and add `functions/` to the MATLAB path. This is a path/layout adjustment; it is not intended to change the channel model, architectures, training procedure or numerical methodology.

The results exporter was also adjusted to resolve `results/` and `data/` from the repository root. It overwrites the three tracked CSVs, so back them up before use.
