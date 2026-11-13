% export_results_for_latex.m
% Run AFTER Phase 2, 3 and 4 have created results/*.mat.
% Rewrites the tracked CSV result files from those generated MAT files.
% Back up the current CSVs before running if you need to retain the values
% distributed with the camera-ready manuscript.

scriptDir = fileparts(mfilename('fullpath'));
repoRoot = fileparts(scriptDir);
resultDir = fullfile(repoRoot, 'results');
outDir = fullfile(repoRoot, 'data');

required = { ...
    fullfile(resultDir, 'phase2_results.mat'), ...
    fullfile(resultDir, 'phase3_results.mat'), ...
    fullfile(resultDir, 'phase4_results.mat')};
for k = 1:numel(required)
    if ~isfile(required{k})
        error('Missing required result file: %s. Run all experiment phases first.', required{k});
    end
end

p2 = load(required{1}, 'NMSE_dB_table', 'SNR_dB_RIS');
p3 = load(required{2}, 'mean_tf', 'std_tf', 'mean_sc', 'std_sc', 'CFG3');
p4 = load(required{3}, 'gap_fwd', 'gap_rev', 'CFG4');
if ~exist(outDir, 'dir'), mkdir(outDir); end

T = p2.NMSE_dB_table; % rows: LS, LMMSE, DNN, CNN, AE, ChannelNet
t1 = table(p2.SNR_dB_RIS(:), T(1,:)', T(2,:)', T(3,:)', T(4,:)', T(5,:)', T(6,:)', ...
    'VariableNames', {'snr','LS','LMMSE','DNN','CNN','Autoencoder','ChannelNet'});
writetable(t1, fullfile(outDir, 'table1_nmse_vs_snr.csv'));

t2 = table(p3.CFG3.Ntrain_values(:), p3.mean_tf(:), p3.std_tf(:), p3.mean_sc(:), p3.std_sc(:), ...
    'VariableNames', {'ntrain','tf_mean','tf_std','sc_mean','sc_std'});
writetable(t2, fullfile(outDir, 'table2_transfer_vs_scratch.csv'));

t3 = table(p4.CFG4.Ntrain_values(:), p4.gap_fwd(:), p4.gap_rev(:), ...
    'VariableNames', {'ntrain','fwd','rev'});
writetable(t3, fullfile(outDir, 'table3_gap_fwd_rev.csv'));

fprintf('\n%% Transfer-vs-scratch table rows (paste only after validating your run)\n');
for i = 1:height(t2)
    fprintf('%d & $%.2f\\pm%.2f$ & $%.2f\\pm%.2f$ & $%.2f$ & %.1f$\\times$\\\\\n', ...
        t2.ntrain(i), t2.tf_mean(i), t2.tf_std(i), t2.sc_mean(i), t2.sc_std(i), ...
        t2.tf_mean(i)-t2.sc_mean(i), 10^((t2.sc_mean(i)-t2.tf_mean(i))/10));
end

fprintf('\nCSVs written to: %s\n', outDir);
fprintf('To rebuild standalone TikZ figures: change directory to figures/ and run pdflatex on fig1_pipeline.tex, fig3_transfer_vs_scratch.tex and fig4_reverse_gap.tex.\n');
fprintf('Then compile main.tex from the repository root (pdflatex main.tex, twice).\n');
