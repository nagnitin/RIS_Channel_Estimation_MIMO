% plot_snr_nmse_comparison.m
% -------------------------------------------------------------------------
% Regenerates the SNR-vs-NMSE figure (LS, LMMSE, DNN, CNN, Autoencoder,
% ChannelNet) for the paper "SNR-Generalization Limits and Transfer Learning
% for LS-Initialized Deep Channel Estimation in RIS-Assisted MIMO Systems".
%
% INPUT : ../data/table1_nmse_vs_snr.csv   (written by export_results_for_latex.m;
%         it is the source of the reported results and is NOT modified here)
% OUTPUT: ../figures/fig_snr_nmse_comparison.pdf / .eps / .png (300 dpi)
%
% This script only PLOTS stored results. It runs no experiment and does not
% change any training or channel setting. Written to run in MATLAB and in
% GNU Octave (uses dlmread/print only; no toolboxes).
% Usage:  run('plot_snr_nmse_comparison.m')   (from any folder)
% -------------------------------------------------------------------------
clear; close all; clc;

%% 1. Paths and data -------------------------------------------------------
here    = fileparts(mfilename('fullpath'));
csvFile = fullfile(here, '..', 'data', 'table1_nmse_vs_snr.csv');
outDir  = fullfile(here, '..', 'figures');
outBase = fullfile(outDir, 'fig_snr_nmse_comparison');

names = {'LS','LMMSE','DNN','CNN','Autoencoder','ChannelNet'};
D     = dlmread(csvFile, ',', 1, 0);      % skip header row

%% 2. Validate the data ----------------------------------------------------
assert(size(D,2) == 7, 'CSV must have 7 columns: snr + 6 estimators.');
assert(size(D,1) == 4, 'CSV must have 4 SNR rows.');
snr  = D(:,1).';
nmse = D(:,2:7);                           % rows: SNR, cols: estimators
assert(isequal(snr, [0 10 20 30]), 'SNR grid must be 0,10,20,30 dB.');
assert(all(isfinite(nmse(:))), 'Non-finite NMSE values found.');

% Cross-check against the values printed in the manuscript (verification
% only; the CSV values are what is plotted).
ref = [ -0.03  -3.01  -1.96  -2.39  -0.65  -2.83;
        -9.96 -10.38  -8.29  -9.36  -2.29  -9.48;
       -20.03 -20.07 -11.63 -14.20  -2.55 -15.01;
       -29.97 -29.98 -12.23 -15.22  -2.56 -16.33];
assert(max(abs(nmse(:) - ref(:))) < 5e-3, 'CSV differs from manuscript values.');

%% 3. Style (one entry per estimator) -------------------------------------
col = {[0 0 0], [0.85 0 0], [1 0.50 0], [0 0.50 0], [0.50 0 0.65], [0 0 1]};
ls_ = {'-','-','--','--','--','--'};
mk  = {'o','s','^','d','v','*'};           % '*' = star-like marker (ChannelNet)
LW  = 1.1;  MS = 4;  FS = 8;

%% 4. Figure at IEEE column size (3.4 x 2.5 in) ---------------------------
W = 3.4; H = 2.5;
fig = figure('Units','inches','Position',[1 1 W H],'Color','w','Visible','off');
set(fig,'PaperUnits','inches','PaperSize',[W H],'PaperPosition',[0 0 W H]);
ax = axes('Parent',fig,'Units','normalized','Position',[0.165 0.175 0.80 0.795]);
hold(ax,'on');

xl = [-2 32];  yl = [-36 7];

%% 5. Illustrative regime shading (drawn first, behind the data) ----------
% Boundary at ~10 dB is illustrative only, not a universal crossover SNR.
patch([xl(1) 10 10 xl(1)], [yl(1) yl(1) yl(2) yl(2)], [0.90 0.92 1.00], ...
      'EdgeColor','none','HandleVisibility','off','Parent',ax);
patch([10 xl(2) xl(2) 10], [yl(1) yl(1) yl(2) yl(2)], [1.00 0.91 0.91], ...
      'EdgeColor','none','HandleVisibility','off','Parent',ax);

%% 6. Curves ---------------------------------------------------------------
h = zeros(1,6);
for k = 1:6
    h(k) = plot(ax, snr, nmse(:,k), 'LineStyle',ls_{k}, 'Color',col{k}, ...
        'LineWidth',LW, 'Marker',mk{k}, 'MarkerSize',MS, ...
        'MarkerFaceColor',col{k}, 'MarkerEdgeColor',col{k});
    if mk{k}=='*', set(h(k),'MarkerSize',MS+2,'MarkerFaceColor','none'); end
end

%% 7. Axes -----------------------------------------------------------------
set(ax,'XLim',xl,'YLim',yl,'XTick',[0 10 20 30],'YTick',-30:10:0, ...
    'FontSize',FS,'Box','on','Layer','top','LineWidth',0.6,'TickDir','in');
xlabel(ax,'SNR (dB)','FontSize',FS);
ylabel(ax,'NMSE (dB) [lower is better]','FontSize',FS);

%% 8. Regime labels: normalized axes coordinates, empty top band ----------
% The curves never exceed ~0 dB, so the band above ~+1.5 dB is free. Labels
% are centred in their own region, well clear of every marker and line.
tx = @(xdata) (xdata - xl(1)) / (xl(2) - xl(1));   % data x -> normalized x
text(tx(4),  0.915, 'noise-limited', 'Parent',ax, 'Units','normalized', ...
    'FontAngle','italic','FontSize',FS-1,'HorizontalAlignment','center', ...
    'VerticalAlignment','middle');
text(tx(21), 0.945, 'approximation-error-limited', 'Parent',ax, ...
    'Units','normalized','FontAngle','italic','FontSize',FS-1, ...
    'HorizontalAlignment','center','VerticalAlignment','middle');
text(tx(21), 0.885, '(neural)', 'Parent',ax, ...
    'Units','normalized','FontAngle','italic','FontSize',FS-1, ...
    'HorizontalAlignment','center','VerticalAlignment','middle');

%% 9. Legend: manual two-column box (identical in MATLAB and Octave) ----
% Placed in the empty region below the LS/LMMSE diagonal (lower-left); it
% touches no curve or marker. Drawn in a transparent overlay axes using
% normalized coordinates, so it stays fixed relative to the plot box.
ov = axes('Parent',fig,'Units','normalized','Position',get(ax,'Position'), ...
    'XLim',[0 1],'YLim',[0 1],'Color','none','Visible','off');
hold(ov,'on');
patch([0.025 0.665 0.665 0.025],[0.03 0.03 0.265 0.265],[1 1 1], ...
    'EdgeColor',[0.4 0.4 0.4],'LineWidth',0.5,'Parent',ov);
colX = [0.05 0.37];  rowY = [0.205 0.135 0.065];
for k = 1:6                                % row-major: LS LMMSE / DNN CNN / AE ChannelNet
    c = mod(k-1,2) + 1;  r = ceil(k/2);
    plot(ov,[colX(c) colX(c)+0.07],[rowY(r) rowY(r)],'LineStyle',ls_{k}, ...
        'Color',col{k},'LineWidth',LW);
    plot(ov,colX(c)+0.035,rowY(r),'Marker',mk{k},'MarkerSize',MS, ...
        'Color',col{k},'MarkerFaceColor',col{k}*(mk{k}~='*')+(mk{k}=='*')*[1 1 1], ...
        'MarkerEdgeColor',col{k},'LineStyle','none');
    text(colX(c)+0.09,rowY(r),names{k},'Parent',ov,'FontSize',FS-1, ...
        'HorizontalAlignment','left','VerticalAlignment','middle');
end

%% 10. Export (vector PDF/EPS + 300 dpi PNG) -------------------------------
if ~exist(outDir,'dir'), mkdir(outDir); end
print(fig, [outBase '.pdf'], '-dpdf');
print(fig, [outBase '.eps'], '-depsc');
print(fig, [outBase '.png'], '-dpng', '-r300');
fprintf('Saved %s.{pdf,eps,png}\n', outBase);
