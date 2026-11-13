% =========================================================================
% PHASE_3_TRANSFER_LEARNING.m
%
% Paper: "SNR-Generalization Limits and Transfer Learning for
%         LS-Initialized Deep Channel Estimation in RIS-Assisted
%         MIMO Systems"
%
% Implements:
%   - Section IV  : Transfer Learning Protocol
%   - Section VI.B: Target-Data Efficiency (Table II, Figure 2, Figure 3)
%
% Protocol [PAPER]:
%   Pretraining: VehA, 8000 samples, 12 dB, 40 epochs
%   Adaptation:  SUI-5, 20 dB, 60 epochs, freeze first SRCNN layer
%   Ntrain in {100, 250, 500, 1000, 1400}
%   Seeds: 42, 43, 44
%   Frozen: srcnn_conv1 (10,432 of 238,436 parameters, 4.4%)
%
% Requires: data/phase1_data.mat (run PHASE_1 first)
% Outputs:  results/phase3_results.mat
%           checkpoints/channelnet_VehA_pretrained.mat
%           figures/Fig2_Transfer_vs_Scratch.*
%           figures/Fig3_Training_Validation_Loss.*
% =========================================================================

clear; clc; close all;

% Resolve the repository root so relative data/results paths work regardless
% of the folder from which this script is launched. The research logic is
% otherwise unchanged.
repoRoot = fileparts(fileparts(mfilename('fullpath')));
if isempty(repoRoot)
    error('Could not resolve repository root from this script location.');
end
cd(repoRoot);
addpath(fullfile(repoRoot, 'functions'));

fprintf('=============================================================\n');
fprintf(' PHASE 3: TRANSFER LEARNING (VehA -> SUI-5)\n');
fprintf('=============================================================\n\n');

% -------------------------------------------------------------------------
% Check dependencies
% -------------------------------------------------------------------------
if ~exist('data/phase1_data.mat', 'file')
    error('data/phase1_data.mat not found. Run PHASE_1 first.');
end
addpath('functions');
if ~exist('results', 'dir'), mkdir('results'); end
if ~exist('checkpoints', 'dir'), mkdir('checkpoints'); end
if ~exist('figures', 'dir'), mkdir('figures'); end

% -------------------------------------------------------------------------
% CONFIGURATION
% -------------------------------------------------------------------------
CFG3 = struct();

% [PAPER] Transfer learning protocol parameters
CFG3.pretrain_epochs  = 40;    % [PAPER] VehA pretraining epochs
CFG3.finetune_epochs  = 60;    % [PAPER] SUI-5 fine-tuning epochs
CFG3.N_pretrain       = 8000;  % [PAPER] VehA samples for pretraining
CFG3.SNR_VehA_dB      = 12;    % [PAPER] VehA SNR
CFG3.SNR_SUI5_dB      = 20;    % [PAPER] SUI-5 SNR
CFG3.N_SUI5           = 2000;  % [PAPER] total SUI-5 samples
CFG3.Ntrain_values    = [100, 250, 500, 1000, 1400];  % [PAPER]
CFG3.seeds            = [42, 43, 44];                 % [PAPER]
CFG3.N_params_total   = 238436;  % [PAPER] total ChannelNet params
CFG3.N_params_frozen  = 10432;   % [PAPER] frozen params
CFG3.frozen_fraction  = 0.044;   % [PAPER] 4.4%

% [NOT SPECIFIED IN PAPER] Adam hyperparameters
CFG3.lr         = 1e-3;   % [NOT SPECIFIED IN PAPER]
CFG3.batch_size = 64;     % [NOT SPECIFIED IN PAPER]

% [PAPER] Split ratios
CFG3.split_train = 0.70;
CFG3.split_val   = 0.15;
CFG3.split_test  = 0.15;

% ChannelNet image dimensions [PAPER]
CFG3.img_rows = 8;
CFG3.img_cols = 8;
CFG3.N = 64;

% SRCNN channel counts [NOT SPECIFIED IN PAPER]
CFG3.SRCNN_f1 = 9; CFG3.SRCNN_f2 = 1; CFG3.SRCNN_f3 = 5;
CFG3.SRCNN_c1 = 64; CFG3.SRCNN_c2 = 32;
CFG3.DnCNN_layers = 8; CFG3.DnCNN_channels = 64;

% -------------------------------------------------------------------------
% Load Phase 1 data
% -------------------------------------------------------------------------
fprintf('Loading phase1_data.mat...\n');
load('data/phase1_data.mat');

% =========================================================================
% STEP 1: PRETRAIN CHANNELNET ON VehA
% Paper Section IV:
%   "ChannelNet is first pretrained on 8,000 VehA samples at a fixed
%    12 dB SNR for 40 epochs"
% =========================================================================
fprintf('\n=== STEP 1: Pretraining ChannelNet on VehA ===\n');
fprintf('  Dataset: VehA, N=%d samples, SNR=%d dB\n', ...
    CFG3.N_pretrain, CFG3.SNR_VehA_dB);
fprintf('  Epochs: %d\n', CFG3.pretrain_epochs);

% Prepare VehA data
HLS_VehA_real = [real(H_LS_VehA); imag(H_LS_VehA)];  % 128 x 8000
H_VehA_real   = [real(H_VehA);    imag(H_VehA)   ];   % 128 x 8000

% Train/val/test split on VehA (70/15/15) [PAPER]
HLS_VehA_img_train = reshape_to_image(HLS_VehA_real(:, idx_train_VehA), 8, 8);
H_VehA_train       = H_VehA_real(:, idx_train_VehA);
HLS_VehA_img_val   = reshape_to_image(HLS_VehA_real(:, idx_val_VehA),   8, 8);
H_VehA_val         = H_VehA_real(:, idx_val_VehA);

fprintf('  Train: %d | Val: %d\n', size(H_VehA_train,2), size(H_VehA_val,2));

% Build and pretrain ChannelNet on VehA
[net_VehA_pretrained, hist_pretrain, t_pretrain, ep_pretrain] = ...
    train_channelnet_phase3(CFG3, ...
    HLS_VehA_img_train, H_VehA_train, ...
    HLS_VehA_img_val,   H_VehA_val, ...
    [], false, CFG3.pretrain_epochs, 'VehA_pretrained');

n_params = count_params(net_VehA_pretrained);
fprintf('  Pretrained ChannelNet params: %d (paper ref: %d)\n', ...
    n_params, CFG3.N_params_total);
fprintf('  Pretraining: %.1f s, converged epoch: %d\n', t_pretrain, ep_pretrain);

% Save pretrained VehA model
save('checkpoints/channelnet_VehA_pretrained.mat', ...
    'net_VehA_pretrained', 'hist_pretrain', 'n_params', 'CFG3');
fprintf('  Saved: checkpoints/channelnet_VehA_pretrained.mat\n');

% =========================================================================
% STEP 2: PREPARE SUI-5 DATA FOR ADAPTATION
% Paper Section IV:
%   "fixed 70/15/15 train/validation/test partition of the 2000-sample
%    SUI-5 set -- the validation and test splits are identical across all
%    Ntrain for a given seed"
% =========================================================================
fprintf('\n=== STEP 2: Preparing SUI-5 Adaptation Data ===\n');

HLS_SUI5_real = [real(H_LS_SUI5); imag(H_LS_SUI5)];   % 128 x 2000
H_SUI5_real   = [real(H_SUI5);    imag(H_SUI5)   ];    % 128 x 2000

% =========================================================================
% STEP 3: SWEEP Ntrain x Seeds x {Transfer, Scratch}
% Paper Section IV:
%   "for Ntrain in {100,250,500,1000,1400}, both transfer and scratch are
%    trained using only the first Ntrain samples of a fixed 70/15/15 partition
%    ... three random seeds (42,43,44)"
% =========================================================================
fprintf('\n=== STEP 3: Transfer vs Scratch Sweep ===\n');

n_sizes = length(CFG3.Ntrain_values);
n_seeds = length(CFG3.seeds);

% Storage for all results
results = struct();
results.NMSE_dB_transfer = zeros(n_sizes, n_seeds);
results.NMSE_dB_scratch  = zeros(n_sizes, n_seeds);
results.MSE_transfer     = zeros(n_sizes, n_seeds);
results.MSE_scratch      = zeros(n_sizes, n_seeds);
results.BER_transfer     = zeros(n_sizes, n_seeds);
results.BER_scratch      = zeros(n_sizes, n_seeds);
results.train_time_transfer   = zeros(n_sizes, n_seeds);
results.train_time_scratch    = zeros(n_sizes, n_seeds);
results.inf_time_transfer     = zeros(n_sizes, n_seeds);
results.inf_time_scratch      = zeros(n_sizes, n_seeds);
results.epoch_conv_transfer   = zeros(n_sizes, n_seeds);
results.epoch_conv_scratch    = zeros(n_sizes, n_seeds);
results.val_loss_transfer_final = zeros(n_sizes, n_seeds);
results.val_loss_scratch_final  = zeros(n_sizes, n_seeds);

% Also store loss curves for Fig 3 (seed=42, Ntrain=1400)
fig3_hist = struct();

fprintf('\n%-8s %-8s %-12s %-12s %-10s\n', ...
    'Ntrain', 'Seed', 'Transfer(dB)', 'Scratch(dB)', 'Gap(dB)');
fprintf('%s\n', repmat('-', 1, 55));

for si = 1:n_sizes
    Ntrain = CFG3.Ntrain_values(si);
    
    for sd = 1:n_seeds
        seed = CFG3.seeds(sd);
        rng(seed);  % [PAPER] fixed seeds 42,43,44
        
        % Fixed 70/15/15 partition of 2000-sample SUI-5 set
        % [PAPER]: "validation and test splits identical across all Ntrain
        %           for a given seed"
        N_full = CFG3.N_SUI5;
        N_tr_full = round(CFG3.split_train * N_full);  % 1400
        N_val_s   = round(CFG3.split_val   * N_full);  % 300
        N_test_s  = N_full - N_tr_full - N_val_s;       % 300
        
        perm_s = randperm(N_full);
        % Val and test IDENTICAL for all Ntrain (per seed)
        idx_val_s  = perm_s(N_tr_full+1 : N_tr_full+N_val_s);
        idx_test_s = perm_s(N_tr_full+N_val_s+1 : end);
        
        % Only first Ntrain of the training partition used
        % [PAPER]: "using only the first Ntrain samples"
        idx_train_full = perm_s(1:N_tr_full);
        idx_train_s = idx_train_full(1:Ntrain);  % first Ntrain
        
        % Prepare data splits
        HLS_img_tr = reshape_to_image(HLS_SUI5_real(:, idx_train_s),  8, 8);
        H_tr       = H_SUI5_real(:, idx_train_s);
        HLS_img_v  = reshape_to_image(HLS_SUI5_real(:, idx_val_s),    8, 8);
        H_v        = H_SUI5_real(:, idx_val_s);
        HLS_img_te = reshape_to_image(HLS_SUI5_real(:, idx_test_s),   8, 8);
        H_te       = H_SUI5_real(:, idx_test_s);
        H_te_complex = H_SUI5(:, idx_test_s);
        
        % ---- A. TRANSFER LEARNING ----
        % Paper Section IV:
        %   "freeze first SRCNN convolutional layer, fine-tune remainder
        %    on SUI-5 samples at 20 dB SNR for 60 epochs"
        rng(seed);
        [net_tf, hist_tf, t_tf, ep_tf] = train_channelnet_phase3(CFG3, ...
            HLS_img_tr, H_tr, HLS_img_v, H_v, ...
            net_VehA_pretrained, true, CFG3.finetune_epochs, ...
            sprintf('transfer_Ntrain%d_seed%d', Ntrain, seed));
        
        [H_est_tf, inf_tf] = eval_channelnet(net_tf, HLS_img_te);
        H_est_tf_c = H_est_tf(1:CFG3.N,:) + 1j*H_est_tf(CFG3.N+1:end,:);
        [mse_tf, ~, nmse_db_tf] = compute_metrics(H_te_complex, H_est_tf_c);
        ber_tf = compute_QPSK_BER(H_te_complex, H_est_tf_c, CFG3.SNR_SUI5_dB);
        
        % ---- B. SCRATCH (same architecture, random init, same budget) ----
        % Paper Section IV:
        %   "scratch control uses identical architecture, split, and epoch
        %    budget, but random initialization throughout"
        rng(seed);  % same seed for weight init reproducibility
        [net_sc, hist_sc, t_sc, ep_sc] = train_channelnet_phase3(CFG3, ...
            HLS_img_tr, H_tr, HLS_img_v, H_v, ...
            [], false, CFG3.finetune_epochs, ...
            sprintf('scratch_Ntrain%d_seed%d', Ntrain, seed));
        
        [H_est_sc, inf_sc] = eval_channelnet(net_sc, HLS_img_te);
        H_est_sc_c = H_est_sc(1:CFG3.N,:) + 1j*H_est_sc(CFG3.N+1:end,:);
        [mse_sc, ~, nmse_db_sc] = compute_metrics(H_te_complex, H_est_sc_c);
        ber_sc = compute_QPSK_BER(H_te_complex, H_est_sc_c, CFG3.SNR_SUI5_dB);
        
        % Store results
        results.NMSE_dB_transfer(si, sd) = nmse_db_tf;
        results.NMSE_dB_scratch(si, sd)  = nmse_db_sc;
        results.MSE_transfer(si, sd)     = mse_tf;
        results.MSE_scratch(si, sd)      = mse_sc;
        results.BER_transfer(si, sd)     = ber_tf;
        results.BER_scratch(si, sd)      = ber_sc;
        results.train_time_transfer(si,sd) = t_tf;
        results.train_time_scratch(si,sd)  = t_sc;
        results.inf_time_transfer(si,sd)   = inf_tf;
        results.inf_time_scratch(si,sd)    = inf_sc;
        results.epoch_conv_transfer(si,sd) = ep_tf;
        results.epoch_conv_scratch(si,sd)  = ep_sc;
        results.val_loss_transfer_final(si,sd) = hist_tf.val_loss(ep_tf);
        results.val_loss_scratch_final(si,sd)  = hist_sc.val_loss(ep_sc);
        
        % Store Fig 3 data: seed=42, Ntrain=1400
        if seed == 42 && Ntrain == 1400
            fig3_hist.transfer_train = hist_tf.train_loss;
            fig3_hist.transfer_val   = hist_tf.val_loss;
            fig3_hist.scratch_train  = hist_sc.train_loss;
            fig3_hist.scratch_val    = hist_sc.val_loss;
            fig3_hist.n_epochs       = CFG3.finetune_epochs;
        end
        
        gap = nmse_db_tf - nmse_db_sc;
        fprintf('%-8d %-8d %-12.2f %-12.2f %-10.2f\n', ...
            Ntrain, seed, nmse_db_tf, nmse_db_sc, gap);
    end
end

% =========================================================================
% COMPUTE MEAN ± STD ACROSS SEEDS (Table II structure)
% Paper Table II: "MEAN ± STD OVER 3 SEEDS"
% =========================================================================
fprintf('\n=== TABLE II: Target-Data Efficiency (Mean ± Std over 3 Seeds) ===\n');
fprintf('%-8s  %-22s  %-22s  %-10s\n', ...
    'Ntrain', 'Transfer NMSE (dB)', 'Scratch NMSE (dB)', 'Gap (dB)');
fprintf('%s\n', repmat('-', 1, 70));

mean_tf = mean(results.NMSE_dB_transfer, 2);
std_tf  = std(results.NMSE_dB_transfer, 0, 2);
mean_sc = mean(results.NMSE_dB_scratch, 2);
std_sc  = std(results.NMSE_dB_scratch, 0, 2);
gap_mean = mean_tf - mean_sc;

for si = 1:n_sizes
    fprintf('%-8d  %+.2f ± %.2f          %+.2f ± %.2f          %+.2f\n', ...
        CFG3.Ntrain_values(si), ...
        mean_tf(si), std_tf(si), ...
        mean_sc(si), std_sc(si), ...
        gap_mean(si));
end

fprintf('\n--- Paper Table II Reference ---\n');
fprintf('%-8s  %-22s  %-22s  %-10s\n', 'Ntrain', 'Transfer', 'Scratch', 'Gap');
paper_T2 = [-21.33, 0.21, -12.47, 2.12, -8.86;
            -23.24, 0.24, -21.28, 0.22, -1.96;
            -24.56, 0.43, -22.44, 0.20, -2.12;
            -24.58, 0.13, -22.85, 0.35, -1.73;
            -25.24, 0.24, -24.15, 1.48, -1.10];
for si = 1:5
    fprintf('%-8d  %+.2f ± %.2f          %+.2f ± %.2f          %+.2f\n', ...
        CFG3.Ntrain_values(si), ...
        paper_T2(si,1), paper_T2(si,2), paper_T2(si,3), paper_T2(si,4), paper_T2(si,5));
end

% =========================================================================
% FIGURE 2: NMSE vs SUI-5 target training samples
% Paper Fig 2: "NMSE (dB) vs SUI-5 target training-set size,
%               transfer vs scratch (mean ± std over 3 seeds)"
% =========================================================================
fprintf('\n--- Generating Figure 2 ---\n');

fig2 = figure('Name','Fig2_Transfer_vs_Scratch','Position',[100 100 650 450]);
hold on;

errorbar(CFG3.Ntrain_values, mean_tf, std_tf, ...
    'b-o', 'LineWidth', 1.5, 'MarkerSize', 7, ...
    'DisplayName', 'Transfer (VehA-pretrained)');
errorbar(CFG3.Ntrain_values, mean_sc, std_sc, ...
    'r--s', 'LineWidth', 1.5, 'MarkerSize', 7, ...
    'DisplayName', 'Scratch (random init)');

hold off;
xlabel('SUI-5 target training samples', 'FontSize', 12);
ylabel('NMSE (dB)', 'FontSize', 12);
title('Target-data efficiency: transfer vs scratch', 'FontSize', 13);
legend('Location', 'southeast', 'FontSize', 10);
grid on;
xlim([50, 1500]);
saveas(fig2, 'figures/Fig2_Transfer_vs_Scratch.png');
saveas(fig2, 'figures/Fig2_Transfer_vs_Scratch.fig');
fprintf('  Saved figures/Fig2_Transfer_vs_Scratch\n');

% =========================================================================
% FIGURE 3: Training/Validation Loss Curves
% Paper Fig 3: "Training and validation loss (seed 42, Ntrain=1,400)"
%   "Both strategies converge within the same epoch budget;
%    transfer starts from a lower initial loss due to VehA pretraining"
% =========================================================================
fprintf('\n--- Generating Figure 3 ---\n');

if isfield(fig3_hist, 'transfer_train')
    fig3 = figure('Name','Fig3_Training_Validation_Loss','Position',[100 100 650 400]);
    epochs = 1:fig3_hist.n_epochs;
    semilogy(epochs, fig3_hist.transfer_train, 'b-',  'LineWidth', 1.5, ...
        'DisplayName', 'transfer train');
    hold on;
    semilogy(epochs, fig3_hist.transfer_val,   'b--', 'LineWidth', 1.5, ...
        'DisplayName', 'transfer val');
    semilogy(epochs, fig3_hist.scratch_train,  'r-',  'LineWidth', 1.5, ...
        'DisplayName', 'scratch train');
    semilogy(epochs, fig3_hist.scratch_val,    'r--', 'LineWidth', 1.5, ...
        'DisplayName', 'scratch val');
    hold off;
    xlabel('Epoch', 'FontSize', 12);
    ylabel('MSE Loss', 'FontSize', 12);
    title(sprintf('Transfer vs Scratch convergence (SUI-5, seed=42, N_{train}=1400)'), ...
        'FontSize', 12);
    legend('Location','northeast', 'FontSize', 9);
    grid on;
    saveas(fig3, 'figures/Fig3_Training_Validation_Loss.png');
    saveas(fig3, 'figures/Fig3_Training_Validation_Loss.fig');
    fprintf('  Saved figures/Fig3_Training_Validation_Loss\n');
end

% =========================================================================
% SAVE RESULTS
% =========================================================================
fprintf('\n--- Saving phase3_results.mat ---\n');
save('results/phase3_results.mat', ...
    'CFG3', 'results', 'fig3_hist', ...
    'mean_tf', 'std_tf', 'mean_sc', 'std_sc', 'gap_mean', ...
    'paper_T2', ...
    'net_VehA_pretrained', 'hist_pretrain', ...
    '-v7.3');

fprintf('  Saved: results/phase3_results.mat\n');
fprintf('\n=== PHASE 3 COMPLETE ===\n');


% =========================================================================
% LOCAL FUNCTIONS
% =========================================================================

function [net, history, train_time, epoch_conv] = train_channelnet_phase3(...
    cfg, HLS_img_tr, H_tr, HLS_img_v, H_v, ...
    pretrained_net, do_freeze, max_epochs, tag)
% Train ChannelNet for Phase 3 experiments

    dlnet = build_ChannelNet_p3(cfg, pretrained_net);
    
    if do_freeze
        dlnet = freeze_first_srcnn(dlnet);
    end
    
    N_train = size(HLS_img_tr, 4);
    batch_size = cfg.batch_size;
    n_batches = max(1, floor(N_train / batch_size));
    
    best_val_loss = Inf;
    best_net = dlnet;
    epoch_conv = 1;
    history = struct('train_loss', zeros(1, max_epochs), ...
                     'val_loss',   zeros(1, max_epochs));
    
    avg_grad = []; avg_sq_grad = [];
    iter = 0;
    t_start = tic;
    
    for epoch = 1:max_epochs
        if N_train > 1
            perm = randperm(N_train);
        else
            perm = 1;
        end
        X_shuf = HLS_img_tr(:,:,:,perm);
        Y_shuf = H_tr(:, perm);
        
        epoch_loss = 0;
        for b = 1:n_batches
            idx_b = (b-1)*batch_size + 1 : min(b*batch_size, N_train);
            X_b = single(X_shuf(:,:,:,idx_b));
            Y_b = single(Y_shuf(:, idx_b)');
            
            dlX = dlarray(X_b, 'SSCB');
            dlY = dlarray(Y_b, 'BC');
            
            [loss, grad] = dlfeval(@cn_loss, dlnet, dlX, dlY);
            
            iter = iter + 1;
            [dlnet, avg_grad, avg_sq_grad] = adamupdate(...
                dlnet, grad, avg_grad, avg_sq_grad, iter, cfg.lr);
            
            epoch_loss = epoch_loss + extractdata(loss);
        end
        
        history.train_loss(epoch) = epoch_loss / n_batches;
        
        dlXv = dlarray(single(HLS_img_v), 'SSCB');
        dlYv = dlarray(single(H_v'), 'BC');
        vl = dlfeval(@cn_loss, dlnet, dlXv, dlYv);
        history.val_loss(epoch) = extractdata(vl);
        
        if history.val_loss(epoch) < best_val_loss
            best_val_loss = history.val_loss(epoch);
            best_net = dlnet;
            epoch_conv = epoch;
        end
    end
    
    train_time = toc(t_start);
    net = best_net;
    fprintf('    [%s] %.1f s | best ep: %d | val: %.4f\n', ...
        tag, train_time, epoch_conv, best_val_loss);
end

function [loss, grad] = cn_loss(dlnet, X_img, Y_flat)
    srcnn_out = forward(dlnet, X_img, 'Outputs', 'srcnn_out');
    dncnn_out = forward(dlnet, X_img, 'Outputs', 'dncnn_out');
    srcnn_flat = reshape(srcnn_out, [], size(srcnn_out,4));
    res_flat   = reshape(dncnn_out, [], size(dncnn_out,4));
    Y_pred = srcnn_flat - res_flat;
    loss = mean((Y_pred - Y_flat).^2, 'all');
    grad = dlgradient(loss, dlnet.Learnables);
end

function dlnet = build_ChannelNet_p3(cfg, pretrained_net)
% Build ChannelNet dlnetwork for Phase 3
    c1 = cfg.SRCNN_c1; c2 = cfg.SRCNN_c2; c3 = 2;
    dc = cfg.DnCNN_channels;
    
    lgraph = layerGraph();
    lgraph = addLayers(lgraph, imageInputLayer([8 8 2], ...
        'Normalization','none', 'Name','input'));
    
    % SRCNN [PAPER]: 9x9, 1x1, 5x5
    lgraph = addLayers(lgraph, convolution2dLayer([cfg.SRCNN_f1 cfg.SRCNN_f1], c1, ...
        'Padding','same','Name','srcnn_conv1'));
    lgraph = addLayers(lgraph, reluLayer('Name','srcnn_relu1'));
    lgraph = addLayers(lgraph, convolution2dLayer([cfg.SRCNN_f2 cfg.SRCNN_f2], c2, ...
        'Padding','same','Name','srcnn_conv2'));
    lgraph = addLayers(lgraph, reluLayer('Name','srcnn_relu2'));
    lgraph = addLayers(lgraph, convolution2dLayer([cfg.SRCNN_f3 cfg.SRCNN_f3], c3, ...
        'Padding','same','Name','srcnn_conv3'));
    lgraph = addLayers(lgraph, reluLayer('Name','srcnn_out'));
    
    % DnCNN [PAPER]: 8 layers
    lgraph = addLayers(lgraph, convolution2dLayer([3 3], dc, ...
        'Padding','same','Name','dncnn_conv1'));
    lgraph = addLayers(lgraph, reluLayer('Name','dncnn_relu1'));
    
    for l = 2:cfg.DnCNN_layers-1
        lgraph = addLayers(lgraph, convolution2dLayer([3 3], dc, ...
            'Padding','same','Name',sprintf('dncnn_conv%d',l)));
        lgraph = addLayers(lgraph, batchNormalizationLayer('Name',sprintf('dncnn_bn%d',l)));
        lgraph = addLayers(lgraph, reluLayer('Name',sprintf('dncnn_relu%d',l)));
    end
    lgraph = addLayers(lgraph, convolution2dLayer([3 3], c3, ...
        'Padding','same','Name',sprintf('dncnn_conv%d',cfg.DnCNN_layers)));
    lgraph = addLayers(lgraph, reluLayer('Name','dncnn_out'));
    
    % Connect SRCNN
    lgraph = connectLayers(lgraph, 'input',       'srcnn_conv1');
    lgraph = connectLayers(lgraph, 'srcnn_conv1', 'srcnn_relu1');
    lgraph = connectLayers(lgraph, 'srcnn_relu1', 'srcnn_conv2');
    lgraph = connectLayers(lgraph, 'srcnn_conv2', 'srcnn_relu2');
    lgraph = connectLayers(lgraph, 'srcnn_relu2', 'srcnn_conv3');
    lgraph = connectLayers(lgraph, 'srcnn_conv3', 'srcnn_out');
    
    % Connect DnCNN from SRCNN output
    lgraph = connectLayers(lgraph, 'srcnn_out',   'dncnn_conv1');
    lgraph = connectLayers(lgraph, 'dncnn_conv1', 'dncnn_relu1');
    
    prev = 'dncnn_relu1';
    for l = 2:cfg.DnCNN_layers-1
        lgraph = connectLayers(lgraph, prev, sprintf('dncnn_conv%d',l));
        lgraph = connectLayers(lgraph, sprintf('dncnn_conv%d',l), sprintf('dncnn_bn%d',l));
        lgraph = connectLayers(lgraph, sprintf('dncnn_bn%d',l),   sprintf('dncnn_relu%d',l));
        prev = sprintf('dncnn_relu%d',l);
    end
    lgraph = connectLayers(lgraph, prev, sprintf('dncnn_conv%d',cfg.DnCNN_layers));
    lgraph = connectLayers(lgraph, sprintf('dncnn_conv%d',cfg.DnCNN_layers), 'dncnn_out');
    
    dlnet = dlnetwork(lgraph, 'Initialize', true);
    
    if ~isempty(pretrained_net)
        dlnet = copy_weights_p3(dlnet, pretrained_net);
    end
end

function dlnet_frozen = freeze_first_srcnn(dlnet)
% Freeze srcnn_conv1 (first SRCNN layer)
% Paper: 10,432 frozen of 238,436 total (4.4%)
    learnables = dlnet.Learnables;
    mask = strcmp(learnables.Layer, 'srcnn_conv1');
    n_frozen = 0;
    for r = find(mask)'
        n_frozen = n_frozen + numel(learnables.Value{r});
    end
    fprintf('    Freezing srcnn_conv1: %d params (paper ref: 10,432)\n', n_frozen);
    
    % Remove frozen layer from Learnables so adamupdate won't update them
    dlnet.Learnables = learnables(~mask, :);
    dlnet_frozen = dlnet;
end

function dlnet_new = copy_weights_p3(dlnet_new, dlnet_src)
    try
        src_L = dlnet_src.Learnables;
        new_L = dlnet_new.Learnables;
        for r = 1:height(src_L)
            ln = src_L.Layer{r}; pn = src_L.Parameter{r};
            m = strcmp(new_L.Layer, ln) & strcmp(new_L.Parameter, pn);
            if any(m) && isequal(size(src_L.Value{r}), size(new_L.Value{r}))
                new_L.Value(m) = src_L.Value(r);
            end
        end
        dlnet_new.Learnables = new_L;
    catch ME
        warning('Weight copy error: %s', ME.message);
    end
end

function [H_est, inf_time] = eval_channelnet(dlnet, HLS_img_test)
    n_test = size(HLS_img_test, 4);
    dlX = dlarray(single(HLS_img_test), 'SSCB');
    t0 = tic;
    srcnn_out = forward(dlnet, dlX, 'Outputs', 'srcnn_out');
    dncnn_out = forward(dlnet, dlX, 'Outputs', 'dncnn_out');
    inf_time  = toc(t0) / n_test;
    srcnn_f = reshape(extractdata(srcnn_out), [], n_test);
    dncnn_f = reshape(extractdata(dncnn_out), [], n_test);
    H_est = double(srcnn_f - dncnn_f);
end

function n = count_params(net)
    try
        L = net.Learnables;
        n = 0;
        for r = 1:height(L), n = n + numel(L.Value{r}); end
    catch
        n = -1;
    end
end

function X_img = reshape_to_image(X_flat, rows, cols)
    [dim2N, M] = size(X_flat);
    N = dim2N / 2;
    X_img = zeros(rows, cols, 2, M, 'single');
    X_img(:,:,1,:) = reshape(X_flat(1:N,:),     rows, cols, 1, M);
    X_img(:,:,2,:) = reshape(X_flat(N+1:end,:), rows, cols, 1, M);
end

function [mse, nmse, nmse_db] = compute_metrics(H_true, H_est)
    err = H_true - H_est;
    sq_err   = sum(abs(err).^2, 1);
    sq_power = sum(abs(H_true).^2, 1);
    mse    = mean(sq_err);
    nmse   = mean(sq_err ./ sq_power);
    nmse_db = 10*log10(nmse);
end

function ber = compute_QPSK_BER(H_true, H_est, snr_db)
    [N, M] = size(H_true);
    sigma2 = 10^(-snr_db/10);
    bits_tx = randi([0,1], N, M, 2);
    s_real = 2*bits_tx(:,:,1) - 1;
    s_imag = 2*bits_tx(:,:,2) - 1;
    s = (s_real + 1j*s_imag) / sqrt(2);
    n_noise = sqrt(sigma2/2)*(randn(N,M)+1j*randn(N,M));
    r = H_true.*s + n_noise;
    eps_g = 1e-10;
    s_est = conj(H_est).*r ./ (abs(H_est).^2 + eps_g);
    bits_rx_real = (real(s_est) > 0);
    bits_rx_imag = (imag(s_est) > 0);
    err = sum(bits_rx_real(:) ~= bits_tx(:,:,1)) + ...
          sum(bits_rx_imag(:) ~= bits_tx(:,:,2));
    ber = double(err) / (N*M*2);
end
