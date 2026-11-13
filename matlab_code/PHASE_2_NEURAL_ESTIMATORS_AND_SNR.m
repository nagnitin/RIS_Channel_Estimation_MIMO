% =========================================================================
% PHASE_2_NEURAL_ESTIMATORS_AND_SNR.m
%
% Paper: "SNR-Generalization Limits and Transfer Learning for
%         LS-Initialized Deep Channel Estimation in RIS-Assisted
%         MIMO Systems"
%
% Implements:
%   - Section III : DNN, CNN, Autoencoder, ChannelNet architectures
%   - Section VI.A: SNR crossover comparison (Table I, Figure 1)
%   - Section VI.F: Model size and inference time
%
% Requires: data/phase1_data.mat (run PHASE_1 first)
% Outputs:  results/phase2_results.mat
%           checkpoints/channelnet_pretrain_RIS.mat
%           figures/Fig1_NMSE_vs_SNR.*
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
fprintf(' PHASE 2: NEURAL ESTIMATORS + SNR COMPARISON\n');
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
CONFIG2 = struct();

% [PAPER] Architecture parameters
CONFIG2.DNN_hidden    = 256;     % [PAPER] 256 hidden units
CONFIG2.DNN_layers    = 3;       % [PAPER] three FC layers
CONFIG2.CNN_filters   = 32;      % [PAPER] 32 channels
CONFIG2.CNN_ksize     = 3;       % [PAPER] 3x3 convolutions
CONFIG2.AE_bottleneck = 64;      % [PAPER] 64-dimensional bottleneck
CONFIG2.AE_hidden     = 256;     % [PAPER] 256->64->256

% [PAPER] ChannelNet SRCNN filter sizes
CONFIG2.SRCNN_f1 = 9;   % [PAPER] 9x9 first conv
CONFIG2.SRCNN_f2 = 1;   % [PAPER] 1x1 second conv
CONFIG2.SRCNN_f3 = 5;   % [PAPER] 5x5 third conv

% [PAPER] DnCNN layers
CONFIG2.DnCNN_layers = 8;  % [PAPER] 8-layer residual DnCNN

% [NOT SPECIFIED IN PAPER] SRCNN channel counts
CONFIG2.SRCNN_c1 = 64;   % [NOT SPECIFIED IN PAPER]
CONFIG2.SRCNN_c2 = 32;   % [NOT SPECIFIED IN PAPER]
CONFIG2.SRCNN_c3 = 2;    % output: 2 channels (real/imag)

% [NOT SPECIFIED IN PAPER] DnCNN channel count
CONFIG2.DnCNN_channels = 64;  % [NOT SPECIFIED IN PAPER]

% [PAPER] Training parameters
CONFIG2.optimizer = 'adam';   % [PAPER]
CONFIG2.loss      = 'mse';    % [PAPER]

% [NOT SPECIFIED IN PAPER] Adam hyperparameters
CONFIG2.lr        = 1e-3;     % [NOT SPECIFIED IN PAPER]
CONFIG2.beta1     = 0.9;      % [NOT SPECIFIED IN PAPER]
CONFIG2.beta2     = 0.999;    % [NOT SPECIFIED IN PAPER]

% [NOT SPECIFIED IN PAPER] Batch size and epochs
CONFIG2.batch_size = 64;      % [NOT SPECIFIED IN PAPER]
CONFIG2.max_epochs = 50;      % [NOT SPECIFIED IN PAPER] for RIS/SV training

% [PAPER] Input/output dimensions
CONFIG2.N = 64;
CONFIG2.input_dim  = 2 * 64;  % real + imaginary = 128
CONFIG2.output_dim = 2 * 64;  % real + imaginary output = 128
CONFIG2.img_rows   = 8;
CONFIG2.img_cols   = 8;

% -------------------------------------------------------------------------
% Load Phase 1 data
% -------------------------------------------------------------------------
fprintf('Loading phase1_data.mat...\n');
load('data/phase1_data.mat');

% Unpack CONFIG from phase 1
N          = CONFIG.N;
SNR_dB_RIS = CONFIG.SNR_dB_RIS;

% =========================================================================
% PREPARE TRAINING DATA (RIS/SV DATASET)
% Paper: trained jointly across all four SNR levels with no SNR-conditioning
% Section VI.A: "our neural models being trained jointly across all four
%                SNR levels with no SNR-conditioning input"
% =========================================================================
fprintf('\n--- Preparing RIS/SV Training Data ---\n');

% Input: received pilots y (or LS estimate for ChannelNet)
% Output: true channel h
% All as real/imaginary-separated vectors

% Build full real-valued matrices: [real(Y); imag(Y)] as 128 x N_samples
Y_real_all = [real(Y_RIS_all); imag(Y_RIS_all)];   % 128 x 8000
H_real_all = [real(H_RIS_all); imag(H_RIS_all)];   % 128 x 8000
HLS_real_all = [real(H_LS_RIS); imag(H_LS_RIS)];   % 128 x 8000 (for ChannelNet)

% Split using saved indices from Phase 1
% Train
Y_train  = Y_real_all(:, idx_train_RIS);
H_train  = H_real_all(:, idx_train_RIS);
HLS_train= HLS_real_all(:, idx_train_RIS);
% Val
Y_val    = Y_real_all(:, idx_val_RIS);
H_val    = H_real_all(:, idx_val_RIS);
HLS_val  = HLS_real_all(:, idx_val_RIS);
% Test
Y_test   = Y_real_all(:, idx_test_RIS);
H_test   = H_real_all(:, idx_test_RIS);
HLS_test = HLS_real_all(:, idx_test_RIS);

% True complex test channels for metric computation
H_test_complex = H_RIS_all(:, idx_test_RIS);
H_LS_test_complex = H_LS_RIS(:, idx_test_RIS);

fprintf('  Train: %d | Val: %d | Test: %d\n', ...
    size(Y_train,2), size(Y_val,2), size(Y_test,2));

% =========================================================================
% MODEL 1: DNN
% Paper Section III:
%   "three fully-connected layers (256 hidden units, ReLU, batch
%    normalization) regress directly from the flattened complex pilot
%    vector to the channel vector"
% =========================================================================
fprintf('\n=== Training DNN ===\n');

% Input: 128 (flattened [real(y); imag(y)])
% Output: 128 (estimated [real(h); imag(h)])
% Architecture: 128 -> 256 (BN+ReLU) -> 256 (BN+ReLU) -> 256 (BN+ReLU) -> 128
% [PAPER]: 3 fully-connected layers, 256 hidden units, ReLU, batch norm

net_DNN = build_DNN(CONFIG2);
fprintf('  DNN parameters: %d\n', count_parameters_dlnet(net_DNN));

[net_DNN, hist_DNN, train_time_DNN, epoch_conv_DNN] = train_network(...
    net_DNN, Y_train, H_train, Y_val, H_val, CONFIG2, 'DNN');

% Evaluate DNN on test set
[H_DNN_test, t_inf_DNN] = evaluate_network(net_DNN, Y_test);
H_DNN_complex = H_DNN_test(1:N,:) + 1j*H_DNN_test(N+1:end,:);

% =========================================================================
% MODEL 2: CNN
% Paper Section III:
%   "a linear projection reshapes the pilot vector into an 8x8x2 image,
%    followed by two 3x3 convolutional layers (32 channels)"
% =========================================================================
fprintf('\n=== Training CNN ===\n');

net_CNN = build_CNN(CONFIG2);
fprintf('  CNN parameters: %d\n', count_parameters_dlnet(net_CNN));

% CNN needs image format input: reshape 128-vector -> 8x8x2
Y_img_train = reshape_to_image(Y_train, 8, 8);
Y_img_val   = reshape_to_image(Y_val,   8, 8);
Y_img_test  = reshape_to_image(Y_test,  8, 8);

[net_CNN, hist_CNN, train_time_CNN, epoch_conv_CNN] = train_network_img(...
    net_CNN, Y_img_train, H_train, Y_img_val, H_val, CONFIG2, 'CNN');

[H_CNN_test_flat, t_inf_CNN] = evaluate_network_img(net_CNN, Y_img_test);
H_CNN_complex = H_CNN_test_flat(1:N,:) + 1j*H_CNN_test_flat(N+1:end,:);

% =========================================================================
% MODEL 3: AUTOENCODER
% Paper Section III:
%   "symmetric encoder-decoder (256->64->256 units) that compresses the
%    pilot vector to a 64-dimensional bottleneck"
% =========================================================================
fprintf('\n=== Training Autoencoder ===\n');

net_AE = build_autoencoder(CONFIG2);
fprintf('  Autoencoder parameters: %d\n', count_parameters_dlnet(net_AE));

[net_AE, hist_AE, train_time_AE, epoch_conv_AE] = train_network(...
    net_AE, Y_train, H_train, Y_val, H_val, CONFIG2, 'Autoencoder');

[H_AE_test, t_inf_AE] = evaluate_network(net_AE, Y_test);
H_AE_complex = H_AE_test(1:N,:) + 1j*H_AE_test(N+1:end,:);

% =========================================================================
% MODEL 4: CHANNELNET (SRCNN + DnCNN)
% Paper Section III:
%   "the LS estimate h_LS (reshaped to 8x8x2) is first passed through an
%    SRCNN super-resolution stage (9x9, 1x1, 5x5 convolutions) and then
%    through an 8-layer residual DnCNN denoiser, which predicts a noise
%    residual that is SUBTRACTED from the SRCNN output"
% =========================================================================
fprintf('\n=== Training ChannelNet ===\n');

% ChannelNet input: LS estimate reshaped to 8x8x2
HLS_img_train = reshape_to_image(HLS_train, 8, 8);
HLS_img_val   = reshape_to_image(HLS_val,   8, 8);
HLS_img_test  = reshape_to_image(HLS_test,  8, 8);

[net_ChannelNet, hist_CN, train_time_CN, epoch_conv_CN] = ...
    build_and_train_ChannelNet(CONFIG2, ...
    HLS_img_train, H_train, HLS_img_val, H_val, ...
    [], 'RIS_SV', false);

n_params_CN = count_parameters_dlnet(net_ChannelNet);
fprintf('  ChannelNet parameters: %d\n', n_params_CN);
fprintf('  Reference (paper): 238,436\n');

[H_CN_test_flat, t_inf_CN] = evaluate_channelnet(net_ChannelNet, HLS_img_test);
H_CN_complex = H_CN_test_flat(1:N,:) + 1j*H_CN_test_flat(N+1:end,:);

% Save ChannelNet checkpoint (needed by Phase 3 for VehA pretraining)
% Note: Phase 3 pretrains on VehA, not RIS/SV. This is the RIS/SV model.
% The VehA pretraining will be done in Phase 3.
save('checkpoints/channelnet_RIS_SV.mat', 'net_ChannelNet', 'hist_CN', ...
     'n_params_CN', 'CONFIG2');

% =========================================================================
% PER-SNR EVALUATION ON TEST SET
% Reproduce Table I structure
% =========================================================================
fprintf('\n=== Per-SNR Evaluation (Table I) ===\n');

model_names = {'LS', 'LMMSE', 'DNN', 'CNN', 'Autoencoder', 'ChannelNet'};
n_models = length(model_names);
n_snr    = length(SNR_dB_RIS);

NMSE_dB_table = zeros(n_models, n_snr);

for snr_idx = 1:n_snr
    snr_db = SNR_dB_RIS(snr_idx);
    sigma2 = 10^(-snr_db/10);
    
    % Get test samples for this SNR
    test_snr_mask = (SNR_RIS_labels(idx_test_RIS) == snr_db);
    test_idx_snr  = idx_test_RIS(test_snr_mask);
    
    H_t  = H_RIS_all(:, test_idx_snr);    % true channels
    Y_t  = Y_RIS_all(:, test_idx_snr);    % observations
    HLS_t= H_LS_RIS(:, test_idx_snr);     % LS estimates
    
    % 1. LS
    [~,~,nmse_db] = compute_metrics(H_t, HLS_t);
    NMSE_dB_table(1, snr_idx) = nmse_db;
    
    % 2. LMMSE  (Paper Eq 2)
    W = Rh_RIS * X * ((X' * Rh_RIS * X + sigma2*eye(N)) \ eye(N));
    H_lmmse = W * Y_t;
    [~,~,nmse_db] = compute_metrics(H_t, H_lmmse);
    NMSE_dB_table(2, snr_idx) = nmse_db;
    
    % 3. DNN
    Y_t_real = [real(Y_t); imag(Y_t)];
    H_dnn_out = evaluate_network(net_DNN, Y_t_real);
    H_dnn_c = H_dnn_out(1:N,:) + 1j*H_dnn_out(N+1:end,:);
    [~,~,nmse_db] = compute_metrics(H_t, H_dnn_c);
    NMSE_dB_table(3, snr_idx) = nmse_db;
    
    % 4. CNN
    Y_t_img = reshape_to_image([real(Y_t); imag(Y_t)], 8, 8);
    H_cnn_out = evaluate_network_img(net_CNN, Y_t_img);
    H_cnn_c = H_cnn_out(1:N,:) + 1j*H_cnn_out(N+1:end,:);
    [~,~,nmse_db] = compute_metrics(H_t, H_cnn_c);
    NMSE_dB_table(4, snr_idx) = nmse_db;
    
    % 5. Autoencoder
    H_ae_out = evaluate_network(net_AE, Y_t_real);
    H_ae_c = H_ae_out(1:N,:) + 1j*H_ae_out(N+1:end,:);
    [~,~,nmse_db] = compute_metrics(H_t, H_ae_c);
    NMSE_dB_table(5, snr_idx) = nmse_db;
    
    % 6. ChannelNet
    HLS_t_img = reshape_to_image([real(HLS_t); imag(HLS_t)], 8, 8);
    H_cn_out = evaluate_channelnet(net_ChannelNet, HLS_t_img);
    H_cn_c = H_cn_out(1:N,:) + 1j*H_cn_out(N+1:end,:);
    [~,~,nmse_db] = compute_metrics(H_t, H_cn_c);
    NMSE_dB_table(6, snr_idx) = nmse_db;
end

% Print Table I
fprintf('\n--- TABLE I: NMSE (dB) vs SNR, RIS Test Split ---\n');
fprintf('%-14s', 'Model');
for i = 1:n_snr
    fprintf('%8d dB', SNR_dB_RIS(i));
end
fprintf('\n');
fprintf('%s\n', repmat('-', 1, 14 + n_snr*10));
for m = 1:n_models
    fprintf('%-14s', model_names{m});
    fprintf('%10.2f', NMSE_dB_table(m,:));
    fprintf('\n');
end

fprintf('\n--- Paper Table I Reference ---\n');
paper_table = [-0.03, -9.96, -20.03, -29.97;   % LS
               -3.01,-10.38, -20.07, -29.98;   % LMMSE
               -1.96, -8.29, -11.63, -12.23;   % DNN
               -2.39, -9.36, -14.20, -15.22;   % CNN
               -0.65, -2.29,  -2.55,  -2.56;   % Autoencoder
               -2.83, -9.48, -15.01, -16.33];  % ChannelNet
fprintf('%-14s', 'Model');
for i = 1:n_snr, fprintf('%8d dB', SNR_dB_RIS(i)); end
fprintf('\n');
for m = 1:n_models
    fprintf('%-14s', model_names{m});
    fprintf('%10.2f', paper_table(m,:));
    fprintf('\n');
end

% =========================================================================
% FIGURE 1: NMSE (dB) vs SNR
% Paper Fig 1: "NMSE (dB) vs. SNR for all six estimators"
% =========================================================================
fprintf('\n--- Generating Figure 1 ---\n');
fig1 = figure('Name','Fig1_NMSE_vs_SNR','Position',[100 100 600 450]);
colors = {'b','r','g','m','c','k'};
markers = {'o','^','s','d','v','p'};
hold on;
for m = 1:n_models
    plot(SNR_dB_RIS, NMSE_dB_table(m,:), ...
        [colors{m}, '-', markers{m}], ...
        'LineWidth', 1.5, 'MarkerSize', 7, ...
        'DisplayName', model_names{m});
end
hold off;
xlabel('SNR (dB)', 'FontSize', 12);
ylabel('NMSE (dB)', 'FontSize', 12);
title('NMSE (dB) vs SNR — RIS Estimators', 'FontSize', 13);
legend('Location','southwest', 'FontSize', 10);
grid on;
xlim([-2, 32]);
saveas(fig1, 'figures/Fig1_NMSE_vs_SNR.png');
saveas(fig1, 'figures/Fig1_NMSE_vs_SNR.fig');
fprintf('  Saved figures/Fig1_NMSE_vs_SNR\n');

% =========================================================================
% MODEL SIZE SUMMARY
% Paper Section VI.F
% =========================================================================
fprintf('\n--- Model Parameter Counts (Paper Section VI.F) ---\n');
fprintf('%-15s  %12s  %12s\n', 'Model', 'MATLAB Count', 'Paper Ref');
fprintf('%-15s  %12d  %12d\n', 'ChannelNet', n_params_CN, 238436);
fprintf('%-15s  %12d  %12d\n', 'DNN', count_parameters_dlnet(net_DNN), 132224);
fprintf('%-15s  %12d  %12d\n', 'Autoencoder', count_parameters_dlnet(net_AE), 99008);
fprintf('%-15s  %12d  %12d\n', 'CNN', count_parameters_dlnet(net_CNN), 26946);

% =========================================================================
% INFERENCE TIME SUMMARY
% Paper Section VI.F: "0.30 ms/sample on CPU"
% =========================================================================
fprintf('\n--- Inference Time (ms/sample) ---\n');
fprintf('  ChannelNet: %.4f ms (Paper ref: 0.30 ms)\n', t_inf_CN * 1000);
fprintf('  DNN:        %.4f ms\n', t_inf_DNN * 1000);
fprintf('  CNN:        %.4f ms\n', t_inf_CNN * 1000);
fprintf('  Autoencoder:%.4f ms\n', t_inf_AE * 1000);

% =========================================================================
% TRAINING TIME SUMMARY
% =========================================================================
fprintf('\n--- Training Times ---\n');
fprintf('  DNN:         %.1f s  (converged epoch: %d)\n', train_time_DNN, epoch_conv_DNN);
fprintf('  CNN:         %.1f s  (converged epoch: %d)\n', train_time_CNN, epoch_conv_CNN);
fprintf('  Autoencoder: %.1f s  (converged epoch: %d)\n', train_time_AE, epoch_conv_AE);
fprintf('  ChannelNet:  %.1f s  (converged epoch: %d)\n', train_time_CN, epoch_conv_CN);

% =========================================================================
% SAVE RESULTS
% =========================================================================
fprintf('\n--- Saving phase2_results.mat ---\n');
save('results/phase2_results.mat', ...
    'CONFIG2', 'NMSE_dB_table', 'model_names', 'SNR_dB_RIS', ...
    'paper_table', ...
    'net_DNN', 'net_CNN', 'net_AE', 'net_ChannelNet', ...
    'hist_DNN', 'hist_CNN', 'hist_AE', 'hist_CN', ...
    'train_time_DNN', 'train_time_CNN', 'train_time_AE', 'train_time_CN', ...
    'epoch_conv_DNN', 'epoch_conv_CNN', 'epoch_conv_AE', 'epoch_conv_CN', ...
    't_inf_DNN', 't_inf_CNN', 't_inf_AE', 't_inf_CN', ...
    'n_params_CN', ...
    '-v7.3');

fprintf('  Saved: results/phase2_results.mat\n');
fprintf('\n=== PHASE 2 COMPLETE ===\n');


% =========================================================================
% LOCAL FUNCTIONS: Network builders and trainers
% =========================================================================

function net = build_DNN(cfg)
% Paper Section III: DNN
% "three fully-connected layers (256 hidden units, ReLU, batch normalization)
%  regress directly from the flattened complex pilot vector to the channel"
% Input: 128 (2N real), Output: 128 (2N real)
% [PAPER]: 3 FC layers, 256 units, ReLU, BN
% Architecture: 128 -> 256(BN+ReLU) -> 256(BN+ReLU) -> 256(BN+ReLU) -> 128
% [NOT SPECIFIED IN PAPER]: output activation (linear assumed)

    layers = [
        featureInputLayer(2*cfg.N, 'Normalization','none', 'Name','input')
        fullyConnectedLayer(cfg.DNN_hidden, 'Name','fc1')
        batchNormalizationLayer('Name','bn1')
        reluLayer('Name','relu1')
        fullyConnectedLayer(cfg.DNN_hidden, 'Name','fc2')
        batchNormalizationLayer('Name','bn2')
        reluLayer('Name','relu2')
        fullyConnectedLayer(cfg.DNN_hidden, 'Name','fc3')
        batchNormalizationLayer('Name','bn3')
        reluLayer('Name','relu3')
        fullyConnectedLayer(2*cfg.N, 'Name','output')
        regressionLayer('Name','regout')
    ];
    net = layerGraph(layers);
    net = assembleNetwork(net);
end

function net = build_CNN(cfg)
% Paper Section III: CNN
% "a linear projection reshapes the pilot vector into an 8x8x2 image,
%  followed by two 3x3 convolutional layers (32 channels)"
% Input: 8x8x2 image, Output: 128 flattened
% [NOT SPECIFIED IN PAPER]: how output is produced (flatten + FC assumed)

    layers = [
        imageInputLayer([cfg.img_rows cfg.img_cols 2], 'Normalization','none','Name','input')
        convolution2dLayer([cfg.CNN_ksize cfg.CNN_ksize], cfg.CNN_filters, ...
            'Padding','same', 'Name','conv1')
        reluLayer('Name','relu1')
        convolution2dLayer([cfg.CNN_ksize cfg.CNN_ksize], cfg.CNN_filters, ...
            'Padding','same', 'Name','conv2')
        reluLayer('Name','relu2')
        flattenLayer('Name','flatten')
        fullyConnectedLayer(2*cfg.N, 'Name','output')
        regressionLayer('Name','regout')
    ];
    net = layerGraph(layers);
    net = assembleNetwork(net);
end

function net = build_autoencoder(cfg)
% Paper Section III: Autoencoder
% "symmetric encoder-decoder (256->64->256 units) that compresses the
%  pilot vector to a 64-dimensional bottleneck before reconstructing channel"
% Input: 128 (2N), Output: 128 (2N)
% [PAPER]: 256->64->256 symmetric
% [NOT SPECIFIED IN PAPER]: activations, BN in AE layers

    layers = [
        featureInputLayer(2*cfg.N, 'Normalization','none', 'Name','input')
        % Encoder
        fullyConnectedLayer(cfg.AE_hidden, 'Name','enc1')
        reluLayer('Name','relu_enc1')
        fullyConnectedLayer(cfg.AE_bottleneck, 'Name','bottleneck')
        reluLayer('Name','relu_bn')
        % Decoder
        fullyConnectedLayer(cfg.AE_hidden, 'Name','dec1')
        reluLayer('Name','relu_dec1')
        fullyConnectedLayer(2*cfg.N, 'Name','output')
        regressionLayer('Name','regout')
    ];
    net = layerGraph(layers);
    net = assembleNetwork(net);
end

function [net, history, train_time, epoch_conv] = train_network(...
    net, X_train, Y_train, X_val, Y_val, cfg, name)
% Generic training loop for flat-input networks (DNN, Autoencoder)
% Paper: Adam optimizer, MSE loss, best-validation-loss checkpointing

    opts = trainingOptions('adam', ...
        'InitialLearnRate', cfg.lr, ...
        'MaxEpochs', cfg.max_epochs, ...
        'MiniBatchSize', cfg.batch_size, ...
        'ValidationData', {X_train', Y_train'}, ...
        'ValidationFrequency', 10, ...
        'Plots', 'none', ...
        'Verbose', false, ...
        'Shuffle', 'every-epoch', ...
        'OutputFcn', @(info)false);
    
    % Use custom training to enable best-validation checkpointing
    fprintf('  Training %s (max %d epochs)...\n', name, cfg.max_epochs);
    
    [net, history, train_time, epoch_conv] = custom_train_flat(...
        net, X_train, Y_train, X_val, Y_val, cfg, name);
end

function [net, history, train_time, epoch_conv] = custom_train_flat(...
    net, X_train, Y_train, X_val, Y_val, cfg, name)
% Custom training loop for flat networks
% [PAPER]: Adam, MSE, best-validation-loss checkpointing

    N_train = size(X_train, 2);
    batch_size = cfg.batch_size;
    n_batches = floor(N_train / batch_size);
    
    % Convert to dlarray for custom loop
    % We will use the trainNetwork API with custom validation
    % and implement checkpointing via best val loss tracking
    
    best_val_loss = Inf;
    best_net = net;
    epoch_conv = 1;
    history = struct('train_loss', zeros(1, cfg.max_epochs), ...
                     'val_loss',   zeros(1, cfg.max_epochs));
    
    t_start = tic;
    
    % Adam state
    avg_grad   = [];
    avg_sq_grad = [];
    iter = 0;
    
    % Convert network to dlnetwork for custom loop
    dlnet = dlnetwork(layerGraph(net.Layers));
    
    for epoch = 1:cfg.max_epochs
        % Shuffle training data
        perm = randperm(N_train);
        X_shuf = X_train(:, perm);
        Y_shuf = Y_train(:, perm);
        
        epoch_loss = 0;
        for b = 1:n_batches
            idx_b = (b-1)*batch_size + 1 : b*batch_size;
            X_b = single(X_shuf(:, idx_b)');
            Y_b = single(Y_shuf(:, idx_b)');
            
            dlX = dlarray(X_b, 'BC');
            dlY = dlarray(Y_b, 'BC');
            
            [loss, grad] = dlfeval(@model_loss_flat, dlnet, dlX, dlY);
            
            iter = iter + 1;
            [dlnet, avg_grad, avg_sq_grad] = adamupdate(...
                dlnet, grad, avg_grad, avg_sq_grad, iter, cfg.lr);
            
            epoch_loss = epoch_loss + extractdata(loss);
        end
        
        history.train_loss(epoch) = epoch_loss / n_batches;
        
        % Validation loss
        X_v = dlarray(single(X_val'), 'BC');
        Y_v = dlarray(single(Y_val'), 'BC');
        val_loss = dlfeval(@model_loss_flat, dlnet, X_v, Y_v);
        history.val_loss(epoch) = extractdata(val_loss);
        
        % [PAPER]: checkpoint on best validation loss
        if history.val_loss(epoch) < best_val_loss
            best_val_loss = history.val_loss(epoch);
            best_dlnet = dlnet;
            epoch_conv = epoch;
        end
        
        if mod(epoch, 10) == 0
            fprintf('    Epoch %3d/%d | Train Loss: %.6f | Val Loss: %.6f\n', ...
                epoch, cfg.max_epochs, history.train_loss(epoch), history.val_loss(epoch));
        end
    end
    
    train_time = toc(t_start);
    
    % Return best network (convert back)
    net = best_dlnet;  % return dlnetwork
    fprintf('  %s training done: %.1f s, best epoch: %d\n', name, train_time, epoch_conv);
end

function [loss, grad] = model_loss_flat(dlnet, X, Y)
% MSE loss for flat networks
    Y_pred = forward(dlnet, X);
    loss = mean((Y_pred - Y).^2, 'all');
    grad = dlgradient(loss, dlnet.Learnables);
end

function [net, history, train_time, epoch_conv] = train_network_img(...
    net, X_img_train, Y_train, X_img_val, Y_val, cfg, name)
% Training for image-input networks (CNN)
    fprintf('  Training %s (max %d epochs)...\n', name, cfg.max_epochs);
    
    N_train = size(X_img_train, 4);
    batch_size = cfg.batch_size;
    n_batches = floor(N_train / batch_size);
    
    best_val_loss = Inf;
    epoch_conv = 1;
    history = struct('train_loss', zeros(1, cfg.max_epochs), ...
                     'val_loss',   zeros(1, cfg.max_epochs));
    
    dlnet = dlnetwork(layerGraph(net.Layers));
    avg_grad = [];
    avg_sq_grad = [];
    iter = 0;
    t_start = tic;
    
    for epoch = 1:cfg.max_epochs
        perm = randperm(N_train);
        X_shuf = X_img_train(:,:,:,perm);
        Y_shuf = Y_train(:, perm);
        
        epoch_loss = 0;
        for b = 1:n_batches
            idx_b = (b-1)*batch_size + 1 : b*batch_size;
            X_b = single(X_shuf(:,:,:,idx_b));
            Y_b = single(Y_shuf(:, idx_b)');
            
            dlX = dlarray(X_b, 'SSCB');
            dlY = dlarray(Y_b, 'BC');
            
            [loss, grad] = dlfeval(@model_loss_img, dlnet, dlX, dlY);
            
            iter = iter + 1;
            [dlnet, avg_grad, avg_sq_grad] = adamupdate(...
                dlnet, grad, avg_grad, avg_sq_grad, iter, cfg.lr);
            
            epoch_loss = epoch_loss + extractdata(loss);
        end
        
        history.train_loss(epoch) = epoch_loss / n_batches;
        
        dlX_v = dlarray(single(X_img_val), 'SSCB');
        dlY_v = dlarray(single(Y_val'), 'BC');
        val_loss = dlfeval(@model_loss_img, dlnet, dlX_v, dlY_v);
        history.val_loss(epoch) = extractdata(val_loss);
        
        if history.val_loss(epoch) < best_val_loss
            best_val_loss = history.val_loss(epoch);
            best_dlnet = dlnet;
            epoch_conv = epoch;
        end
        
        if mod(epoch, 10) == 0
            fprintf('    Epoch %3d/%d | Train: %.6f | Val: %.6f\n', ...
                epoch, cfg.max_epochs, history.train_loss(epoch), history.val_loss(epoch));
        end
    end
    
    train_time = toc(t_start);
    net = best_dlnet;
    fprintf('  %s done: %.1f s, best epoch: %d\n', name, train_time, epoch_conv);
end

function [loss, grad] = model_loss_img(dlnet, X_img, Y)
    Y_pred = forward(dlnet, X_img);
    loss = mean((Y_pred - Y).^2, 'all');
    grad = dlgradient(loss, dlnet.Learnables);
end

function [H_est, inf_time_per_sample] = evaluate_network(net, X_test)
% Evaluate flat network on test data
    n_test = size(X_test, 2);
    dlX = dlarray(single(X_test'), 'BC');
    t_start = tic;
    Y_pred = predict(net, dlX);
    t_inf = toc(t_start);
    H_est = double(extractdata(Y_pred))';
    inf_time_per_sample = t_inf / n_test;
end

function [H_est, inf_time_per_sample] = evaluate_network_img(net, X_img_test)
    n_test = size(X_img_test, 4);
    dlX = dlarray(single(X_img_test), 'SSCB');
    t_start = tic;
    Y_pred = predict(net, dlX);
    t_inf = toc(t_start);
    H_est = double(extractdata(Y_pred))';
    inf_time_per_sample = t_inf / n_test;
end

% ChannelNet builder and trainer (exported as standalone for reuse in Phase 3)
function [net, history, train_time, epoch_conv] = build_and_train_ChannelNet(...
    cfg, HLS_img_train, H_train, HLS_img_val, H_val, ...
    pretrained_net, checkpoint_name, freeze_first_layer)
% Build and train ChannelNet (SRCNN + DnCNN residual denoiser)
%
% Paper Section III (ChannelNet):
%   - SRCNN: 9x9 -> 1x1 -> 5x5 convolutions
%   - DnCNN: 8-layer residual denoiser
%   - DnCNN predicts noise residual SUBTRACTED from SRCNN output
%
% Inputs:
%   pretrained_net     - dlnetwork or [] for random init
%   checkpoint_name    - string for saving
%   freeze_first_layer - logical, freeze first SRCNN conv (for transfer)

    if nargin < 6, pretrained_net = []; end
    if nargin < 7, checkpoint_name = 'channelnet'; end
    if nargin < 8, freeze_first_layer = false; end
    
    % Build ChannelNet as dlnetwork
    dlnet = build_ChannelNet_dlnetwork(cfg, pretrained_net);
    
    % Freeze first SRCNN layer if transfer learning
    if freeze_first_layer
        % [PAPER]: "first SRCNN convolutional layer is frozen
        %           (10,432 of 238,436 parameters, 4.4%)"
        dlnet = freeze_srcnn_layer1(dlnet);
        fprintf('  Transfer mode: first SRCNN layer frozen\n');
    end
    
    N_train = size(HLS_img_train, 4);
    batch_size = cfg.batch_size;
    n_batches = floor(N_train / batch_size);
    
    if freeze_first_layer
        max_ep = 60;  % [PAPER] fine-tuning: 60 epochs
    else
        max_ep = cfg.max_epochs;
    end
    
    best_val_loss = Inf;
    best_net = dlnet;
    epoch_conv = 1;
    history = struct('train_loss', zeros(1, max_ep), ...
                     'val_loss',   zeros(1, max_ep));
    
    avg_grad    = [];
    avg_sq_grad = [];
    iter = 0;
    t_start = tic;
    
    for epoch = 1:max_ep
        perm = randperm(N_train);
        X_shuf = HLS_img_train(:,:,:,perm);
        Y_shuf = H_train(:, perm);
        
        epoch_loss = 0;
        for b = 1:n_batches
            idx_b = (b-1)*batch_size + 1 : b*batch_size;
            X_b = single(X_shuf(:,:,:,idx_b));
            Y_b = single(Y_shuf(:, idx_b)');
            
            dlX = dlarray(X_b, 'SSCB');
            dlY = dlarray(Y_b, 'BC');
            
            [loss, grad] = dlfeval(@channelnet_loss, dlnet, dlX, dlY);
            
            iter = iter + 1;
            [dlnet, avg_grad, avg_sq_grad] = adamupdate(...
                dlnet, grad, avg_grad, avg_sq_grad, iter, cfg.lr);
            
            epoch_loss = epoch_loss + extractdata(loss);
        end
        
        history.train_loss(epoch) = epoch_loss / n_batches;
        
        dlX_v = dlarray(single(HLS_img_val), 'SSCB');
        dlY_v = dlarray(single(H_val'), 'BC');
        val_loss = dlfeval(@channelnet_loss, dlnet, dlX_v, dlY_v);
        history.val_loss(epoch) = extractdata(val_loss);
        
        % [PAPER]: checkpointing on best validation loss
        if history.val_loss(epoch) < best_val_loss
            best_val_loss = history.val_loss(epoch);
            best_net = dlnet;
            epoch_conv = epoch;
        end
        
        if mod(epoch, 10) == 0
            fprintf('    Epoch %3d/%d | Train: %.6f | Val: %.6f\n', ...
                epoch, max_ep, history.train_loss(epoch), history.val_loss(epoch));
        end
    end
    
    train_time = toc(t_start);
    net = best_net;
    fprintf('  ChannelNet (%s) done: %.1f s, best epoch: %d\n', ...
        checkpoint_name, train_time, epoch_conv);
    
    save(sprintf('checkpoints/channelnet_%s.mat', checkpoint_name), ...
        'net', 'history', 'cfg');
end

function [loss, grad] = channelnet_loss(dlnet, X_img, Y_flat)
% ChannelNet forward: SRCNN output - DnCNN residual
% Paper: "DnCNN predicts a noise residual that is SUBTRACTED from SRCNN output"
    Y_pred = channelnet_forward(dlnet, X_img);
    loss = mean((Y_pred - Y_flat).^2, 'all');
    grad = dlgradient(loss, dlnet.Learnables);
end

function Y_pred = channelnet_forward(dlnet, X_img)
% Two-stage forward pass:
% Stage 1: SRCNN (layers named srcnn_*)
% Stage 2: DnCNN applied to SRCNN output, result subtracted (residual)
% [PAPER]: "DnCNN predicts a noise residual that is SUBTRACTED from SRCNN output"

    % Pass through SRCNN stage
    srcnn_out = forward(dlnet, X_img, 'Outputs', 'srcnn_out');
    
    % Pass SRCNN output through DnCNN stage
    % The DnCNN gets the SRCNN output as input
    % [PAPER]: residual subtraction
    residual = forward(dlnet, X_img, 'Outputs', 'dncnn_out');
    
    % Final estimate = SRCNN output - DnCNN residual
    % Flatten to 2N vector
    srcnn_flat = reshape(srcnn_out, [], size(srcnn_out,4));
    res_flat   = reshape(residual,  [], size(residual,4));
    
    Y_pred = srcnn_flat - res_flat;
end

function dlnet = build_ChannelNet_dlnetwork(cfg, pretrained_net)
% Build ChannelNet as dlnetwork
%
% Paper Section III:
%   SRCNN: 9x9 (c1 channels), 1x1 (c2 channels), 5x5 (2 channels)
%   DnCNN: 8 layers, predicts residual
%
% Architecture uses layerGraph with two named "outputs" for the
% two-stage (SRCNN + DnCNN residual subtraction) forward pass.
%
% Since MATLAB dlnetwork does not natively support arithmetic between
% outputs, we implement the residual subtraction in the loss/forward
% function rather than in the graph.

    c1 = cfg.SRCNN_c1;  % [NOT SPECIFIED IN PAPER] 64
    c2 = cfg.SRCNN_c2;  % [NOT SPECIFIED IN PAPER] 32
    c3 = 2;             % output: 2 channels (real/imag)
    dc = cfg.DnCNN_channels;  % [NOT SPECIFIED IN PAPER] 64
    
    % --- Build as single sequential network ---
    % Input: 8x8x2 LS estimate
    % SRCNN stage: 3 convolutions
    % DnCNN stage: 8 layers
    % The network outputs a single tensor; we split SRCNN/DnCNN
    % at evaluation time using named layers.
    
    % SRCNN + DnCNN in one graph with branching
    lgraph = layerGraph();
    
    % Input
    lgraph = addLayers(lgraph, imageInputLayer([8 8 2], ...
        'Normalization','none', 'Name','input'));
    
    % SRCNN Stage (Paper: 9x9, 1x1, 5x5)
    lgraph = addLayers(lgraph, convolution2dLayer([cfg.SRCNN_f1 cfg.SRCNN_f1], c1, ...
        'Padding','same', 'Name','srcnn_conv1'));
    lgraph = addLayers(lgraph, reluLayer('Name','srcnn_relu1'));
    lgraph = addLayers(lgraph, convolution2dLayer([cfg.SRCNN_f2 cfg.SRCNN_f2], c2, ...
        'Padding','same', 'Name','srcnn_conv2'));
    lgraph = addLayers(lgraph, reluLayer('Name','srcnn_relu2'));
    lgraph = addLayers(lgraph, convolution2dLayer([cfg.SRCNN_f3 cfg.SRCNN_f3], c3, ...
        'Padding','same', 'Name','srcnn_conv3'));
    % srcnn_conv3 output is the SRCNN estimate (8x8x2)
    lgraph = addLayers(lgraph, reluLayer('Name','srcnn_out'));  % named output point
    
    % DnCNN Stage (Paper: 8 layers)
    % DnCNN takes input from SRCNN output (srcnn_out)
    % [NOT SPECIFIED IN PAPER]: DnCNN filter size (using 3x3 standard)
    lgraph = addLayers(lgraph, convolution2dLayer([3 3], dc, ...
        'Padding','same', 'Name','dncnn_conv1'));
    lgraph = addLayers(lgraph, reluLayer('Name','dncnn_relu1'));
    
    for l = 2:cfg.DnCNN_layers-1
        lgraph = addLayers(lgraph, convolution2dLayer([3 3], dc, ...
            'Padding','same', 'Name', sprintf('dncnn_conv%d', l)));
        lgraph = addLayers(lgraph, batchNormalizationLayer('Name', sprintf('dncnn_bn%d', l)));
        lgraph = addLayers(lgraph, reluLayer('Name', sprintf('dncnn_relu%d', l)));
    end
    
    % Final DnCNN layer: output 2 channels (residual in real/imag)
    lgraph = addLayers(lgraph, convolution2dLayer([3 3], c3, ...
        'Padding','same', 'Name', sprintf('dncnn_conv%d', cfg.DnCNN_layers)));
    lgraph = addLayers(lgraph, reluLayer('Name','dncnn_out'));  % named output point
    
    % Connect layers
    lgraph = connectLayers(lgraph, 'input',       'srcnn_conv1');
    lgraph = connectLayers(lgraph, 'srcnn_conv1', 'srcnn_relu1');
    lgraph = connectLayers(lgraph, 'srcnn_relu1', 'srcnn_conv2');
    lgraph = connectLayers(lgraph, 'srcnn_conv2', 'srcnn_relu2');
    lgraph = connectLayers(lgraph, 'srcnn_relu2', 'srcnn_conv3');
    lgraph = connectLayers(lgraph, 'srcnn_conv3', 'srcnn_out');
    
    % DnCNN branch from srcnn_out
    lgraph = connectLayers(lgraph, 'srcnn_out',   'dncnn_conv1');
    lgraph = connectLayers(lgraph, 'dncnn_conv1', 'dncnn_relu1');
    
    prev = 'dncnn_relu1';
    for l = 2:cfg.DnCNN_layers-1
        lgraph = connectLayers(lgraph, prev, sprintf('dncnn_conv%d', l));
        lgraph = connectLayers(lgraph, sprintf('dncnn_conv%d',l), sprintf('dncnn_bn%d',l));
        lgraph = connectLayers(lgraph, sprintf('dncnn_bn%d',l),   sprintf('dncnn_relu%d',l));
        prev = sprintf('dncnn_relu%d', l);
    end
    lgraph = connectLayers(lgraph, prev, sprintf('dncnn_conv%d', cfg.DnCNN_layers));
    lgraph = connectLayers(lgraph, sprintf('dncnn_conv%d', cfg.DnCNN_layers), 'dncnn_out');
    
    % Create dlnetwork (multi-output)
    dlnet = dlnetwork(lgraph, 'Initialize', true);
    
    % If pretrained weights provided, copy them
    if ~isempty(pretrained_net)
        dlnet = copy_weights(dlnet, pretrained_net);
    end
    
    dlnet_out = dlnet;
    dlnet = dlnet_out;
end

function dlnet_frozen = freeze_srcnn_layer1(dlnet)
% Freeze the first SRCNN convolutional layer
% Paper: "first SRCNN convolutional layer is frozen
%         (10,432 of 238,436 parameters, 4.4%)"
% In MATLAB dlnetwork, freezing = setting Learnables for that layer
% to have zero gradient (remove from Learnables table)

    % The first SRCNN layer is named 'srcnn_conv1'
    % Mark it as non-learnable
    learnables = dlnet.Learnables;
    
    % Find rows for srcnn_conv1
    mask_freeze = strcmp(learnables.Layer, 'srcnn_conv1');
    
    if sum(mask_freeze) == 0
        warning('Could not find srcnn_conv1 in Learnables. Check layer names.');
    end
    
    % Count frozen parameters
    n_frozen = 0;
    for r = find(mask_freeze)'
        val = learnables.Value{r};
        n_frozen = n_frozen + numel(val);
    end
    fprintf('  Frozen parameters: %d (paper reference: 10,432)\n', n_frozen);
    
    % Remove frozen layers from Learnables (MATLAB approach)
    learnables.Frozen(mask_freeze) = true;  % MATLAB R2023b+ supports Frozen column
    
    try
        dlnet.Learnables = learnables;
    catch
        % Older MATLAB: use different approach
        % Remove srcnn_conv1 rows from Learnables
        dlnet.Learnables = learnables(~mask_freeze, :);
        warning('Freezing via Learnables removal (older MATLAB). Gradients for srcnn_conv1 will still compute but not update.');
    end
    
    dlnet_frozen = dlnet;
end

function dlnet_new = copy_weights(dlnet_new, dlnet_src)
% Copy learned weights from source to target network (same architecture)
    try
        src_learnables = dlnet_src.Learnables;
        new_learnables = dlnet_new.Learnables;
        
        for r = 1:height(src_learnables)
            layer_name = src_learnables.Layer{r};
            param_name = src_learnables.Parameter{r};
            
            % Find matching row in new network
            match = strcmp(new_learnables.Layer, layer_name) & ...
                    strcmp(new_learnables.Parameter, param_name);
            
            if any(match) && isequal(size(src_learnables.Value{r}), size(new_learnables.Value{r}))
                new_learnables.Value(match) = src_learnables.Value(r);
            end
        end
        dlnet_new.Learnables = new_learnables;
    catch ME
        warning('Weight copy failed: %s. Using random init.', ME.message);
    end
end

function [H_est, inf_time_per_sample] = evaluate_channelnet(dlnet, HLS_img_test)
% Evaluate ChannelNet on image-format test data
% Returns flattened 2N x M real matrix

    n_test = size(HLS_img_test, 4);
    dlX = dlarray(single(HLS_img_test), 'SSCB');
    
    t_start = tic;
    % Two-stage forward: SRCNN - DnCNN residual
    srcnn_out = forward(dlnet, dlX, 'Outputs', 'srcnn_out');
    dncnn_out = forward(dlnet, dlX, 'Outputs', 'dncnn_out');
    t_inf = toc(t_start);
    
    srcnn_flat = reshape(extractdata(srcnn_out), [], n_test);
    dncnn_flat = reshape(extractdata(dncnn_out), [], n_test);
    
    % Paper: final = SRCNN - DnCNN residual
    H_est = double(srcnn_flat - dncnn_flat);
    inf_time_per_sample = t_inf / n_test;
end

function X_img = reshape_to_image(X_flat, rows, cols)
% Reshape 2N x M flat matrix to rows x cols x 2 x M image tensor
    [dim2N, M] = size(X_flat);
    N = dim2N / 2;
    X_img = zeros(rows, cols, 2, M, 'single');
    X_img(:,:,1,:) = reshape(X_flat(1:N, :),   rows, cols, 1, M);
    X_img(:,:,2,:) = reshape(X_flat(N+1:end,:), rows, cols, 1, M);
end

function n = count_parameters_dlnet(net)
% Count total learnable parameters in a network
    try
        if isa(net, 'dlnetwork')
            learnables = net.Learnables;
            n = 0;
            for r = 1:height(learnables)
                n = n + numel(learnables.Value{r});
            end
        elseif isa(net, 'SeriesNetwork') || isa(net, 'DAGNetwork')
            n = sum(arrayfun(@(l) numel(l.Weights) + numel(l.Bias), ...
                net.Layers(arrayfun(@(l) isprop(l,'Weights'), net.Layers))));
        else
            n = -1;
        end
    catch
        n = -1;
    end
end
