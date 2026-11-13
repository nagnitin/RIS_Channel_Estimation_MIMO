% =========================================================================
% PHASE_1_DATA_AND_CLASSICAL_ESTIMATORS.m
%
% Paper: "SNR-Generalization Limits and Transfer Learning for
%         LS-Initialized Deep Channel Estimation in RIS-Assisted
%         MIMO Systems"
%
% Implements:
%   - Section II  : System model, LS, LMMSE estimators
%   - Section V   : Dataset generation (RIS/SV, VehA, SUI-5)
%   - Equation (1): y = X^H h + n
%   - Equation (2): LMMSE estimator
%
% Outputs: data/phase1_data.mat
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
fprintf(' PHASE 1: DATA GENERATION + CLASSICAL ESTIMATORS\n');
fprintf('=============================================================\n\n');

% -------------------------------------------------------------------------
% CONFIGURATION
% All values explicitly from the paper are marked [PAPER].
% Values NOT specified in the paper are marked [NOT SPECIFIED IN PAPER]
% and collected here so they can be changed without touching science code.
% -------------------------------------------------------------------------
CONFIG = struct();

% [PAPER] System dimensions
CONFIG.N = 64;          % Channel vector dimension (8x8 RIS panel)
CONFIG.P = 64;          % Number of pilots (N=P=64 block pilots)
CONFIG.RIS_rows = 8;    % [PAPER] 8x8 RIS panel
CONFIG.RIS_cols = 8;

% [PAPER] SV channel model
CONFIG.SV_paths = 5;    % 5 random paths per link

% [PAPER] Dataset sizes
CONFIG.N_RIS   = 8000;  % RIS/SV dataset samples
CONFIG.N_VehA  = 8000;  % VehA dataset samples
CONFIG.N_SUI5  = 2000;  % SUI-5 dataset samples

% [PAPER] SNR values for RIS/SV dataset (dB)
CONFIG.SNR_dB_RIS = [0, 10, 20, 30];

% [PAPER] Fixed SNR for VehA and SUI-5
CONFIG.SNR_VehA_dB = 12;
CONFIG.SNR_SUI5_dB = 20;

% [PAPER] Train/val/test split ratios
CONFIG.split_train = 0.70;
CONFIG.split_val   = 0.15;
CONFIG.split_test  = 0.15;

% [NOT SPECIFIED IN PAPER] Random seeds for dataset generation
% The paper states "fixed seeds" but does not give the actual values.
CONFIG.DATASET_SEED_RIS  = 1001;  % [NOT SPECIFIED IN PAPER]
CONFIG.DATASET_SEED_VehA = 2001;  % [NOT SPECIFIED IN PAPER]
CONFIG.DATASET_SEED_SUI5 = 3001;  % [NOT SPECIFIED IN PAPER]

% [NOT SPECIFIED IN PAPER] SV channel: AoA/AoD distribution
% Paper says "5 random paths per link" but does not specify angle
% distribution. Using uniform [-pi, pi] as a standard assumption.
CONFIG.SV_AoA_range = [-pi, pi];  % [NOT SPECIFIED IN PAPER]

% [NOT SPECIFIED IN PAPER] SV channel path gain distribution
% Using CN(0,1) per path, normalized to unit total power.
% [NOT SPECIFIED IN PAPER]

% -------------------------------------------------------------------------
% Directory setup
% -------------------------------------------------------------------------
if ~exist('data', 'dir'), mkdir('data'); end
if ~exist('results', 'dir'), mkdir('results'); end
if ~exist('figures', 'dir'), mkdir('figures'); end
if ~exist('checkpoints', 'dir'), mkdir('checkpoints'); end
if ~exist('functions', 'dir'), mkdir('functions'); end

% Add functions to path
addpath('functions');

% =========================================================================
% PART A: RIS/SV DATASET GENERATION
% Paper Section V, Section II
% N=64, 5 paths per link, SNR in {0,10,20,30} dB, 8000 samples
% =========================================================================
fprintf('--- PART A: Generating RIS/SV Dataset ---\n');
rng(CONFIG.DATASET_SEED_RIS);

% Total samples across all SNR levels
% The paper has 8000 samples spanning all 4 SNR points.
% We generate samples_per_snr = 8000/4 = 2000 per SNR level
% [NOT SPECIFIED IN PAPER]: whether samples are balanced across SNR or
% generated jointly. We use balanced allocation (2000 per SNR).
N_per_SNR = CONFIG.N_RIS / length(CONFIG.SNR_dB_RIS);
fprintf('  Samples per SNR level: %d\n', N_per_SNR);

H_RIS_all  = zeros(CONFIG.N, CONFIG.N_RIS, 'like', 1+1j); % channels
Y_RIS_all  = zeros(CONFIG.N, CONFIG.N_RIS, 'like', 1+1j); % observations
SNR_RIS_labels = zeros(1, CONFIG.N_RIS);                   % SNR label per sample
idx = 1;

for snr_idx = 1:length(CONFIG.SNR_dB_RIS)
    snr_db  = CONFIG.SNR_dB_RIS(snr_idx);
    sigma2  = 10^(-snr_db/10);  % noise variance (signal power = 1)
    
    for s = 1:N_per_SNR
        h = generate_SV_channel(CONFIG.N, CONFIG.SV_paths);
        H_RIS_all(:, idx) = h;
        SNR_RIS_labels(idx) = snr_db;
        idx = idx + 1;
    end
end

% Generate block pilot matrix X: N x P identity scaled
% Paper: N = P = 64 block pilots
% Block pilots => X = I_N (identity), so X^H = I, pilot matrix is identity
X = eye(CONFIG.N, CONFIG.P);   % [PAPER] N=P=64 block pilots

% Generate observations: y = X^H h + n
% With X = I, X^H = I, so y = h + n
for snr_idx = 1:length(CONFIG.SNR_dB_RIS)
    snr_db = CONFIG.SNR_dB_RIS(snr_idx);
    sigma2 = 10^(-snr_db/10);
    mask = (SNR_RIS_labels == snr_db);
    H_sub = H_RIS_all(:, mask);
    n_sub = sqrt(sigma2/2) * (randn(CONFIG.N, sum(mask)) + 1j*randn(CONFIG.N, sum(mask)));
    Y_RIS_all(:, mask) = X' * H_sub + n_sub;
end

% Compute LS estimates for RIS/SV dataset
% Paper Eq. after (1): h_LS = (X^H)^dagger y
% With X = I: h_LS = y
X_H = X';  % X^H
X_pinv = pinv(X_H);  % (X^H)^dagger
H_LS_RIS = X_pinv * Y_RIS_all;

fprintf('  RIS/SV dataset: %d samples, SNR = [%s] dB\n', ...
    CONFIG.N_RIS, num2str(CONFIG.SNR_dB_RIS));

% =========================================================================
% PART B: VehA DATASET GENERATION
% Paper Section V, Section II
% ITU-R VehA, 8000 samples, 12 dB SNR
% =========================================================================
fprintf('\n--- PART B: Generating VehA Dataset ---\n');
rng(CONFIG.DATASET_SEED_VehA);

H_VehA = zeros(CONFIG.N, CONFIG.N_VehA, 'like', 1+1j);
for s = 1:CONFIG.N_VehA
    H_VehA(:, s) = generate_VehA_channel(CONFIG.N);
end

sigma2_VehA = 10^(-CONFIG.SNR_VehA_dB/10);
N_VehA_mat  = sqrt(sigma2_VehA/2) * (randn(CONFIG.N, CONFIG.N_VehA) + ...
               1j*randn(CONFIG.N, CONFIG.N_VehA));
Y_VehA = X' * H_VehA + N_VehA_mat;
H_LS_VehA = X_pinv * Y_VehA;

fprintf('  VehA dataset: %d samples, SNR = %d dB\n', CONFIG.N_VehA, CONFIG.SNR_VehA_dB);

% =========================================================================
% PART C: SUI-5 DATASET GENERATION
% Paper Section V, Section II
% IEEE 802.16 SUI-5, 2000 samples, 20 dB SNR
% =========================================================================
fprintf('\n--- PART C: Generating SUI-5 Dataset ---\n');
rng(CONFIG.DATASET_SEED_SUI5);

H_SUI5 = zeros(CONFIG.N, CONFIG.N_SUI5, 'like', 1+1j);
for s = 1:CONFIG.N_SUI5
    H_SUI5(:, s) = generate_SUI5_channel(CONFIG.N);
end

sigma2_SUI5 = 10^(-CONFIG.SNR_SUI5_dB/10);
N_SUI5_mat  = sqrt(sigma2_SUI5/2) * (randn(CONFIG.N, CONFIG.N_SUI5) + ...
               1j*randn(CONFIG.N, CONFIG.N_SUI5));
Y_SUI5 = X' * H_SUI5 + N_SUI5_mat;
H_LS_SUI5 = X_pinv * Y_SUI5;

fprintf('  SUI-5 dataset: %d samples, SNR = %d dB\n', CONFIG.N_SUI5, CONFIG.SNR_SUI5_dB);

% =========================================================================
% PART D & E: TRAIN/VAL/TEST SPLITS + COVARIANCE ESTIMATION
% Paper Section III: 70/15/15 split
% Paper Section II: Rh estimated exclusively from training split
% =========================================================================
fprintf('\n--- PART D-E: Splitting Datasets + Estimating Rh ---\n');

% --- RIS/SV splits (per SNR level for LS/LMMSE evaluation)
% Overall split for neural network training
N_train_RIS = round(CONFIG.split_train * CONFIG.N_RIS);
N_val_RIS   = round(CONFIG.split_val   * CONFIG.N_RIS);
N_test_RIS  = CONFIG.N_RIS - N_train_RIS - N_val_RIS;

idx_RIS = randperm(CONFIG.N_RIS);
idx_train_RIS = idx_RIS(1:N_train_RIS);
idx_val_RIS   = idx_RIS(N_train_RIS+1 : N_train_RIS+N_val_RIS);
idx_test_RIS  = idx_RIS(N_train_RIS+N_val_RIS+1 : end);

% Estimate channel covariance from TRAINING split ONLY
% Paper Section II: "Rh is estimated exclusively from the training split"
H_train_RIS = H_RIS_all(:, idx_train_RIS);
Rh_RIS = (H_train_RIS * H_train_RIS') / N_train_RIS;  % [PAPER] training-split covariance

% --- VehA splits
N_train_VehA = round(CONFIG.split_train * CONFIG.N_VehA);
N_val_VehA   = round(CONFIG.split_val   * CONFIG.N_VehA);
N_test_VehA  = CONFIG.N_VehA - N_train_VehA - N_val_VehA;

idx_VehA = randperm(CONFIG.N_VehA);
idx_train_VehA = idx_VehA(1:N_train_VehA);
idx_val_VehA   = idx_VehA(N_train_VehA+1 : N_train_VehA+N_val_VehA);
idx_test_VehA  = idx_VehA(N_train_VehA+N_val_VehA+1 : end);

H_train_VehA = H_VehA(:, idx_train_VehA);
Rh_VehA = (H_train_VehA * H_train_VehA') / N_train_VehA;

% --- SUI-5 splits
N_train_SUI5 = round(CONFIG.split_train * CONFIG.N_SUI5);
N_val_SUI5   = round(CONFIG.split_val   * CONFIG.N_SUI5);
N_test_SUI5  = CONFIG.N_SUI5 - N_train_SUI5 - N_val_SUI5;

idx_SUI5 = randperm(CONFIG.N_SUI5);
idx_train_SUI5 = idx_SUI5(1:N_train_SUI5);
idx_val_SUI5   = idx_SUI5(N_train_SUI5+1 : N_train_SUI5+N_val_SUI5);
idx_test_SUI5  = idx_SUI5(N_train_SUI5+N_val_SUI5+1 : end);

H_train_SUI5 = H_SUI5(:, idx_train_SUI5);
Rh_SUI5 = (H_train_SUI5 * H_train_SUI5') / N_train_SUI5;

fprintf('  RIS/SV  split: train=%d, val=%d, test=%d\n', N_train_RIS, N_val_RIS, N_test_RIS);
fprintf('  VehA    split: train=%d, val=%d, test=%d\n', N_train_VehA, N_val_VehA, N_test_VehA);
fprintf('  SUI-5   split: train=%d, val=%d, test=%d\n', N_train_SUI5, N_val_SUI5, N_test_SUI5);

% =========================================================================
% PART F-H: LS AND LMMSE ESTIMATORS ON RIS/SV TEST SET
% Paper Eq (1)-(2)
% =========================================================================
fprintf('\n--- PART F-H: LS and LMMSE Evaluation on RIS/SV Test Set ---\n');

% Evaluate per-SNR on the test set
results_LS    = struct();
results_LMMSE = struct();

for snr_idx = 1:length(CONFIG.SNR_dB_RIS)
    snr_db = CONFIG.SNR_dB_RIS(snr_idx);
    sigma2 = 10^(-snr_db/10);
    
    % Get test indices for this SNR
    test_mask = (SNR_RIS_labels(idx_test_RIS) == snr_db);
    test_idx_snr = idx_test_RIS(test_mask);
    
    H_test_snr  = H_RIS_all(:, test_idx_snr);
    Y_test_snr  = Y_RIS_all(:, test_idx_snr);
    
    % --- LS estimate ---
    % Paper: h_LS = (X^H)^dagger y
    t_start = tic;
    H_LS_test = X_pinv * Y_test_snr;
    t_LS = toc(t_start);
    
    % --- LMMSE estimate ---
    % Paper Eq (2): h_LMMSE = Rh * X * (X^H * Rh * X + sigma^2 * I)^-1 * y
    t_start = tic;
    W_LMMSE = Rh_RIS * X * ((X' * Rh_RIS * X + sigma2 * eye(CONFIG.N)) \ eye(CONFIG.N));
    H_LMMSE_test = W_LMMSE * Y_test_snr;
    t_LMMSE = toc(t_start);
    
    n_test_snr = size(H_test_snr, 2);
    
    % Metrics
    [mse_ls, nmse_ls, nmse_db_ls] = compute_metrics(H_test_snr, H_LS_test);
    [mse_lmmse, nmse_lmmse, nmse_db_lmmse] = compute_metrics(H_test_snr, H_LMMSE_test);
    
    results_LS.MSE(snr_idx)       = mse_ls;
    results_LS.NMSE(snr_idx)      = nmse_ls;
    results_LS.NMSE_dB(snr_idx)   = nmse_db_ls;
    results_LS.inf_time(snr_idx)  = t_LS / n_test_snr;
    
    results_LMMSE.MSE(snr_idx)     = mse_lmmse;
    results_LMMSE.NMSE(snr_idx)    = nmse_lmmse;
    results_LMMSE.NMSE_dB(snr_idx) = nmse_db_lmmse;
    results_LMMSE.inf_time(snr_idx)= t_LMMSE / n_test_snr;
    
    fprintf('  SNR=%2d dB | LS NMSE=%.2f dB | LMMSE NMSE=%.2f dB | n_test=%d\n', ...
        snr_db, nmse_db_ls, nmse_db_lmmse, n_test_snr);
end

% =========================================================================
% PART I: PRINT RESULTS TABLE
% =========================================================================
fprintf('\n--- LS / LMMSE Results (NMSE dB) ---\n');
fprintf('%-10s', 'SNR(dB)');
for snr_idx = 1:length(CONFIG.SNR_dB_RIS)
    fprintf('%8d dB', CONFIG.SNR_dB_RIS(snr_idx));
end
fprintf('\n');
fprintf('%-10s', 'LS');
fprintf('%10.2f', results_LS.NMSE_dB);
fprintf('\n');
fprintf('%-10s', 'LMMSE');
fprintf('%10.2f', results_LMMSE.NMSE_dB);
fprintf('\n');

% Reference values from Table I for sanity check
fprintf('\n--- Reference values from Paper Table I ---\n');
fprintf('LS:    0dB=%+.2f  10dB=%+.2f  20dB=%+.2f  30dB=%+.2f\n', ...
    -0.03, -9.96, -20.03, -29.97);
fprintf('LMMSE: 0dB=%+.2f  10dB=%+.2f  20dB=%+.2f  30dB=%+.2f\n', ...
    -3.01, -10.38, -20.07, -29.98);

% =========================================================================
% PART J: SAVE ALL DATA TO phase1_data.mat
% =========================================================================
fprintf('\n--- Saving phase1_data.mat ---\n');

save('data/phase1_data.mat', ...
    'CONFIG', ...
    'X', 'X_H', 'X_pinv', ...
    ... % RIS/SV dataset
    'H_RIS_all', 'Y_RIS_all', 'H_LS_RIS', 'SNR_RIS_labels', ...
    'idx_train_RIS', 'idx_val_RIS', 'idx_test_RIS', ...
    'Rh_RIS', ...
    'N_train_RIS', 'N_val_RIS', 'N_test_RIS', ...
    ... % VehA dataset
    'H_VehA', 'Y_VehA', 'H_LS_VehA', ...
    'idx_train_VehA', 'idx_val_VehA', 'idx_test_VehA', ...
    'Rh_VehA', ...
    'N_train_VehA', 'N_val_VehA', 'N_test_VehA', ...
    ... % SUI-5 dataset
    'H_SUI5', 'Y_SUI5', 'H_LS_SUI5', ...
    'idx_train_SUI5', 'idx_val_SUI5', 'idx_test_SUI5', ...
    'Rh_SUI5', ...
    'N_train_SUI5', 'N_val_SUI5', 'N_test_SUI5', ...
    ... % Classical estimator results
    'results_LS', 'results_LMMSE', ...
    '-v7.3');

fprintf('  Saved: data/phase1_data.mat\n');
fprintf('\n=== PHASE 1 COMPLETE ===\n');


% =========================================================================
% LOCAL HELPER: compute_metrics
% =========================================================================
function [mse, nmse, nmse_db] = compute_metrics(H_true, H_est)
% Computes MSE, NMSE, NMSE(dB)
% Paper defines NMSE = E[||h-h_est||^2] / E[||h||^2]
    err   = H_true - H_est;
    mse   = mean(sum(abs(err).^2, 1));          % mean over samples
    nmse  = mean(sum(abs(err).^2, 1) ./ sum(abs(H_true).^2, 1));
    nmse_db = 10*log10(nmse);
end
