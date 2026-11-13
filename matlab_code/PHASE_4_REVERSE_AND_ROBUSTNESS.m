% =========================================================================
% PHASE_4_REVERSE_AND_ROBUSTNESS.m
%
% Paper: "SNR-Generalization Limits and Transfer Learning for
%         LS-Initialized Deep Channel Estimation in RIS-Assisted
%         MIMO Systems"
%
% Implements:
%   - Section VI.C: Reverse domain transfer (SUI-5 -> VehA) [Table III]
%   - Section VI.E: Robustness experiments:
%       Part B: Pilot pattern robustness (block/comb/lattice, 64->16 pilots)
%       Part C: Multi-user scaling (1,2,4,8 users)
%       Part D: Hardware impairments (2-bit phase quantization, mismatch)
%   - Section VI.F: Model size and inference time
%
% Requires: data/phase1_data.mat, results/phase3_results.mat
% Outputs:  results/phase4_results.mat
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
fprintf(' PHASE 4: REVERSE DOMAIN + ROBUSTNESS EXPERIMENTS\n');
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

% -------------------------------------------------------------------------
% CONFIGURATION
% -------------------------------------------------------------------------
CFG4 = struct();

% [PAPER] System parameters
CFG4.N = 64;
CFG4.P_full = 64;   % [PAPER] full pilot count
CFG4.P_red  = 16;   % [PAPER] reduced pilot count (4x reduction)
CFG4.SNR_db = 20;   % reference SNR for robustness experiments

% [PAPER] Reverse domain experiment
CFG4.N_SUI5_pretrain = 8000;  % [PAPER] SUI-5 source: 8000 samples, 20 dB
CFG4.N_VehA_target   = 2000;  % [PAPER] VehA target: 2000 samples, 12 dB
CFG4.SNR_SUI5_dB     = 20;    % [PAPER]
CFG4.SNR_VehA_dB     = 12;    % [PAPER]
CFG4.Ntrain_values   = [100, 250, 500, 1000, 1400];  % [PAPER]
CFG4.seeds           = [42, 43, 44];                  % [PAPER]
CFG4.pretrain_epochs = 40;    % [PAPER]
CFG4.finetune_epochs = 60;    % [PAPER]

% [PAPER] Multi-user scaling
CFG4.n_users = [1, 2, 4, 8];  % [PAPER]

% [PAPER] 2-bit phase quantization
CFG4.n_phase_bits = 2;         % [PAPER] 2-bit RIS phase quantization
CFG4.n_quant_levels = 2^2;     % 4 levels

% [NOT SPECIFIED IN PAPER] Hardware mismatch parameters
% Paper says "amplitude/phase mismatch" but does not give distributions/magnitudes
CFG4.amp_mismatch_std   = 0.1;   % [NOT SPECIFIED IN PAPER] amplitude mismatch std
CFG4.phase_mismatch_std = 0.1;   % [NOT SPECIFIED IN PAPER] phase mismatch std (radians)

% [NOT SPECIFIED IN PAPER] Training hyperparameters
CFG4.lr         = 1e-3;   % [NOT SPECIFIED IN PAPER]
CFG4.batch_size = 64;     % [NOT SPECIFIED IN PAPER]

% ChannelNet architecture [PAPER + NOT SPECIFIED]
CFG4.SRCNN_f1=9; CFG4.SRCNN_f2=1; CFG4.SRCNN_f3=5;
CFG4.SRCNN_c1=64; CFG4.SRCNN_c2=32;
CFG4.DnCNN_layers=8; CFG4.DnCNN_channels=64;

% -------------------------------------------------------------------------
% Load Phase 1 data
% -------------------------------------------------------------------------
fprintf('Loading phase1_data.mat...\n');
load('data/phase1_data.mat');

% =========================================================================
% PART A: REVERSE DOMAIN TRANSFER (SUI-5 -> VehA)
% Paper Section VI.C:
%   "repeat the identical sweep in reverse:
%    source = SUI-5 (8,000 samples, 20 dB)
%    target = VehA (2,000 samples, 12 dB)
%    same Ntrain grid, seeds, and epoch budget"
% =========================================================================
fprintf('\n=== PART A: Reverse Domain Transfer (SUI-5 -> VehA) ===\n');

% Prepare full SUI-5 dataset as source (8000 samples for pretraining)
% [PAPER]: "source = SUI-5 (8,000 samples, 20 dB)"
% We use the 2000-sample SUI-5 from Phase 1, but the paper says source has 8000.
% For the reverse experiment, source=SUI-5 has 8000 samples.
% [NOT SPECIFIED IN PAPER]: whether a separate 8000-sample SUI-5 is generated
% We generate an additional 8000-sample SUI-5 for the source domain.
fprintf('  Generating 8000-sample SUI-5 source domain...\n');

% [NOT SPECIFIED IN PAPER] seed for additional SUI-5 generation
rng(4001);  % [NOT SPECIFIED IN PAPER]
H_SUI5_src = zeros(CFG4.N, 8000, 'like', 1+1j);
for s = 1:8000
    H_SUI5_src(:,s) = generate_SUI5_channel(CFG4.N);
end
sigma2_s = 10^(-CFG4.SNR_SUI5_dB/10);
N_s = sqrt(sigma2_s/2)*(randn(CFG4.N,8000)+1j*randn(CFG4.N,8000));
X_pilot = eye(CFG4.N);
Y_SUI5_src = X_pilot' * H_SUI5_src + N_s;
H_LS_SUI5_src = pinv(X_pilot') * Y_SUI5_src;

% Split SUI-5 source: 70/15/15
N_tr_src = round(0.70 * 8000);
N_v_src  = round(0.15 * 8000);
idx_src  = randperm(8000);
idx_tr_src = idx_src(1:N_tr_src);
idx_v_src  = idx_src(N_tr_src+1:N_tr_src+N_v_src);

HLS_SUI5_src_real = [real(H_LS_SUI5_src); imag(H_LS_SUI5_src)];
H_SUI5_src_real   = [real(H_SUI5_src); imag(H_SUI5_src)];

HLS_img_src_tr = reshape_to_image(HLS_SUI5_src_real(:,idx_tr_src), 8,8);
H_src_tr       = H_SUI5_src_real(:,idx_tr_src);
HLS_img_src_v  = reshape_to_image(HLS_SUI5_src_real(:,idx_v_src), 8,8);
H_src_v        = H_SUI5_src_real(:,idx_v_src);

% Pretrain on SUI-5 source
fprintf('  Pretraining ChannelNet on SUI-5 (source, 8000 samples, 20 dB)...\n');
[net_SUI5_pretrained, ~, t_pre_rev, ~] = train_cn(CFG4, ...
    HLS_img_src_tr, H_src_tr, HLS_img_src_v, H_src_v, ...
    [], false, CFG4.pretrain_epochs, 'SUI5_pretrained_rev');
fprintf('  SUI-5 pretraining done: %.1f s\n', t_pre_rev);
save('checkpoints/channelnet_SUI5_pretrained.mat', 'net_SUI5_pretrained', 'CFG4');

% Target: VehA 2000 samples, 12 dB
% Use VehA data from Phase 1
HLS_VehA_real = [real(H_LS_VehA); imag(H_LS_VehA)];
H_VehA_real   = [real(H_VehA);    imag(H_VehA)];

n_sizes = length(CFG4.Ntrain_values);
n_seeds = length(CFG4.seeds);

rev_results = struct();
rev_results.NMSE_dB_transfer = zeros(n_sizes, n_seeds);
rev_results.NMSE_dB_scratch  = zeros(n_sizes, n_seeds);

fprintf('\n%-8s %-8s %-14s %-14s %-10s\n', ...
    'Ntrain','Seed','Transfer(dB)','Scratch(dB)','Gap(dB)');
fprintf('%s\n', repmat('-',1,60));

for si = 1:n_sizes
    Ntrain = CFG4.Ntrain_values(si);
    for sd = 1:n_seeds
        seed = CFG4.seeds(sd);
        rng(seed);
        
        % Fixed 70/15/15 partition of 2000-sample VehA target set
        N_veh = 2000;
        N_tr_full = round(0.70*N_veh);  % 1400
        N_v_s  = round(0.15*N_veh);     % 300
        perm_v = randperm(N_veh);
        
        idx_v_te_s  = perm_v(N_tr_full+N_v_s+1:end);
        idx_v_val_s = perm_v(N_tr_full+1:N_tr_full+N_v_s);
        idx_v_tr_full = perm_v(1:N_tr_full);
        idx_v_tr_s = idx_v_tr_full(1:Ntrain);
        
        HLS_img_te_v = reshape_to_image(HLS_VehA_real(:,idx_v_te_s),  8,8);
        H_te_v       = H_VehA_real(:,idx_v_te_s);
        H_te_v_c     = H_VehA(:, idx_v_te_s);
        HLS_img_va_v = reshape_to_image(HLS_VehA_real(:,idx_v_val_s), 8,8);
        H_va_v       = H_VehA_real(:,idx_v_val_s);
        HLS_img_tr_v = reshape_to_image(HLS_VehA_real(:,idx_v_tr_s),  8,8);
        H_tr_v       = H_VehA_real(:,idx_v_tr_s);
        
        % Transfer: SUI-5 pretrained -> VehA fine-tune
        rng(seed);
        [net_tf, ~, ~, ~] = train_cn(CFG4, HLS_img_tr_v, H_tr_v, ...
            HLS_img_va_v, H_va_v, net_SUI5_pretrained, true, ...
            CFG4.finetune_epochs, sprintf('rev_tf_%d_%d',Ntrain,seed));
        [H_tf, ~] = eval_cn(net_tf, HLS_img_te_v);
        H_tf_c = H_tf(1:CFG4.N,:) + 1j*H_tf(CFG4.N+1:end,:);
        [~,~,nmse_tf] = compute_metrics(H_te_v_c, H_tf_c);
        
        % Scratch on VehA
        rng(seed);
        [net_sc, ~, ~, ~] = train_cn(CFG4, HLS_img_tr_v, H_tr_v, ...
            HLS_img_va_v, H_va_v, [], false, ...
            CFG4.finetune_epochs, sprintf('rev_sc_%d_%d',Ntrain,seed));
        [H_sc, ~] = eval_cn(net_sc, HLS_img_te_v);
        H_sc_c = H_sc(1:CFG4.N,:) + 1j*H_sc(CFG4.N+1:end,:);
        [~,~,nmse_sc] = compute_metrics(H_te_v_c, H_sc_c);
        
        rev_results.NMSE_dB_transfer(si,sd) = nmse_tf;
        rev_results.NMSE_dB_scratch(si,sd)  = nmse_sc;
        
        fprintf('%-8d %-8d %-14.2f %-14.2f %-10.2f\n', ...
            Ntrain, seed, nmse_tf, nmse_sc, nmse_tf-nmse_sc);
    end
end

% Table III
mean_tf_rev = mean(rev_results.NMSE_dB_transfer,2);
mean_sc_rev = mean(rev_results.NMSE_dB_scratch,2);
gap_rev = mean_tf_rev - mean_sc_rev;

% Also load forward results for comparison
if exist('results/phase3_results.mat','file')
    p3 = load('results/phase3_results.mat','gap_mean','mean_tf','mean_sc');
    gap_fwd = p3.gap_mean;
    mean_tf_fwd = p3.mean_tf;
    mean_sc_fwd = p3.mean_sc;
else
    gap_fwd = NaN(n_sizes,1);
    mean_tf_fwd = NaN(n_sizes,1);
end

fprintf('\n=== TABLE III: Transfer-vs-Scratch NMSE Gap (dB) ===\n');
fprintf('Negative = transfer wins\n');
fprintf('%-8s  %-22s  %-22s\n', 'Ntrain', 'VehA->SUI-5 (fwd)', 'SUI-5->VehA (rev)');
fprintf('%s\n', repmat('-',1,58));
for si = 1:n_sizes
    fprintf('%-8d  %-22.2f  %-22.2f\n', ...
        CFG4.Ntrain_values(si), gap_fwd(si), gap_rev(si));
end

fprintf('\n--- Paper Table III Reference ---\n');
fprintf('%-8s  %-22s  %-22s\n','Ntrain','VehA->SUI-5 (fwd)','SUI-5->VehA (rev)');
paper_T3 = [-8.86, -3.34; -1.96,-1.57; -2.12,-0.76; -1.73,-0.84; -1.10,-1.21];
for si = 1:5
    fprintf('%-8d  %-22.2f  %-22.2f\n', ...
        CFG4.Ntrain_values(si), paper_T3(si,1), paper_T3(si,2));
end

% =========================================================================
% PART B: PILOT PATTERN ROBUSTNESS
% Paper Section VI.E:
%   "Reducing pilot overhead from 64 to 16 symbols (4x) degrades
%    LMMSE NMSE from -20.0 dB to -0.8 dB regardless of pilot
%    pattern (block, comb, lattice), so pilot COUNT dominates
%    pilot ARRANGEMENT here."
%
% Paper does NOT specify the exact mathematical construction of
% comb and lattice pilot matrices.
% =========================================================================
fprintf('\n=== PART B: Pilot Pattern Robustness ===\n');
fprintf('  NOTE: Comb and lattice pilot matrix construction\n');
fprintf('  [NOT SPECIFIED IN PAPER]\n');
fprintf('  Only pilot COUNT effect is specified: 64->16 degrades\n');
fprintf('  LMMSE NMSE from -20.0 dB to -0.8 dB\n\n');

N = CFG4.N;
snr_db_rob = 20;  % [PAPER] reference SNR for robustness
sigma2_rob = 10^(-snr_db_rob/10);

% Use RIS/SV test samples at SNR=20 dB
test_mask_20 = (SNR_RIS_labels(idx_test_RIS) == 20);
test_idx_20  = idx_test_RIS(test_mask_20);
H_test_20    = H_RIS_all(:, test_idx_20);
Y_test_20    = Y_RIS_all(:, test_idx_20);  % observations from block P=64

% --- Block pilot P=64 ---
P_full = 64;
X_block64 = eye(N, P_full);  % Identity block pilots [PAPER]
X_H_b64   = X_block64';
X_pinv_b64 = pinv(X_H_b64);
H_LS_b64   = X_pinv_b64 * Y_test_20;
W_b64 = Rh_RIS * X_block64 * ((X_H_b64 * Rh_RIS * X_block64 + sigma2_rob*eye(N))\eye(N));
H_lmmse_b64 = W_b64 * Y_test_20;
[~,~,nmse_ls_b64]    = compute_metrics(H_test_20, H_LS_b64);
[~,~,nmse_lmmse_b64] = compute_metrics(H_test_20, H_lmmse_b64);

% --- Block pilot P=16 ---
% [PAPER]: pilot count reduced from 64 to 16
P_red = 16;
X_block16 = eye(N, P_red);  % block: first 16 columns of identity
X_H_b16   = X_block16';     % P_red x N
% Need to re-generate observations with P=16 pilots
% Regenerate noise to get y_16 = X_16^H h + n_16 (P_red x M)
rng(9999);  % [NOT SPECIFIED IN PAPER] seed for re-generation
n_te20 = size(H_test_20, 2);
N_b16  = sqrt(sigma2_rob/2)*(randn(P_red,n_te20)+1j*randn(P_red,n_te20));
Y_b16  = X_H_b16 * H_test_20 + N_b16;

X_pinv_b16 = pinv(X_H_b16);
H_LS_b16   = X_pinv_b16 * Y_b16;

% LMMSE with P=16
Rh_train   = Rh_RIS;  % covariance from training split
W_b16 = Rh_train * X_block16 * ((X_H_b16 * Rh_train * X_block16 + sigma2_rob*eye(P_red))\eye(P_red)) ;
% Fix dimensions: W_b16 should be N x P_red
W_lmmse_b16 = Rh_train * X_block16 * inv(X_H_b16 * Rh_train * X_block16 + sigma2_rob*eye(P_red));
H_lmmse_b16 = W_lmmse_b16 * Y_b16;
[~,~,nmse_ls_b16]    = compute_metrics(H_test_20, H_LS_b16);
[~,~,nmse_lmmse_b16] = compute_metrics(H_test_20, H_lmmse_b16);

% --- Comb pilot P=16 [NOT SPECIFIED IN PAPER construction] ---
% Paper does not give explicit comb pilot matrix formula.
% Standard comb: uniformly spaced columns of DFT matrix
% [NOT SPECIFIED IN PAPER]
fprintf('  Comb pilot matrix: [NOT SPECIFIED IN PAPER]\n');
fprintf('  Using DFT-based uniform subsampling as approximation.\n');
comb_idx = round(linspace(1, N, P_red));  % [NOT SPECIFIED IN PAPER]
X_comb16 = zeros(N, P_red);
for p = 1:P_red
    X_comb16(comb_idx(p), p) = 1;
end
X_H_c16 = X_comb16';
N_c16 = sqrt(sigma2_rob/2)*(randn(P_red,n_te20)+1j*randn(P_red,n_te20));
Y_c16 = X_H_c16 * H_test_20 + N_c16;
H_LS_c16 = pinv(X_H_c16) * Y_c16;
W_lmmse_c16 = Rh_train * X_comb16 * inv(X_H_c16 * Rh_train * X_comb16 + sigma2_rob*eye(P_red));
H_lmmse_c16 = W_lmmse_c16 * Y_c16;
[~,~,nmse_ls_c16]    = compute_metrics(H_test_20, H_LS_c16);
[~,~,nmse_lmmse_c16] = compute_metrics(H_test_20, H_lmmse_c16);

% --- Lattice pilot P=16 [NOT SPECIFIED IN PAPER construction] ---
fprintf('  Lattice pilot matrix: [NOT SPECIFIED IN PAPER]\n');
fprintf('  Using 2D grid sampling as approximation.\n');
% 4x4 spatial lattice on 8x8 RIS
row_idx = [1,3,5,7]; col_idx = [1,3,5,7];
lat_linear = [];
for r = row_idx
    for c = col_idx
        lat_linear(end+1) = (r-1)*8 + c;
    end
end
lat_linear = lat_linear(1:P_red);
X_lat16 = zeros(N, P_red);
for p = 1:P_red
    X_lat16(lat_linear(p), p) = 1;
end
X_H_l16 = X_lat16';
N_l16 = sqrt(sigma2_rob/2)*(randn(P_red,n_te20)+1j*randn(P_red,n_te20));
Y_l16 = X_H_l16 * H_test_20 + N_l16;
H_LS_l16 = pinv(X_H_l16) * Y_l16;
W_lmmse_l16 = Rh_train * X_lat16 * inv(X_H_l16 * Rh_train * X_lat16 + sigma2_rob*eye(P_red));
H_lmmse_l16 = W_lmmse_l16 * Y_l16;
[~,~,nmse_ls_l16]    = compute_metrics(H_test_20, H_LS_l16);
[~,~,nmse_lmmse_l16] = compute_metrics(H_test_20, H_lmmse_l16);

fprintf('\n--- Pilot Pattern Robustness Results (SNR=20 dB) ---\n');
fprintf('%-20s  %-10s  %-10s  %-10s\n','Pilot Config','P','LS NMSE','LMMSE NMSE');
fprintf('%s\n',repmat('-',1,58));
fprintf('%-20s  %-10d  %-10.2f  %-10.2f\n','Block',   64, nmse_ls_b64, nmse_lmmse_b64);
fprintf('%-20s  %-10d  %-10.2f  %-10.2f\n','Block-16', 16, nmse_ls_b16, nmse_lmmse_b16);
fprintf('%-20s  %-10d  %-10.2f  %-10.2f\n','Comb-16',  16, nmse_ls_c16, nmse_lmmse_c16);
fprintf('%-20s  %-10d  %-10.2f  %-10.2f\n','Lattice-16',16,nmse_ls_l16, nmse_lmmse_l16);
fprintf('\nPaper reference (Section VI.E):\n');
fprintf('  LMMSE P=64 (block): -20.0 dB\n');
fprintf('  LMMSE P=16 (any pattern): -0.8 dB\n');
fprintf('  Effect: pilot COUNT dominates pilot ARRANGEMENT\n');

pilot_results = struct(...
    'nmse_ls_block64',   nmse_ls_b64,   'nmse_lmmse_block64',   nmse_lmmse_b64, ...
    'nmse_ls_block16',   nmse_ls_b16,   'nmse_lmmse_block16',   nmse_lmmse_b16, ...
    'nmse_ls_comb16',    nmse_ls_c16,   'nmse_lmmse_comb16',    nmse_lmmse_c16, ...
    'nmse_ls_lattice16', nmse_ls_l16,   'nmse_lmmse_lattice16', nmse_lmmse_l16);

% =========================================================================
% PART C: MULTI-USER SCALING
% Paper Section VI.E:
%   "Scaling from 1 to 8 users leaves per-user LS NMSE unchanged
%    (-19.9 to -20.0 dB)"
% The paper reports per-user LS NMSE.
% [NOT SPECIFIED IN PAPER]: exact multi-user channel model
% We model K users as K independent channels, each estimated via LS.
% =========================================================================
fprintf('\n=== PART C: Multi-User Scaling ===\n');
fprintf('  [NOT SPECIFIED IN PAPER]: exact multi-user channel model\n');
fprintf('  Modeling K users as K independent channels.\n');

n_users_list = CFG4.n_users;
mu_results = zeros(1, length(n_users_list));

for ui = 1:length(n_users_list)
    K = n_users_list(ui);
    % Generate K independent channels at SNR=20 dB
    rng(5000 + ui);  % [NOT SPECIFIED IN PAPER]
    N_mu_samples = 500;  % [NOT SPECIFIED IN PAPER]
    nmse_per_user_sum = 0;
    
    for s = 1:N_mu_samples
        % K users, each with N-dimensional channel
        h_all = zeros(N, K);
        y_all = zeros(N, K);
        h_ls_all = zeros(N, K);
        
        sigma2_mu = 10^(-snr_db_rob/10);
        
        for k = 1:K
            h_k = generate_SV_channel(N, 5);
            n_k = sqrt(sigma2_mu/2)*(randn(N,1)+1j*randn(N,1));
            % X = I (block pilots)
            y_k = h_k + n_k;
            h_ls_k = y_k;  % LS with identity pilot
            h_all(:,k) = h_k;
            h_ls_all(:,k) = h_ls_k;
        end
        
        % Per-user NMSE then average across users
        for k = 1:K
            err_k = h_all(:,k) - h_ls_all(:,k);
            nmse_k = sum(abs(err_k).^2) / sum(abs(h_all(:,k)).^2);
            nmse_per_user_sum = nmse_per_user_sum + nmse_k;
        end
    end
    
    nmse_avg = nmse_per_user_sum / (N_mu_samples * K);
    mu_results(ui) = 10*log10(nmse_avg);
end

fprintf('\n--- Multi-User LS NMSE (SNR=20 dB) ---\n');
fprintf('%-10s  %-12s\n','Users','Per-User NMSE (dB)');
fprintf('%s\n',repmat('-',1,28));
for ui = 1:length(n_users_list)
    fprintf('%-10d  %-12.2f\n', n_users_list(ui), mu_results(ui));
end
fprintf('Paper reference: -19.9 to -20.0 dB across 1-8 users\n');

% =========================================================================
% PART D: HARDWARE IMPAIRMENTS
% Paper Section VI.E:
%   "Two-bit RIS phase quantization degrades NMSE from -20.0 dB to -6.9 dB"
%   "adding hardware mismatch degrades it further to -6.5 dB"
%
% [NOT SPECIFIED IN PAPER]: amplitude mismatch magnitude and distribution
% [NOT SPECIFIED IN PAPER]: phase mismatch magnitude and distribution
% =========================================================================
fprintf('\n=== PART D: Hardware Impairments ===\n');
fprintf('  [NOT SPECIFIED IN PAPER]: mismatch magnitude/distribution\n');

% Use test samples at SNR=20 dB
H_hw   = H_test_20;
n_hw   = size(H_hw, 2);

% --- Ideal (no impairment) LMMSE baseline ---
[~,~,nmse_ideal] = compute_metrics(H_hw, H_lmmse_b64);
fprintf('  Ideal LMMSE NMSE (P=64, SNR=20): %.2f dB (paper ref: -20.0 dB)\n', nmse_ideal);

% --- 2-bit phase quantization ---
% Paper: "Two-bit RIS phase quantization"
% RIS applies phase shifts to impinging signal; 2-bit means 4 discrete phases
% We model quantization effect on the channel h

% 4 discrete phase levels (2-bit)
n_levels = CFG4.n_quant_levels;  % 4
phase_levels = (0:n_levels-1) * (2*pi/n_levels);  % {0, pi/2, pi, 3pi/2}

% Quantize the phase of each channel coefficient
% [NOT SPECIFIED IN PAPER]: exact quantization model
% We quantize the RIS phase control vector and recompute the channel
% For simplicity: quantize the phase of each element of h

H_quant = zeros(size(H_hw));
for s = 1:n_hw
    h = H_hw(:, s);
    phases = angle(h);
    amp    = abs(h);
    % Quantize phase to nearest level
    phases_q = quantize_phase(phases, phase_levels);
    H_quant(:, s) = amp .* exp(1j * phases_q);
end

% Add noise for LMMSE estimation on quantized channel
rng(6001);  % [NOT SPECIFIED IN PAPER]
N_hw_q = sqrt(sigma2_rob/2)*(randn(N,n_hw)+1j*randn(N,n_hw));
Y_hw_q = H_quant + N_hw_q;
H_LS_q = Y_hw_q;  % LS with identity pilot

W_q = Rh_RIS * ((Rh_RIS + sigma2_rob*eye(N))\eye(N));  % simplified LMMSE
H_lmmse_q = W_q * Y_hw_q;

[~,~,nmse_quant] = compute_metrics(H_quant, H_lmmse_q);
fprintf('  2-bit phase quantization NMSE: %.2f dB (paper ref: -6.9 dB)\n', nmse_quant);

% --- 2-bit quantization + amplitude/phase mismatch ---
% Paper: "adding hardware mismatch degrades it further to -6.5 dB"
% [NOT SPECIFIED IN PAPER]: mismatch distribution
amp_std   = CFG4.amp_mismatch_std;    % [NOT SPECIFIED IN PAPER]
phase_std = CFG4.phase_mismatch_std;  % [NOT SPECIFIED IN PAPER]

rng(6002);  % [NOT SPECIFIED IN PAPER]
H_mismatch = zeros(size(H_hw));
for s = 1:n_hw
    h = H_hw(:, s);
    phases = angle(h);
    amp    = abs(h);
    % Quantize phase
    phases_q = quantize_phase(phases, phase_levels);
    % Add amplitude mismatch [NOT SPECIFIED IN PAPER]
    amp_m = amp .* (1 + amp_std * randn(N, 1));
    % Add phase mismatch [NOT SPECIFIED IN PAPER]
    phases_m = phases_q + phase_std * randn(N, 1);
    H_mismatch(:, s) = amp_m .* exp(1j * phases_m);
end

N_hw_m = sqrt(sigma2_rob/2)*(randn(N,n_hw)+1j*randn(N,n_hw));
Y_hw_m = H_mismatch + N_hw_m;
H_lmmse_m = W_q * Y_hw_m;

[~,~,nmse_mismatch] = compute_metrics(H_mismatch, H_lmmse_m);
fprintf('  Quantization + mismatch NMSE: %.2f dB (paper ref: -6.5 dB)\n', nmse_mismatch);
fprintf('  [Note: mismatch magnitude is NOT SPECIFIED IN PAPER.]\n');
fprintf('  [Result may differ from paper if magnitudes differ.]\n');

hw_results = struct(...
    'nmse_ideal',    nmse_ideal, ...
    'nmse_quant',    nmse_quant, ...
    'nmse_mismatch', nmse_mismatch, ...
    'amp_mismatch_std_NOT_SPECIFIED',   amp_std, ...
    'phase_mismatch_std_NOT_SPECIFIED', phase_std);

% =========================================================================
% PART E: MODEL SIZE AND INFERENCE
% Paper Section VI.F:
%   ChannelNet: 238,436 params, 0.30 ms/sample CPU
%   DNN: 132,224
%   Autoencoder: 99,008
%   CNN: 26,946
% =========================================================================
fprintf('\n=== PART E: Model Size Summary ===\n');

if exist('results/phase2_results.mat','file')
    p2 = load('results/phase2_results.mat', ...
        'n_params_CN', 't_inf_CN', 't_inf_DNN', 't_inf_CNN', 't_inf_AE', ...
        'net_DNN', 'net_CNN', 'net_AE', 'net_ChannelNet');
    
    fprintf('%-15s  %12s  %12s  %12s\n','Model','MATLAB Count','Paper Ref','Inf(ms)');
    fprintf('%s\n',repmat('-',1,58));
    
    n_cn  = p2.n_params_CN;
    n_dnn = count_params_p4(p2.net_DNN);
    n_cnn = count_params_p4(p2.net_CNN);
    n_ae  = count_params_p4(p2.net_AE);
    
    fprintf('%-15s  %12d  %12d  %12.4f\n','ChannelNet', n_cn,  238436, p2.t_inf_CN*1000);
    fprintf('%-15s  %12d  %12d  %12.4f\n','DNN',        n_dnn, 132224, p2.t_inf_DNN*1000);
    fprintf('%-15s  %12d  %12d  %12.4f\n','Autoencoder',n_ae,  99008,  p2.t_inf_AE*1000);
    fprintf('%-15s  %12d  %12d  %12.4f\n','CNN',        n_cnn, 26946,  p2.t_inf_CNN*1000);
    fprintf('\nPaper ref inference: ChannelNet 0.30 ms/sample on CPU\n');
else
    fprintf('  phase2_results.mat not found; skipping model size summary.\n');
    fprintf('  Run PHASE_2 first to populate model size data.\n');
end

% =========================================================================
% SAVE RESULTS
% =========================================================================
fprintf('\n--- Saving phase4_results.mat ---\n');
save('results/phase4_results.mat', ...
    'CFG4', ...
    'rev_results', 'mean_tf_rev', 'mean_sc_rev', 'gap_rev', ...
    'gap_fwd', 'paper_T3', ...
    'pilot_results', ...
    'mu_results', 'n_users_list', ...
    'hw_results', ...
    '-v7.3');

fprintf('  Saved: results/phase4_results.mat\n');
fprintf('\n=== PHASE 4 COMPLETE ===\n');


% =========================================================================
% LOCAL FUNCTIONS
% =========================================================================

function phases_q = quantize_phase(phases, phase_levels)
% Quantize phases to nearest discrete level
    phases_q = zeros(size(phases));
    for i = 1:numel(phases)
        [~, idx] = min(abs(angle(exp(1j*(phases(i) - phase_levels')))));
        phases_q(i) = phase_levels(idx);
    end
end

function [net, history, train_time, epoch_conv] = train_cn(cfg, ...
    HLS_img_tr, H_tr, HLS_img_v, H_v, pretrained, do_freeze, max_ep, tag)
% Train ChannelNet (shared helper for Part A)

    dlnet = build_cn_p4(cfg, pretrained);
    
    if do_freeze
        learnables = dlnet.Learnables;
        mask = strcmp(learnables.Layer,'srcnn_conv1');
        n_frozen = 0;
        for r = find(mask)', n_frozen = n_frozen + numel(learnables.Value{r}); end
        fprintf('    Freeze srcnn_conv1: %d params\n', n_frozen);
        dlnet.Learnables = learnables(~mask,:);
    end
    
    N_tr = size(HLS_img_tr, 4);
    bs   = cfg.batch_size;
    nb   = max(1, floor(N_tr/bs));
    
    best_vl = Inf; best_net = dlnet;
    epoch_conv = 1;
    history = struct('train_loss',zeros(1,max_ep),'val_loss',zeros(1,max_ep));
    ag = []; asg = []; iter = 0;
    t0 = tic;
    
    for ep = 1:max_ep
        perm = randperm(N_tr);
        Xs = HLS_img_tr(:,:,:,perm);
        Ys = H_tr(:,perm);
        el = 0;
        for b = 1:nb
            ib = (b-1)*bs+1:min(b*bs,N_tr);
            dlX = dlarray(single(Xs(:,:,:,ib)),'SSCB');
            dlY = dlarray(single(Ys(:,ib)'),'BC');
            [loss,grad] = dlfeval(@cn_fwd,dlnet,dlX,dlY);
            iter=iter+1;
            [dlnet,ag,asg]=adamupdate(dlnet,grad,ag,asg,iter,cfg.lr);
            el = el + extractdata(loss);
        end
        history.train_loss(ep) = el/nb;
        dlXv = dlarray(single(HLS_img_v),'SSCB');
        dlYv = dlarray(single(H_v'),'BC');
        vl = dlfeval(@cn_fwd,dlnet,dlXv,dlYv);
        history.val_loss(ep) = extractdata(vl);
        if history.val_loss(ep) < best_vl
            best_vl = history.val_loss(ep);
            best_net = dlnet;
            epoch_conv = ep;
        end
    end
    train_time = toc(t0);
    net = best_net;
end

function [loss,grad] = cn_fwd(dlnet, X, Y)
    so = forward(dlnet,X,'Outputs','srcnn_out');
    do_ = forward(dlnet,X,'Outputs','dncnn_out');
    sf = reshape(so,[],size(so,4));
    df = reshape(do_,[],size(do_,4));
    yp = sf - df;
    loss = mean((yp-Y).^2,'all');
    grad = dlgradient(loss,dlnet.Learnables);
end

function [H_est,it] = eval_cn(dlnet, HLS_img)
    nt = size(HLS_img,4);
    dlX = dlarray(single(HLS_img),'SSCB');
    t0=tic;
    so=forward(dlnet,dlX,'Outputs','srcnn_out');
    do_=forward(dlnet,dlX,'Outputs','dncnn_out');
    it=toc(t0)/nt;
    sf=reshape(extractdata(so),[],nt);
    df=reshape(extractdata(do_),[],nt);
    H_est=double(sf-df);
end

function dlnet = build_cn_p4(cfg, pretrained)
    c1=cfg.SRCNN_c1; c2=cfg.SRCNN_c2; c3=2; dc=cfg.DnCNN_channels;
    lgraph=layerGraph();
    lgraph=addLayers(lgraph,imageInputLayer([8 8 2],'Normalization','none','Name','input'));
    lgraph=addLayers(lgraph,convolution2dLayer([cfg.SRCNN_f1 cfg.SRCNN_f1],c1,'Padding','same','Name','srcnn_conv1'));
    lgraph=addLayers(lgraph,reluLayer('Name','srcnn_relu1'));
    lgraph=addLayers(lgraph,convolution2dLayer([cfg.SRCNN_f2 cfg.SRCNN_f2],c2,'Padding','same','Name','srcnn_conv2'));
    lgraph=addLayers(lgraph,reluLayer('Name','srcnn_relu2'));
    lgraph=addLayers(lgraph,convolution2dLayer([cfg.SRCNN_f3 cfg.SRCNN_f3],c3,'Padding','same','Name','srcnn_conv3'));
    lgraph=addLayers(lgraph,reluLayer('Name','srcnn_out'));
    lgraph=addLayers(lgraph,convolution2dLayer([3 3],dc,'Padding','same','Name','dncnn_conv1'));
    lgraph=addLayers(lgraph,reluLayer('Name','dncnn_relu1'));
    for l=2:cfg.DnCNN_layers-1
        lgraph=addLayers(lgraph,convolution2dLayer([3 3],dc,'Padding','same','Name',sprintf('dncnn_conv%d',l)));
        lgraph=addLayers(lgraph,batchNormalizationLayer('Name',sprintf('dncnn_bn%d',l)));
        lgraph=addLayers(lgraph,reluLayer('Name',sprintf('dncnn_relu%d',l)));
    end
    lgraph=addLayers(lgraph,convolution2dLayer([3 3],c3,'Padding','same','Name',sprintf('dncnn_conv%d',cfg.DnCNN_layers)));
    lgraph=addLayers(lgraph,reluLayer('Name','dncnn_out'));
    lgraph=connectLayers(lgraph,'input','srcnn_conv1');
    lgraph=connectLayers(lgraph,'srcnn_conv1','srcnn_relu1');
    lgraph=connectLayers(lgraph,'srcnn_relu1','srcnn_conv2');
    lgraph=connectLayers(lgraph,'srcnn_conv2','srcnn_relu2');
    lgraph=connectLayers(lgraph,'srcnn_relu2','srcnn_conv3');
    lgraph=connectLayers(lgraph,'srcnn_conv3','srcnn_out');
    lgraph=connectLayers(lgraph,'srcnn_out','dncnn_conv1');
    lgraph=connectLayers(lgraph,'dncnn_conv1','dncnn_relu1');
    prev='dncnn_relu1';
    for l=2:cfg.DnCNN_layers-1
        lgraph=connectLayers(lgraph,prev,sprintf('dncnn_conv%d',l));
        lgraph=connectLayers(lgraph,sprintf('dncnn_conv%d',l),sprintf('dncnn_bn%d',l));
        lgraph=connectLayers(lgraph,sprintf('dncnn_bn%d',l),sprintf('dncnn_relu%d',l));
        prev=sprintf('dncnn_relu%d',l);
    end
    lgraph=connectLayers(lgraph,prev,sprintf('dncnn_conv%d',cfg.DnCNN_layers));
    lgraph=connectLayers(lgraph,sprintf('dncnn_conv%d',cfg.DnCNN_layers),'dncnn_out');
    dlnet=dlnetwork(lgraph,'Initialize',true);
    if ~isempty(pretrained)
        try
            sL=pretrained.Learnables; nL=dlnet.Learnables;
            for r=1:height(sL)
                m=strcmp(nL.Layer,sL.Layer{r})&strcmp(nL.Parameter,sL.Parameter{r});
                if any(m)&&isequal(size(sL.Value{r}),size(nL.Value{r}))
                    nL.Value(m)=sL.Value(r);
                end
            end
            dlnet.Learnables=nL;
        catch ME
            warning('Weight copy: %s',ME.message);
        end
    end
end

function X_img = reshape_to_image(X_flat, rows, cols)
    [d,M]=size(X_flat); N=d/2;
    X_img=zeros(rows,cols,2,M,'single');
    X_img(:,:,1,:)=reshape(X_flat(1:N,:),rows,cols,1,M);
    X_img(:,:,2,:)=reshape(X_flat(N+1:end,:),rows,cols,1,M);
end

function [mse,nmse,nmse_db] = compute_metrics(H_true, H_est)
    err=H_true-H_est;
    sq_err=sum(abs(err).^2,1);
    sq_pow=sum(abs(H_true).^2,1);
    mse=mean(sq_err); nmse=mean(sq_err./sq_pow);
    nmse_db=10*log10(nmse);
end

function n = count_params_p4(net)
    try
        L=net.Learnables; n=0;
        for r=1:height(L), n=n+numel(L.Value{r}); end
    catch
        n=-1;
    end
end
