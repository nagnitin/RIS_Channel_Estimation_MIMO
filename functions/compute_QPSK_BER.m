function ber = compute_QPSK_BER(H_true, H_est, snr_db)
% compute_QPSK_BER - QPSK BER using estimated channel for equalization
%
% Paper Section V:
%   "QPSK bit-error rate (BER) obtained by transmitting real symbols
%    and equalizing with the estimated channel"
%
% Method: transmit QPSK symbols, apply zero-forcing equalization using
% H_est, then compare to transmitted bits.
%
% Inputs:
%   H_true - N x M true channels
%   H_est  - N x M estimated channels  
%   snr_db - SNR in dB
%
% Output:
%   ber - bit error rate (scalar)
%
% [NOT SPECIFIED IN PAPER]: exact QPSK transmission model (single-tap
% per channel coefficient vs. matrix channel). We use single-coefficient
% equalization since h is an N-dimensional vector (not a matrix channel).

    [N, M] = size(H_true);
    sigma2 = 10^(-snr_db/10);
    
    % QPSK constellation: {+1+j, +1-j, -1+j, -1-j} / sqrt(2)
    % Paper says "transmitting real symbols" - we use BPSK-like per component
    % [NOT SPECIFIED IN PAPER]: exact symbol mapping
    n_bits = N * M * 2;  % 2 bits per complex channel coefficient
    bits_tx = randi([0,1], N, M, 2);
    
    % QPSK: map bits to symbols
    s_real = 2*bits_tx(:,:,1) - 1;  % +1 or -1
    s_imag = 2*bits_tx(:,:,2) - 1;
    s = (s_real + 1j*s_imag) / sqrt(2);
    
    % Received signal: r = h * s + n (element-wise single-tap model)
    n_noise = sqrt(sigma2/2) * (randn(N, M) + 1j*randn(N, M));
    r = H_true .* s + n_noise;
    
    % ZF equalization using estimated channel
    % h_est used as single-tap equalizer
    % Guard against near-zero channel estimates
    eps_guard = 1e-10;
    h_est_conj = conj(H_est);
    h_est_power = abs(H_est).^2 + eps_guard;
    
    % MRC / ZF equalization
    s_est = h_est_conj .* r ./ h_est_power;
    
    % Detect QPSK
    bits_rx_real = (real(s_est) > 0);
    bits_rx_imag = (imag(s_est) > 0);
    
    % Count bit errors
    err_real = sum(bits_rx_real(:) ~= bits_tx(:,:,1));
    err_imag = sum(bits_rx_imag(:) ~= bits_tx(:,:,2));
    
    ber = (err_real + err_imag) / n_bits;
    ber = double(ber);
end
