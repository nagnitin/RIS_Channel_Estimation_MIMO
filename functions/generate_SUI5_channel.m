function h = generate_SUI5_channel(N)
% generate_SUI5_channel - IEEE 802.16 SUI-5 channel model
%
% Paper Section II:
%   "IEEE 802.16 SUI-5 [8] frequency-sampled onto the same N=64 grid"
%   Reference [8]: V. Erceg et al., "Channel models for fixed wireless
%   applications," IEEE 802.16.3c-01/29r4, Jul. 2001.
%
% SUI-5 standard tap-delay-line parameters (Table 1 in the IEEE 802.16 doc):
%   Tap delays (microseconds): 0, 4, 10
%   K-factor: 0, 0, 0   (Rayleigh taps for terrain type C)
%   Relative powers (dB): 0, -5, -10
%
% These are the STANDARD IEEE 802.16 SUI-5 parameters.
% SUI-5 represents moderate-to-high delay spread, hilly terrain (Type C).
%
% [NOT SPECIFIED IN PAPER]: exact sampling bandwidth.
% Same approach as VehA: DFT-based frequency-domain sampling.
%
% Inputs:
%   N - number of frequency samples (64, per paper)
%
% Output:
%   h - complex frequency-domain channel vector, C^N

    % IEEE 802.16 SUI-5 standard parameters [PAPER Ref 8]
    delays_us   = [0, 4, 10];          % microseconds
    powers_dB   = [0, -5, -10];        % dB (Rayleigh, K=0 for all taps)
    
    n_taps = length(delays_us);
    powers_lin = 10.^(powers_dB / 10);
    powers_lin = powers_lin / sum(powers_lin);  % normalize total power
    
    % Generate Rayleigh fading path gains (K=0 => CN(0, sigma_l^2))
    g = zeros(n_taps, 1);
    for l = 1:n_taps
        g(l) = sqrt(powers_lin(l)/2) * (randn() + 1j*randn());
    end
    
    % Frequency-domain channel via DFT of TDL
    % [NOT SPECIFIED IN PAPER] bandwidth scaling
    max_delay = delays_us(end);
    delay_samples = round(delays_us / max_delay * (N/4));
    % [NOT SPECIFIED IN PAPER] delay scaling
    
    h_time = zeros(N, 1);
    for l = 1:n_taps
        tap_idx = mod(delay_samples(l), N) + 1;
        h_time(tap_idx) = h_time(tap_idx) + g(l);
    end
    
    % Frequency-domain channel
    h = fft(h_time, N) / sqrt(N);
    
    % Normalize
    h = h / sqrt(mean(abs(h).^2));
end
