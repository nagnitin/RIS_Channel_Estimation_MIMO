function h = generate_VehA_channel(N)
% generate_VehA_channel - ITU-R Vehicular A channel model
%
% Paper Section II:
%   "ITU-R VehA [7] frequency-sampled onto the same N=64 grid"
%   Reference [7]: ITU-R, "Guidelines for evaluation of radio transmission
%   technologies for IMT-2000," Recommendation ITU-R M.1225, 1997.
%
% ITU-R Vehicular A (VehA) standard tap-delay-line parameters:
%   Tap delays (ns): 0, 310, 710, 1090, 1730, 2510
%   Relative powers (dB): 0, -1, -9, -10, -15, -20
%
% These are the STANDARD ITU-R M.1225 VehA parameters.
%
% The paper states channels are "frequency-sampled onto the same N=64 grid."
% [NOT SPECIFIED IN PAPER]: exact sampling bandwidth / subcarrier spacing.
% We treat the N=64 samples as DFT-based frequency-domain sampling of the
% tapped-delay-line (TDL) impulse response.
%
% Inputs:
%   N - number of frequency samples (64, per paper)
%
% Output:
%   h - complex frequency-domain channel vector, C^N

    % ITU-R VehA standard parameters [PAPER Ref 7 / ITU-R M.1225]
    delays_ns   = [0, 310, 710, 1090, 1730, 2510];   % nanoseconds
    powers_dB   = [0, -1, -9, -10, -15, -20];         % dB
    
    n_taps = length(delays_ns);
    powers_lin = 10.^(powers_dB / 10);
    powers_lin = powers_lin / sum(powers_lin);  % normalize total power
    
    % Generate complex path gains: g_l ~ CN(0, sigma_l^2)
    g = zeros(n_taps, 1);
    for l = 1:n_taps
        g(l) = sqrt(powers_lin(l)/2) * (randn() + 1j*randn());
    end
    
    % Frequency-domain channel via DFT of TDL impulse response
    % Map delays to sample indices on N-point grid
    % [NOT SPECIFIED IN PAPER] bandwidth: using normalized delay
    % such that max delay maps to N/2 (causal, half-support)
    max_delay = delays_ns(end);
    delay_samples = round(delays_ns / max_delay * (N/4));  
    % [NOT SPECIFIED IN PAPER] delay scaling
    
    % Build time-domain impulse response on N-point grid
    h_time = zeros(N, 1);
    for l = 1:n_taps
        tap_idx = mod(delay_samples(l), N) + 1;
        h_time(tap_idx) = h_time(tap_idx) + g(l);
    end
    
    % Frequency-domain channel via N-point DFT
    h = fft(h_time, N) / sqrt(N);
    
    % Normalize to unit average power per sample
    h = h / sqrt(mean(abs(h).^2));
end
