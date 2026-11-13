function h = generate_SV_channel(N, L)
% generate_SV_channel - Saleh-Valenzuela multipath channel
%
% Paper Section II:
%   "the RIS-assisted baseline channel is generated from a Saleh-Valenzuela
%    (SV) multipath model with five random paths per link"
%
% Inputs:
%   N  - channel vector dimension (64 for 8x8 RIS panel)
%   L  - number of paths (5, per paper)
%
% Output:
%   h  - complex channel vector, C^N
%
% Notes on unspecified parameters [NOT SPECIFIED IN PAPER]:
%   - AoA/AoD distribution: uniform [-pi, pi]
%   - Path gain distribution: CN(0, 1/L) per path (normalized)
%   - Array response: ULA assumed for the N-element effective channel
%
% The paper uses a "cascaded scatterer" model reflecting the RIS,
% but does not provide the exact array response formula. We use a
% standard ULA steering vector as the spatial signature.

    if nargin < 2, L = 5; end

    h = zeros(N, 1);
    
    % [NOT SPECIFIED IN PAPER] Array element spacing: half-wavelength
    d_lambda = 0.5;  % half-wavelength spacing
    
    for l = 1:L
        % [NOT SPECIFIED IN PAPER] AoA uniform in [-pi, pi]
        theta = -pi + 2*pi*rand();
        
        % ULA steering vector: a(theta) in C^N
        % [NOT SPECIFIED IN PAPER] ULA assumed
        n_idx = (0:N-1)';
        a = exp(1j * 2 * pi * d_lambda * n_idx * sin(theta)) / sqrt(N);
        
        % [NOT SPECIFIED IN PAPER] Path gain ~ CN(0, 1/L) for unit-power channel
        g = (randn() + 1j*randn()) / sqrt(2*L);
        
        h = h + g * a;
    end
    
    % Normalize to unit average power: E[||h||^2] = 1
    % [NOT SPECIFIED IN PAPER] normalization convention
    h = h / sqrt(mean(abs(h).^2));
    h = h / sqrt(N);  % per-element normalization
    
    % Re-normalize so that E[||h||^2] = N (standard MIMO convention)
    % This ensures SNR = signal_power / sigma^2 is interpretable
    % [NOT SPECIFIED IN PAPER] exact power normalization
    h = h * sqrt(N);
end
