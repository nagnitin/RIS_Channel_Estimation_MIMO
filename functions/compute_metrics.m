function [mse, nmse, nmse_db] = compute_metrics(H_true, H_est)
% compute_metrics - MSE, NMSE, NMSE(dB) as defined in the paper
%
% Paper Section V (Metrics):
%   MSE  = E[||h - h_est||^2]
%   NMSE = E[||h - h_est||^2] / E[||h||^2]
%   NMSE(dB) = 10*log10(NMSE)
%
% Inputs:
%   H_true - N x M matrix of true channels
%   H_est  - N x M matrix of estimated channels
%
% Outputs:
%   mse     - scalar mean squared error
%   nmse    - scalar normalized MSE (linear)
%   nmse_db - scalar NMSE in dB

    err = H_true - H_est;
    
    % Per-sample squared errors and powers
    sq_err   = sum(abs(err).^2, 1);     % 1 x M
    sq_power = sum(abs(H_true).^2, 1);  % 1 x M
    
    mse    = mean(sq_err);
    nmse   = mean(sq_err ./ sq_power);
    nmse_db = 10 * log10(nmse);
end
