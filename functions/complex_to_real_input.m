function X_real = complex_to_real_input(H_complex)
% complex_to_real_input - Convert complex channel to real/imaginary input
%
% Paper Section III:
%   "All neural models take the received pilots (or, for ChannelNet,
%    the LS estimate) as real/imaginary-separated input"
%
% For DNN/CNN/Autoencoder: input is flattened [real(y); imag(y)]
% For ChannelNet:          input is reshaped LS estimate to 8x8x2 image
%
% Inputs:
%   H_complex - N x M complex matrix (N=64, M=number of samples)
%
% Outputs:
%   X_real - (2N) x M real matrix: [real(H); imag(H)]

    X_real = [real(H_complex); imag(H_complex)];
end


function img = complex_to_image(h_complex, rows, cols)
% complex_to_image - Reshape complex channel to image format for CNN/ChannelNet
%
% Paper Section III (CNN):
%   "a linear projection reshapes the pilot vector into an 8x8x2 image"
% Paper Section III (ChannelNet):
%   "the LS estimate h_LS (reshaped to an 8x8x2 image)"
%
% Inputs:
%   h_complex - N x 1 complex vector (N=64)
%   rows, cols - spatial dimensions (8, 8 for 8x8 RIS)
%
% Output:
%   img - rows x cols x 2 real array (channel 1=real, channel 2=imag)

    if nargin < 2, rows = 8; cols = 8; end
    
    img = zeros(rows, cols, 2);
    img(:,:,1) = reshape(real(h_complex), rows, cols);
    img(:,:,2) = reshape(imag(h_complex), rows, cols);
end
