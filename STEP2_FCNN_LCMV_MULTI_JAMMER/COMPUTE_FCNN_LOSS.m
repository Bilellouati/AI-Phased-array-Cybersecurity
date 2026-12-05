function [LOSS, MSE_LOSS, PHYSICS_LOSS, GRADIENT] = COMPUTE_FCNN_LOSS( ...
    OUTPUTS, TARGETS, JAMMER_STEERING, OUTPUT_MEAN, OUTPUT_STD, PHYSICS_WEIGHT)
% Training loss of the FCNN and its gradient with respect to the network
% outputs (standardized scale).
%
%   LOSS = MSE_LOSS + PHYSICS_WEIGHT * PHYSICS_LOSS
%
%   MSE_LOSS      mean squared error between the standardized outputs and
%                 the standardized LCMV targets (imitation of LCMV);
%   PHYSICS_LOSS  mean over the jammers present of |u' a(THETA_J)|^2, where
%                 u is the predicted (normalized) weight vector: the array
%                 response toward each jammer, which must be zero.
%
% OUTPUTS, TARGETS  [B x 2N]       standardized network outputs and targets
% JAMMER_STEERING   [B x N x KMAX] steering vectors of the jammers (0 if absent)
% OUTPUT_MEAN/STD   [1 x 2N]       standardization of the outputs
% GRADIENT          [B x 2N]       d LOSS / d OUTPUTS

%% .. Imitation of LCMV: mean squared error ..
ERROR = OUTPUTS - TARGETS;
MSE_LOSS = mean(ERROR.^2, 'all');
GRADIENT = 2*ERROR / numel(ERROR);
PHYSICS_LOSS = 0;

%% .. Physics term: response toward the jammers ..
if PHYSICS_WEIGHT > 0
    NUM_ELEMENTS = size(OUTPUTS, 2) / 2;
    WEIGHTS_PRED = OUTPUTS .* OUTPUT_STD + OUTPUT_MEAN;           % [B x 2N]
    WEIGHTS_COMPLEX = complex(WEIGHTS_PRED(:, 1:NUM_ELEMENTS), ...
        WEIGHTS_PRED(:, NUM_ELEMENTS+1:end));                     % [B x N]

    % .. Response u' a(THETA_J) for every jammer slot: [B x 1 x KMAX] ..
    RESPONSE = sum(conj(WEIGHTS_COMPLEX) .* JAMMER_STEERING, 2);
    PRESENT = abs(JAMMER_STEERING(:, 1, :)) > 0;                  % [B x 1 x KMAX]
    NUM_PRESENT = max(nnz(PRESENT), 1);
    PHYSICS_LOSS = sum(PRESENT .* abs(RESPONSE).^2, 'all') / NUM_PRESENT;

    % .. Gradient: d|r|^2/dRe(u_n) = 2 Re(conj(r) a_n),
    %               d|r|^2/dIm(u_n) = 2 Im(conj(r) a_n) ..
    TERM = sum(PRESENT .* conj(RESPONSE) .* JAMMER_STEERING, 3);  % [B x N]
    GRADIENT_PHYSICS = 2*[real(TERM), imag(TERM)] / NUM_PRESENT;
    GRADIENT = GRADIENT + PHYSICS_WEIGHT * GRADIENT_PHYSICS .* OUTPUT_STD;
end
LOSS = MSE_LOSS + PHYSICS_WEIGHT * PHYSICS_LOSS;
end
