function WEIGHTS_PRED = PREDICT_FCNN_WEIGHTS(FCNN, THETA_DES_DEG, THETA_INT_DEG, ...
    X_POSITIONS_M, Y_POSITIONS_M, FREQUENCY_HZ, PHI_DEG)
% Predict the complex array weights for each scenario (one per row).
%
% THETA_DES_DEG  [M x 1]   desired direction
% THETA_INT_DEG  [M x K]   jammer directions, NaN for absent jammers
% WEIGHTS_PRED   [M x N]   complex weights
%
% Steps: encode the directions (encoding stored in FCNN.INPUT_ENCODING),
% standardize, forward pass, unstandardize,
% rebuild the complex vector u (first N outputs = real parts, last N =
% imaginary parts), then rescale it so that the response toward the
% desired direction is exactly 1, as imposed by the LCMV constraint:
%   W = u / conj(u' a(THETA_DES))   ->   W' a(THETA_DES) = 1.

% Networks without an INPUT_ENCODING field (step 2) use the sin/cos inputs.
if isfield(FCNN, 'INPUT_ENCODING')
    INPUT_ENCODING = FCNN.INPUT_ENCODING;
else
    INPUT_ENCODING = 'sincos_slots';
end
INPUTS = ENCODE_FCNN_INPUTS(THETA_DES_DEG, THETA_INT_DEG, FCNN.MAX_NUM_JAMMERS, ...
    INPUT_ENCODING, X_POSITIONS_M * FREQUENCY_HZ / 299792458);
INPUTS_SCALED = (INPUTS - FCNN.INPUT_MEAN) ./ FCNN.INPUT_STD;
OUTPUTS_SCALED = FORWARD_FCNN_NETWORK(FCNN.LAYER_WEIGHTS, ...
    FCNN.LAYER_BIASES, INPUTS_SCALED, FCNN.ACTIVATION);
OUTPUTS = OUTPUTS_SCALED .* FCNN.OUTPUT_STD + FCNN.OUTPUT_MEAN;

NUM_ELEMENTS = size(OUTPUTS, 2) / 2;
WEIGHTS_NORMALIZED = complex(OUTPUTS(:, 1:NUM_ELEMENTS), ...
    OUTPUTS(:, NUM_ELEMENTS+1:end));

%% .. Rescale to unit response toward the desired direction ..
% All scenarios at once: one steering vector per column [N x M], then the
% response U' a(THETA_DES) of every scenario [M x 1].
STEERING_DES = COMPUTE_LCMV_STEERING_VECTOR(X_POSITIONS_M, Y_POSITIONS_M, ...
    FREQUENCY_HZ, THETA_DES_DEG(:).', PHI_DEG);
RESPONSE_DES = sum(conj(WEIGHTS_NORMALIZED.') .* STEERING_DES, 1).';
WEIGHTS_PRED = WEIGHTS_NORMALIZED ./ conj(RESPONSE_DES);
end
