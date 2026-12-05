%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%                                                                         %
%        *** FCNN vs LCMV - Test for one pair of directions ***           %
%                                                                         %
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% Description: choose a desired direction and an interference direction, %
%              then compare the weights predicted by the trained FCNN    %
%              with the reference LCMV weights for that pair:            %
%              desired gain, null depth, output SINR, weight error,      %
%              radiation patterns and weights.                           %
%                                                                         %
% Use:         change the two angles in the cell below, Ctrl+Enter.   %
% Requires:    OUTPUT/FCNN_RESULTS.mat, written by MAIN_FCNN_LCMV.       %
%              The network is loaded, not retrained: the result is       %
%              immediate. Any angles can be used, also between the       %
%              1-degree grid points used for training (e.g. 12.5 deg).   %
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

%% ====== TEST CELL: change the two angles, then press Ctrl+Enter ======
% The whole test is in this one cell (Run Section). Change the two angles
% and run it again as many times as you want.
clc;

% .. INPUT PARAMETERS (change the two directions here) ..
THETA_DES_DEG = 40;               % Desired signal (user) direction [deg]
THETA_INT_DEG = 34.5;              % Interference (jammer) direction [deg]

% .. Pattern plot ..
THETA_MIN_PLOT_DEG = -90;
THETA_MAX_PLOT_DEG = 90;
NUM_SAMPLE_THETA = 721;
MIN_PATTERN_DB = -80;

% .. Trained network and fixed scenario ..
RESULTS_FILE = fullfile('OUTPUT', 'FCNN_RESULTS.mat');

% .. Load the trained FCNN and the fixed scenario ..
if ~isfile(RESULTS_FILE)
    error('File %s not found: run MAIN_FCNN_LCMV first.', RESULTS_FILE);
end
RESULTS = load(RESULTS_FILE, 'FCNN', 'PARAMETERS', 'TRAIN_SET', ...
    'VALID_SET', 'TEST_SET');
FCNN = RESULTS.FCNN;
PARAMETERS = RESULTS.PARAMETERS;
PHI_DEG = PARAMETERS.PHI_DEG;

% .. Check the requested directions against the training domain ..
INPUTS = [THETA_DES_DEG, THETA_INT_DEG];
if any(INPUTS < PARAMETERS.THETA_MIN_DEG) || any(INPUTS > PARAMETERS.THETA_MAX_DEG)
    warning(['Directions outside the training range [%g, %g] deg: ' ...
        'the FCNN extrapolates.'], PARAMETERS.THETA_MIN_DEG, PARAMETERS.THETA_MAX_DEG);
end
if abs(THETA_DES_DEG - THETA_INT_DEG) < PARAMETERS.MIN_SEPARATION_DEG
    warning(['Separation below the %g deg used for training: ' ...
        'LCMV is ill-conditioned and the FCNN extrapolates.'], ...
        PARAMETERS.MIN_SEPARATION_DEG);
end
if ismember(INPUTS, RESULTS.TRAIN_SET.INPUTS, 'rows')
    PAIR_STATUS = 'used for TRAINING';
elseif ismember(INPUTS, RESULTS.VALID_SET.INPUTS, 'rows')
    PAIR_STATUS = 'in the VALIDATION set (not used to fit the weights)';
elseif ismember(INPUTS, RESULTS.TEST_SET.INPUTS, 'rows')
    PAIR_STATUS = 'in the TEST set (never seen in training)';
else
    PAIR_STATUS = 'NEW pair (not in the dataset)';
end

% .. Generate the array geometry (same as MAIN_FCNN_LCMV) ..
[X_POSITIONS_M, Y_POSITIONS_M] = GENERATE_LCMV_ARRAY_GEOMETRY( ...
    PARAMETERS.NUM_ELEMENT_X, PARAMETERS.NUM_ELEMENT_Y, ...
    PARAMETERS.ELEMENT_SPACING_X, PARAMETERS.ELEMENT_SPACING_X, ...
    PARAMETERS.FREQUENCY_HZ);

% .. Reference LCMV weights ..
COVARIANCE_MATRIX = COMPUTE_LCMV_COVARIANCE(X_POSITIONS_M, Y_POSITIONS_M, ...
    PARAMETERS.FREQUENCY_HZ, PARAMETERS.NOISE_POWER, THETA_INT_DEG, ...
    PHI_DEG, PARAMETERS.INT_POWER, PARAMETERS.DIAGONAL_LOADING);
WEIGHTS_LCMV = COMPUTE_LCMV_WEIGHTS(X_POSITIONS_M, Y_POSITIONS_M, ...
    PARAMETERS.FREQUENCY_HZ, THETA_DES_DEG, PHI_DEG, THETA_INT_DEG, ...
    PHI_DEG, COVARIANCE_MATRIX);

% .. FCNN weights ..
WEIGHTS_FCNN = PREDICT_FCNN_WEIGHTS(FCNN, INPUTS).';

% .. Metrics (same definitions as EVALUATE_FCNN_PERFORMANCE) ..
STEERING_DES = COMPUTE_LCMV_STEERING_VECTOR(X_POSITIONS_M, Y_POSITIONS_M, ...
    PARAMETERS.FREQUENCY_HZ, THETA_DES_DEG, PHI_DEG);
STEERING_INT = COMPUTE_LCMV_STEERING_VECTOR(X_POSITIONS_M, Y_POSITIONS_M, ...
    PARAMETERS.FREQUENCY_HZ, THETA_INT_DEG, PHI_DEG);
% .. True interference-plus-noise covariance (no diagonal loading) ..
COVARIANCE_IN = PARAMETERS.NOISE_POWER * eye(numel(X_POSITIONS_M)) + ...
    PARAMETERS.INT_POWER * (STEERING_INT * STEERING_INT');

ALL_WEIGHTS = {WEIGHTS_LCMV, WEIGHTS_FCNN};
GAIN_DB = zeros(1, 2);
NULL_DEPTH_DB = zeros(1, 2);
SINR_DB = zeros(1, 2);
for METHOD_INDEX = 1:2
    WEIGHTS = ALL_WEIGHTS{METHOD_INDEX};
    RESPONSE_DES = abs(WEIGHTS' * STEERING_DES);
    RESPONSE_INT = abs(WEIGHTS' * STEERING_INT);
    GAIN_DB(METHOD_INDEX) = 20*log10(RESPONSE_DES);
    NULL_DEPTH_DB(METHOD_INDEX) = 20*log10(max(RESPONSE_INT / RESPONSE_DES, 1e-15));
    SINR_DB(METHOD_INDEX) = 10*log10(PARAMETERS.SIGNAL_POWER * RESPONSE_DES^2 / ...
        real(WEIGHTS' * COVARIANCE_IN * WEIGHTS));
end
WEIGHT_NMSE_DB = 10*log10(norm(WEIGHTS_FCNN - WEIGHTS_LCMV)^2 / norm(WEIGHTS_LCMV)^2);

% .. Display the results ..
fprintf('================ FCNN vs LCMV : one test pair ================\n');
fprintf('Desired direction     : %g deg\n', THETA_DES_DEG);
fprintf('Interference direction: %g deg\n', THETA_INT_DEG);
fprintf('This pair is          : %s\n\n', PAIR_STATUS);
fprintf('%-28s %12s %12s\n', 'Metric', 'LCMV', 'FCNN');
fprintf('%-28s %12.3f %12.3f\n', 'Desired gain [dB]', GAIN_DB);
fprintf('%-28s %12.1f %12.1f\n', 'Null depth [dB]', NULL_DEPTH_DB);
fprintf('%-28s %12.3f %12.3f\n', 'Output SINR [dB]', SINR_DB);
fprintf('%-28s %12s %12.1f\n', 'Weight NMSE [dB]', '-', WEIGHT_NMSE_DB);
fprintf('\nSINR loss (LCMV - FCNN)  : %.3f dB\n', SINR_DB(1) - SINR_DB(2));
fprintf('Criteria (|gain| <= %.1f dB, null <= %g dB): %s\n', ...
    0.5, -40, string(abs(GAIN_DB(2)) <= 0.5 && NULL_DEPTH_DB(2) <= -40));
fprintf('\n%-8s %22s %22s\n', 'Element', 'LCMV weight', 'FCNN weight');
for ELEMENT_INDEX = 1:numel(WEIGHTS_LCMV)
    fprintf('w%-7d %10.6f %+10.6fj %10.6f %+10.6fj\n', ELEMENT_INDEX, ...
        real(WEIGHTS_LCMV(ELEMENT_INDEX)), imag(WEIGHTS_LCMV(ELEMENT_INDEX)), ...
        real(WEIGHTS_FCNN(ELEMENT_INDEX)), imag(WEIGHTS_FCNN(ELEMENT_INDEX)));
end
fprintf('==============================================================\n');

% .. Plot the patterns and the weights ..
THETA_PLOT_DEG = linspace(THETA_MIN_PLOT_DEG, THETA_MAX_PLOT_DEG, NUM_SAMPLE_THETA);
PATTERN_DB = zeros(2, NUM_SAMPLE_THETA);
for SAMPLE_INDEX = 1:NUM_SAMPLE_THETA
    STEERING_VECTOR = COMPUTE_LCMV_STEERING_VECTOR(X_POSITIONS_M, ...
        Y_POSITIONS_M, PARAMETERS.FREQUENCY_HZ, THETA_PLOT_DEG(SAMPLE_INDEX), PHI_DEG);
    PATTERN_DB(1, SAMPLE_INDEX) = 20*log10(max(abs(WEIGHTS_LCMV' * STEERING_VECTOR), 1e-12));
    PATTERN_DB(2, SAMPLE_INDEX) = 20*log10(max(abs(WEIGHTS_FCNN' * STEERING_VECTOR), 1e-12));
end
PATTERN_DB = PATTERN_DB - max(PATTERN_DB, [], 2);   % Normalise each pattern to its peak (0 dB)

figure(1);
clf;
set(gcf, 'Name', 'FCNN vs LCMV - one pair', 'Position', [100 100 900 700]);
subplot(2, 1, 1);
plot(THETA_PLOT_DEG, PATTERN_DB(1, :), 'LineWidth', 1.5);
hold on;
plot(THETA_PLOT_DEG, PATTERN_DB(2, :), '--', 'LineWidth', 1.5);
xline(THETA_DES_DEG, ':g', 'LineWidth', 1.5);
xline(THETA_INT_DEG, ':r', 'LineWidth', 1.5);
grid on;
ylim([MIN_PATTERN_DB, max(PATTERN_DB(:)) + 5]);
xlabel('\theta [deg]');
ylabel('Normalized pattern [dB]');
legend('LCMV', 'FCNN', 'Desired', 'Interference', 'Location', 'southwest');
title(sprintf('\\theta_d = %g deg, \\theta_i = %g deg, FCNN null depth = %.1f dB', ...
    THETA_DES_DEG, THETA_INT_DEG, NULL_DEPTH_DB(2)));

subplot(2, 2, 3);
bar([abs(WEIGHTS_LCMV), abs(WEIGHTS_FCNN)]);
grid on;
xlabel('Element n');
ylabel('|w_n|');
legend('LCMV', 'FCNN', 'Location', 'best');
title('Weight amplitudes');

subplot(2, 2, 4);
plot(rad2deg(angle(WEIGHTS_LCMV)), 'o-', 'LineWidth', 1.5);
hold on;
plot(rad2deg(angle(WEIGHTS_FCNN)), 'x--', 'LineWidth', 1.5);
grid on;
xlabel('Element n');
ylabel('Phase [deg]');
legend('LCMV', 'FCNN', 'Location', 'best');
title('Weight phases');
