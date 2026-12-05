%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%                                                                         %
%       *** FCNN vs LCMV - Test for one scenario (1 to 4 jammers) ***     %
%                                                                         %
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% Description: choose a desired direction and the directions of 1 to 4   %
%              jammers, then compare the weights predicted by the two    %
%              trained networks (FCNN-MSE, FCNN-PHYSICS) with the        %
%              reference LCMV weights for that scenario: desired gain,   %
%              null depth toward each jammer, output SINR, weight error, %
%              array responses and weights.                              %
%                                                                         %
% Use:         change the angles in the cell below, Ctrl+Enter.          %
% Requires:    OUTPUT/FCNN_RESULTS.mat, written by                       %
%              MAIN_FCNN_LCMV_MULTI_JAMMER. The networks are loaded, not %
%              retrained: the result is immediate.                       %
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

%% ====== TEST CELL: change the angles, then press Ctrl+Enter ======
% The whole test is in this one cell (Run Section). Change the angles and
% run it again as many times as you want.
clc;

% .. INPUT PARAMETERS (change the directions here) ..
THETA_DES_DEG = 10;                   % Desired signal (user) direction [deg]
THETA_INT_DEG = [-40, 30, -15, 50];   % Jammer directions [deg], 1 to 4 values

% .. Pattern plot ..
THETA_MIN_PLOT_DEG = -90;
THETA_MAX_PLOT_DEG = 90;
NUM_SAMPLE_THETA = 721;
MIN_PATTERN_DB = -80;

% .. Trained networks and fixed scenario ..
RESULTS_FILE = fullfile('OUTPUT', 'FCNN_RESULTS.mat');

% .. Load the trained networks and the fixed scenario ..
if ~isfile(RESULTS_FILE)
    error('File %s not found: run MAIN_FCNN_LCMV_MULTI_JAMMER first.', RESULTS_FILE);
end
RESULTS = load(RESULTS_FILE, 'MODELS', 'MODEL_NAMES', 'PARAMETERS');
MODELS = RESULTS.MODELS;
MODEL_NAMES = RESULTS.MODEL_NAMES;
PARAMETERS = RESULTS.PARAMETERS;
PHI_DEG = PARAMETERS.PHI_DEG;
NUM_JAMMERS = numel(THETA_INT_DEG);
THETA_INT_DEG = sort(THETA_INT_DEG(:).');

% .. Check the requested directions against the training domain ..
if NUM_JAMMERS < 1 || NUM_JAMMERS > PARAMETERS.MAX_NUM_JAMMERS
    error('Give 1 to %d jammer directions.', PARAMETERS.MAX_NUM_JAMMERS);
end
ALL_DIRECTIONS = sort([THETA_DES_DEG, THETA_INT_DEG]);
if any(ALL_DIRECTIONS < PARAMETERS.THETA_MIN_DEG) || any(ALL_DIRECTIONS > PARAMETERS.THETA_MAX_DEG)
    warning(['Directions outside the training range [%g, %g] deg: ' ...
        'the networks extrapolate.'], PARAMETERS.THETA_MIN_DEG, PARAMETERS.THETA_MAX_DEG);
end
if min(diff(ALL_DIRECTIONS)) < PARAMETERS.MIN_SEPARATION_DEG
    warning(['Two directions are closer than the %g deg used for training: ' ...
        'LCMV is ill-conditioned and the networks extrapolate.'], ...
        PARAMETERS.MIN_SEPARATION_DEG);
end

% .. Generate the array geometry (same as MAIN_FCNN_LCMV_MULTI_JAMMER) ..
[X_POSITIONS_M, Y_POSITIONS_M] = GENERATE_LCMV_ARRAY_GEOMETRY( ...
    PARAMETERS.NUM_ELEMENT_X, PARAMETERS.NUM_ELEMENT_Y, ...
    PARAMETERS.ELEMENT_SPACING_X, PARAMETERS.ELEMENT_SPACING_X, ...
    PARAMETERS.FREQUENCY_HZ);
NUM_ELEMENTS = numel(X_POSITIONS_M);

% .. Reference LCMV weights ..
COVARIANCE_MATRIX = COMPUTE_LCMV_COVARIANCE(X_POSITIONS_M, Y_POSITIONS_M, ...
    PARAMETERS.FREQUENCY_HZ, PARAMETERS.NOISE_POWER, THETA_INT_DEG, ...
    PHI_DEG*ones(1, NUM_JAMMERS), PARAMETERS.INT_POWER*ones(1, NUM_JAMMERS), ...
    PARAMETERS.DIAGONAL_LOADING);
WEIGHTS_LCMV = COMPUTE_LCMV_WEIGHTS(X_POSITIONS_M, Y_POSITIONS_M, ...
    PARAMETERS.FREQUENCY_HZ, THETA_DES_DEG, PHI_DEG, THETA_INT_DEG, ...
    PHI_DEG*ones(1, NUM_JAMMERS), COVARIANCE_MATRIX);

% .. Weights of the two networks ..
ALL_WEIGHTS = {WEIGHTS_LCMV};
for MODEL_INDEX = 1:numel(MODELS)
    ALL_WEIGHTS{end+1} = PREDICT_FCNN_WEIGHTS(MODELS{MODEL_INDEX}, ...
        THETA_DES_DEG, THETA_INT_DEG, X_POSITIONS_M, Y_POSITIONS_M, ...
        PARAMETERS.FREQUENCY_HZ, PHI_DEG).'; %#ok<SAGROW>
end
METHOD_NAMES = [{'LCMV'}, MODEL_NAMES];
NUM_METHODS = numel(ALL_WEIGHTS);

% .. Metrics (same definitions as EVALUATE_MULTI_JAMMER_PERFORMANCE) ..
STEERING_DES = COMPUTE_LCMV_STEERING_VECTOR(X_POSITIONS_M, Y_POSITIONS_M, ...
    PARAMETERS.FREQUENCY_HZ, THETA_DES_DEG, PHI_DEG);
STEERING_INT = zeros(NUM_ELEMENTS, NUM_JAMMERS);
for JAMMER_INDEX = 1:NUM_JAMMERS
    STEERING_INT(:, JAMMER_INDEX) = COMPUTE_LCMV_STEERING_VECTOR(X_POSITIONS_M, ...
        Y_POSITIONS_M, PARAMETERS.FREQUENCY_HZ, THETA_INT_DEG(JAMMER_INDEX), PHI_DEG);
end
% .. True interference-plus-noise covariance (no diagonal loading) ..
COVARIANCE_IN = PARAMETERS.NOISE_POWER * eye(NUM_ELEMENTS) + ...
    PARAMETERS.INT_POWER * (STEERING_INT * STEERING_INT');

GAIN_DB = zeros(1, NUM_METHODS);
NULL_DEPTH_DB = zeros(NUM_JAMMERS, NUM_METHODS);
SINR_DB = zeros(1, NUM_METHODS);
WEIGHT_NMSE_DB = nan(1, NUM_METHODS);
for METHOD_INDEX = 1:NUM_METHODS
    WEIGHTS = ALL_WEIGHTS{METHOD_INDEX};
    RESPONSE_DES = abs(WEIGHTS' * STEERING_DES);
    RESPONSE_INT = abs(WEIGHTS' * STEERING_INT);
    GAIN_DB(METHOD_INDEX) = 20*log10(RESPONSE_DES);
    NULL_DEPTH_DB(:, METHOD_INDEX) = 20*log10(max(RESPONSE_INT.' / RESPONSE_DES, 1e-15));
    SINR_DB(METHOD_INDEX) = 10*log10(PARAMETERS.SIGNAL_POWER * RESPONSE_DES^2 / ...
        real(WEIGHTS' * COVARIANCE_IN * WEIGHTS));
    if METHOD_INDEX > 1
        WEIGHT_NMSE_DB(METHOD_INDEX) = 10*log10(norm(WEIGHTS - WEIGHTS_LCMV)^2 / ...
            norm(WEIGHTS_LCMV)^2);
    end
end
WORST_NULL_DB = max(NULL_DEPTH_DB, [], 1);

% .. Display the results ..
fprintf('============= FCNN vs LCMV : one test scenario =============\n');
fprintf('Desired direction     : %g deg\n', THETA_DES_DEG);
fprintf('Jammer directions     : %s deg (%d jammer%s)\n\n', ...
    mat2str(THETA_INT_DEG), NUM_JAMMERS, repmat('s', 1, NUM_JAMMERS > 1));
fprintf('%-26s', 'Metric');
fprintf(' %14s', METHOD_NAMES{:});
fprintf('\n%-26s', 'Desired gain [dB]');
fprintf(' %14.3f', GAIN_DB);
for JAMMER_INDEX = 1:NUM_JAMMERS
    fprintf('\n%-26s', sprintf('Null at %g deg [dB]', THETA_INT_DEG(JAMMER_INDEX)));
    fprintf(' %14.1f', NULL_DEPTH_DB(JAMMER_INDEX, :));
end
fprintf('\n%-26s', 'Worst null [dB]');
fprintf(' %14.1f', WORST_NULL_DB);
fprintf('\n%-26s', 'Output SINR [dB]');
fprintf(' %14.3f', SINR_DB);
fprintf('\n%-26s', 'SINR loss vs LCMV [dB]');
fprintf(' %14s', '-');
fprintf(' %14.3f', SINR_DB(1) - SINR_DB(2:end));
fprintf('\n%-26s', 'Weight NMSE [dB]');
fprintf(' %14s', '-');
fprintf(' %14.1f', WEIGHT_NMSE_DB(2:end));
fprintf('\n%-26s', sprintf('Worst null <= %g dB', PARAMETERS.NULL_DEPTH_TARGET_DB));
fprintf(' %14s', '-');
fprintf(' %14s', string(WORST_NULL_DB(2:end) <= PARAMETERS.NULL_DEPTH_TARGET_DB));
fprintf('\n\n%-8s', 'Element');
fprintf(' %24s', METHOD_NAMES{:});
for ELEMENT_INDEX = 1:NUM_ELEMENTS
    fprintf('\nw%-7d', ELEMENT_INDEX);
    for METHOD_INDEX = 1:NUM_METHODS
        fprintf(' %11.6f %+11.6fj', real(ALL_WEIGHTS{METHOD_INDEX}(ELEMENT_INDEX)), ...
            imag(ALL_WEIGHTS{METHOD_INDEX}(ELEMENT_INDEX)));
    end
end
fprintf('\n============================================================\n');

% .. Plot the patterns and the weights ..
THETA_PLOT_DEG = linspace(THETA_MIN_PLOT_DEG, THETA_MAX_PLOT_DEG, NUM_SAMPLE_THETA);
PATTERN_DB = zeros(NUM_METHODS, NUM_SAMPLE_THETA);
for SAMPLE_INDEX = 1:NUM_SAMPLE_THETA
    STEERING_VECTOR = COMPUTE_LCMV_STEERING_VECTOR(X_POSITIONS_M, ...
        Y_POSITIONS_M, PARAMETERS.FREQUENCY_HZ, THETA_PLOT_DEG(SAMPLE_INDEX), PHI_DEG);
    for METHOD_INDEX = 1:NUM_METHODS
        PATTERN_DB(METHOD_INDEX, SAMPLE_INDEX) = 20*log10(max(abs( ...
            ALL_WEIGHTS{METHOD_INDEX}' * STEERING_VECTOR), 1e-12));
    end
end
PATTERN_DB = PATTERN_DB - max(PATTERN_DB, [], 2);   % Normalise each pattern to its peak (0 dB)

LINE_STYLES = {'-', '-', '--'};
METHOD_COLORS = [0 0.447 0.741; 0.850 0.325 0.098; 0.494 0.184 0.556];
figure(1);
clf;
set(gcf, 'Name', 'FCNN vs LCMV - one scenario', 'Position', [100 100 950 720]);
subplot(2, 1, 1);
for METHOD_INDEX = 1:NUM_METHODS
    plot(THETA_PLOT_DEG, PATTERN_DB(METHOD_INDEX, :), LINE_STYLES{METHOD_INDEX}, ...
        'LineWidth', 1.5, 'Color', METHOD_COLORS(METHOD_INDEX, :));
    hold on;
end
xline(THETA_DES_DEG, ':g', 'LineWidth', 1.5);
for JAMMER_INDEX = 1:NUM_JAMMERS
    xline(THETA_INT_DEG(JAMMER_INDEX), ':r', 'LineWidth', 1.5);
end
grid on;
ylim([MIN_PATTERN_DB, 5]);
xlabel('\theta [deg]');
ylabel('Normalized pattern [dB]');
legend([METHOD_NAMES, {'Desired', 'Jammer'}], 'Location', 'southwest');
title(sprintf('\\theta_d = %g deg, %d jammer%s, worst null %s = %.1f dB, %s = %.1f dB', ...
    THETA_DES_DEG, NUM_JAMMERS, repmat('s', 1, NUM_JAMMERS > 1), ...
    METHOD_NAMES{2}, WORST_NULL_DB(2), METHOD_NAMES{3}, WORST_NULL_DB(3)));

subplot(2, 2, 3);
BAR_HANDLES = bar(abs([ALL_WEIGHTS{:}]));
for METHOD_INDEX = 1:NUM_METHODS
    BAR_HANDLES(METHOD_INDEX).FaceColor = METHOD_COLORS(METHOD_INDEX, :);
end
grid on;
xlabel('Element n');
ylabel('|w_n|');
legend(METHOD_NAMES, 'Location', 'best');
title('Weight amplitudes');

subplot(2, 2, 4);
MARKERS = {'o-', 'x-', 's--'};
for METHOD_INDEX = 1:NUM_METHODS
    plot(rad2deg(angle(ALL_WEIGHTS{METHOD_INDEX})), MARKERS{METHOD_INDEX}, ...
        'LineWidth', 1.5, 'Color', METHOD_COLORS(METHOD_INDEX, :));
    hold on;
end
grid on;
xlabel('Element n');
ylabel('Phase [deg]');
legend(METHOD_NAMES, 'Location', 'best');
title('Weight phases');
