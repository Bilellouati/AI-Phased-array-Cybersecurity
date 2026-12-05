%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%                                                                         %
%     *** Step 3 - Non-uniform array versus the uniform array ***        %
%                                                                         %
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% Description: the test scenarios of step 3 (directions at least 4 deg   %
%              apart) are solved with four methods:                       %
%              - LCMV on the uniform lambda/2 array (step 2 array);       %
%              - the step-2 network on the uniform array;                 %
%              - LCMV on the non-uniform array (step 3 array);            %
%              - the step-3 network on the non-uniform array.             %
%              The scenarios are split into two groups:                   %
%              - "separated": all directions at least 8 deg apart, the    %
%                domain the step-2 network was trained on;                %
%              - "close": at least two directions less than 8 deg apart   %
%                (outside the domain of the step-2 network).              %
%                                                                         %
% Metrics:     output SINR (best possible: 9.0 dB), worst null toward the %
%              jammers, and whether the beam stays on the user (pattern   %
%              toward the user within 1 dB of its peak).                  %
%                                                                         %
% Requires:    OUTPUT/FCNN_RESULTS.mat (MAIN_FCNN_LCMV_NON_UNIFORM) and   %
%              ../STEP2_FCNN_LCMV_MULTI_JAMMER/OUTPUT/FCNN_RESULTS.mat    %
%              (MAIN_FCNN_LCMV_MULTI_JAMMER).                             %
% Writes:      OUTPUT/COMPARISON/ (summary and figure)                    %
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

clearvars;
close all;
clc;

%% .. INPUT PARAMETERS ..
RESULTS_FILE = fullfile('OUTPUT', 'FCNN_RESULTS.mat');
STEP2_RESULTS_FILE = fullfile('..', 'STEP2_FCNN_LCMV_MULTI_JAMMER', 'OUTPUT', 'FCNN_RESULTS.mat');
MODEL_INDEX = 2;                    % FCNN-PHYSICS in both steps
USER_ON_PEAK_DB = -1;               % Beam on the user: within 1 dB of the peak
NUM_SAMPLE_THETA = 721;             % Pattern grid over [-90, 90] deg
OUTPUT_FOLDER = fullfile('OUTPUT', 'COMPARISON');

%% .. Load both steps ..
if ~isfile(RESULTS_FILE)
    error('File %s not found: run MAIN_FCNN_LCMV_NON_UNIFORM first.', RESULTS_FILE);
end
if ~isfile(STEP2_RESULTS_FILE)
    error('File %s not found: run MAIN_FCNN_LCMV_MULTI_JAMMER in the step 2 folder first.', ...
        STEP2_RESULTS_FILE);
end
STEP3 = load(RESULTS_FILE, 'TEST_SET', 'WEIGHTS_MODELS', 'PARAMETERS');
STEP2 = load(STEP2_RESULTS_FILE, 'MODELS', 'PARAMETERS');
P = STEP3.PARAMETERS;
TEST_SET = STEP3.TEST_SET;
THETA_DES = TEST_SET.THETA_DES_DEG;
THETA_INT = TEST_SET.THETA_INT_DEG;
NUM_JAMMERS = TEST_SET.NUM_JAMMERS;
NUM_SCENARIOS = numel(THETA_DES);
MAX_K = TEST_SET.MAX_NUM_JAMMERS;
SEPARATION_LIMIT_DEG = STEP2.PARAMETERS.MIN_SEPARATION_DEG;   % 8 deg

%% .. The two arrays ..
[X_NON_UNIFORM_M, Y_NON_UNIFORM_M] = GENERATE_NON_UNIFORM_ARRAY_GEOMETRY( ...
    P.ELEMENT_POSITIONS_WL, P.FREQUENCY_HZ);
UNIFORM_WL = (0:STEP2.PARAMETERS.NUM_ELEMENT_X - 1) * STEP2.PARAMETERS.ELEMENT_SPACING_X;
[X_UNIFORM_M, Y_UNIFORM_M] = GENERATE_NON_UNIFORM_ARRAY_GEOMETRY(UNIFORM_WL, P.FREQUENCY_HZ);

%% .. Weights of the four methods ..
fprintf('Computing LCMV on the uniform array for %d scenarios...\n', NUM_SCENARIOS);
WEIGHTS_LCMV_UNIFORM = complex(zeros(NUM_SCENARIOS, numel(UNIFORM_WL)));
for SCENARIO_INDEX = 1:NUM_SCENARIOS
    JAMMERS = THETA_INT(SCENARIO_INDEX, 1:NUM_JAMMERS(SCENARIO_INDEX));
    PHI_INT = P.PHI_DEG * ones(size(JAMMERS));
    COVARIANCE = COMPUTE_LCMV_COVARIANCE(X_UNIFORM_M, Y_UNIFORM_M, P.FREQUENCY_HZ, ...
        P.NOISE_POWER, JAMMERS, PHI_INT, P.INT_POWER * ones(size(JAMMERS)), P.DIAGONAL_LOADING);
    WEIGHTS_LCMV_UNIFORM(SCENARIO_INDEX, :) = COMPUTE_LCMV_WEIGHTS(X_UNIFORM_M, Y_UNIFORM_M, ...
        P.FREQUENCY_HZ, THETA_DES(SCENARIO_INDEX), P.PHI_DEG, JAMMERS, PHI_INT, COVARIANCE).';
end
WEIGHTS_FCNN_UNIFORM = PREDICT_FCNN_WEIGHTS(STEP2.MODELS{MODEL_INDEX}, THETA_DES, THETA_INT, ...
    X_UNIFORM_M, Y_UNIFORM_M, P.FREQUENCY_HZ, P.PHI_DEG);

METHOD_NAMES = {'LCMV, uniform', 'FCNN step 2, uniform', ...
    'LCMV, non-uniform', 'FCNN step 3, non-uniform'};
METHOD_WEIGHTS = {WEIGHTS_LCMV_UNIFORM, WEIGHTS_FCNN_UNIFORM, ...
    TEST_SET.WEIGHTS, STEP3.WEIGHTS_MODELS{MODEL_INDEX}};
METHOD_X = {X_UNIFORM_M, X_UNIFORM_M, X_NON_UNIFORM_M, X_NON_UNIFORM_M};
METHOD_Y = {Y_UNIFORM_M, Y_UNIFORM_M, Y_NON_UNIFORM_M, Y_NON_UNIFORM_M};
NUM_METHODS = numel(METHOD_NAMES);

%% .. Metrics ..
THETA_GRID_DEG = linspace(-90, 90, NUM_SAMPLE_THETA);
SINR_DB = zeros(NUM_SCENARIOS, NUM_METHODS);
WORST_NULL_DB = zeros(NUM_SCENARIOS, NUM_METHODS);
USER_VS_PEAK_DB = zeros(NUM_SCENARIOS, NUM_METHODS);
for METHOD_INDEX = 1:NUM_METHODS
    [SINR_DB(:, METHOD_INDEX), WORST_NULL_DB(:, METHOD_INDEX), USER_VS_PEAK_DB(:, METHOD_INDEX)] = ...
        SCENARIO_METRICS(METHOD_WEIGHTS{METHOD_INDEX}, METHOD_X{METHOD_INDEX}, ...
        METHOD_Y{METHOD_INDEX}, P, THETA_DES, THETA_INT, NUM_JAMMERS, THETA_GRID_DEG);
end

% .. Groups: closest pair of directions (user included) ..
MIN_GAP_DEG = zeros(NUM_SCENARIOS, 1);
for SCENARIO_INDEX = 1:NUM_SCENARIOS
    MIN_GAP_DEG(SCENARIO_INDEX) = min(diff(sort([THETA_DES(SCENARIO_INDEX), ...
        THETA_INT(SCENARIO_INDEX, 1:NUM_JAMMERS(SCENARIO_INDEX))])));
end
GROUP_NAMES = {sprintf('separated (all >= %g deg)', SEPARATION_LIMIT_DEG), ...
    sprintf('close (a pair < %g deg)', SEPARATION_LIMIT_DEG)};
GROUP_SELECT = {MIN_GAP_DEG >= SEPARATION_LIMIT_DEG, MIN_GAP_DEG < SEPARATION_LIMIT_DEG};

%% .. Summary ..
IDEAL_SINR_DB = 10*log10(numel(P.ELEMENT_POSITIONS_WL) * P.SIGNAL_POWER / P.NOISE_POWER);
LINES = {};
LINES{end+1} = '========== Step 3: non-uniform array vs. uniform array ==========';
LINES{end+1} = sprintf('Test scenarios   : %d (step 3 test set, directions >= %g deg apart)', ...
    NUM_SCENARIOS, P.MIN_SEPARATION_DEG);
LINES{end+1} = sprintf('Uniform array    : %s lambda', mat2str(UNIFORM_WL));
LINES{end+1} = sprintf('Non-uniform array: %s lambda', mat2str(P.ELEMENT_POSITIONS_WL));
LINES{end+1} = sprintf('Best possible SINR (no jammer): %.2f dB', IDEAL_SINR_DB);
for GROUP_INDEX = 1:numel(GROUP_NAMES)
    SELECT = GROUP_SELECT{GROUP_INDEX};
    LINES{end+1} = ''; %#ok<SAGROW>
    LINES{end+1} = sprintf('-- %s: %d scenarios (%.1f %%) --', GROUP_NAMES{GROUP_INDEX}, ...
        sum(SELECT), 100*mean(SELECT)); %#ok<SAGROW>
    LINES{end+1} = sprintf('%-26s | %9s %9s | %10s | %10s %10s', 'method', 'SINR med', ...
        'SINR 5%', 'beam on', 'worst null', 'null<=-40'); %#ok<SAGROW>
    LINES{end+1} = sprintf('%-26s | %9s %9s | %10s | %10s %10s', '', '[dB]', '[dB]', ...
        'user [%]', 'med [dB]', '[%]'); %#ok<SAGROW>
    for METHOD_INDEX = 1:NUM_METHODS
        NOTE = '';
        if METHOD_INDEX == 2 && GROUP_INDEX == 2
            NOTE = '  (outside its training domain)';
        end
        LINES{end+1} = sprintf('%-26s | %9.2f %9.2f | %10.1f | %10.1f %10.1f%s', ...
            METHOD_NAMES{METHOD_INDEX}, median(SINR_DB(SELECT, METHOD_INDEX)), ...
            PERCENTILE_LOW(SINR_DB(SELECT, METHOD_INDEX), 5), ...
            100*mean(USER_VS_PEAK_DB(SELECT, METHOD_INDEX) >= USER_ON_PEAK_DB), ...
            median(WORST_NULL_DB(SELECT, METHOD_INDEX)), ...
            100*mean(WORST_NULL_DB(SELECT, METHOD_INDEX) <= P.NULL_DEPTH_TARGET_DB), NOTE); %#ok<SAGROW>
    end
end
LINES{end+1} = '';
LINES{end+1} = '-- Median SINR [dB] per number of jammers, close scenarios --';
LINES{end+1} = sprintf('%-26s |%s', 'method', sprintf('   K = %d', 1:MAX_K));
for METHOD_INDEX = [1 3 4]
    VALUES = arrayfun(@(K) median(SINR_DB(GROUP_SELECT{2} & NUM_JAMMERS == K, METHOD_INDEX)), 1:MAX_K);
    LINES{end+1} = sprintf('%-26s |%s', METHOD_NAMES{METHOD_INDEX}, sprintf(' %7.2f', VALUES)); %#ok<SAGROW>
end
LINES{end+1} = '(LCMV worst null: -300 dB = numerical floor of an exact null)';
LINES{end+1} = '=================================================================';
fprintf('\n%s\n', strjoin(LINES, newline));

%% .. Write the results ..
if ~exist(OUTPUT_FOLDER, 'dir')
    mkdir(OUTPUT_FOLDER);
end
FILE_ID = fopen(fullfile(OUTPUT_FOLDER, 'COMPARISON_SUMMARY.txt'), 'w');
fprintf(FILE_ID, '%s\n', LINES{:});
fclose(FILE_ID);
save(fullfile(OUTPUT_FOLDER, 'COMPARISON.mat'), 'METHOD_NAMES', 'SINR_DB', ...
    'WORST_NULL_DB', 'USER_VS_PEAK_DB', 'MIN_GAP_DEG', 'NUM_JAMMERS', 'GROUP_NAMES');

% .. Figure: median SINR versus the closest gap, and SINR distribution of close scenarios ..
METHOD_COLORS = [0 0.447 0.741; 0.301 0.745 0.933; 0.466 0.674 0.188; 0.850 0.325 0.098];
METHOD_STYLES = {'-', '--', '-', '--'};
GAP_EDGES = P.MIN_SEPARATION_DEG:1:20;
GAP_CENTERS = GAP_EDGES(1:end-1) + 0.5;
FIGURE_HANDLE = figure('Color', 'w', 'Position', [100 100 1150 430], 'Name', 'Comparison');
subplot(1, 2, 1);
for METHOD_INDEX = 1:NUM_METHODS
    MEDIANS = nan(size(GAP_CENTERS));
    for BIN_INDEX = 1:numel(GAP_CENTERS)
        IN_BIN = MIN_GAP_DEG >= GAP_EDGES(BIN_INDEX) & MIN_GAP_DEG < GAP_EDGES(BIN_INDEX + 1);
        if any(IN_BIN)
            MEDIANS(BIN_INDEX) = median(SINR_DB(IN_BIN, METHOD_INDEX));
        end
    end
    plot(GAP_CENTERS, MEDIANS, METHOD_STYLES{METHOD_INDEX}, 'LineWidth', 1.8, ...
        'Color', METHOD_COLORS(METHOD_INDEX, :));
    hold on;
end
xline(SEPARATION_LIMIT_DEG, ':k', 'step 2 limit', 'LabelVerticalAlignment', 'bottom');
yline(IDEAL_SINR_DB, ':k', 'no jammer', 'LabelHorizontalAlignment', 'left');
grid on;
xlabel('Closest pair of directions [deg]');
ylabel('Median output SINR [dB]');
title('SINR versus the closest pair of directions');
legend(METHOD_NAMES, 'Location', 'southeast');
subplot(1, 2, 2);
CLOSE_SELECT = GROUP_SELECT{2};
for METHOD_INDEX = [1 3 4]
    VALUES = sort(SINR_DB(CLOSE_SELECT, METHOD_INDEX));
    plot(VALUES, (1:numel(VALUES)) / numel(VALUES), METHOD_STYLES{METHOD_INDEX}, ...
        'LineWidth', 1.8, 'Color', METHOD_COLORS(METHOD_INDEX, :));
    hold on;
end
grid on;
xlim([-10, IDEAL_SINR_DB + 0.5]);
xlabel('Output SINR [dB]');
ylabel('Share of scenarios');
title(sprintf('SINR distribution, close scenarios (a pair < %g deg)', SEPARATION_LIMIT_DEG));
legend(METHOD_NAMES([1 3 4]), 'Location', 'northwest');
exportgraphics(FIGURE_HANDLE, fullfile(OUTPUT_FOLDER, 'FIG_COMPARISON.png'), 'Resolution', 150);
fprintf('Outputs written to the folder: %s\n', OUTPUT_FOLDER);

%% .. Local functions ..
function [SINR_DB, WORST_NULL_DB, USER_VS_PEAK_DB] = SCENARIO_METRICS(WEIGHTS, ...
    X_POSITIONS_M, Y_POSITIONS_M, P, THETA_DES, THETA_INT, NUM_JAMMERS, THETA_GRID_DEG)
% Output SINR, worst null (relative to the user) and level toward the user
% relative to the pattern peak, for every scenario. Rows of WEIGHTS are the
% weight vectors w; the array response is w' a.
NUM_SCENARIOS = numel(THETA_DES);
SINR_DB = zeros(NUM_SCENARIOS, 1);
WORST_NULL_DB = zeros(NUM_SCENARIOS, 1);
for SCENARIO_INDEX = 1:NUM_SCENARIOS
    W = WEIGHTS(SCENARIO_INDEX, :).';
    STEER_DES = COMPUTE_LCMV_STEERING_VECTOR(X_POSITIONS_M, Y_POSITIONS_M, ...
        P.FREQUENCY_HZ, THETA_DES(SCENARIO_INDEX), P.PHI_DEG);
    STEER_INT = COMPUTE_LCMV_STEERING_VECTOR(X_POSITIONS_M, Y_POSITIONS_M, ...
        P.FREQUENCY_HZ, THETA_INT(SCENARIO_INDEX, 1:NUM_JAMMERS(SCENARIO_INDEX)), P.PHI_DEG);
    RESPONSE_DES = W' * STEER_DES;
    COVARIANCE = P.NOISE_POWER * eye(numel(W)) + P.INT_POWER * (STEER_INT * STEER_INT');
    SINR_DB(SCENARIO_INDEX) = 10*log10(P.SIGNAL_POWER * abs(RESPONSE_DES)^2 / ...
        real(W' * COVARIANCE * W));
    WORST_NULL_DB(SCENARIO_INDEX) = max(20*log10(max(abs(W' * STEER_INT), 1e-15) / abs(RESPONSE_DES)));
end
GRID_STEERING = COMPUTE_LCMV_STEERING_VECTOR(X_POSITIONS_M, Y_POSITIONS_M, ...
    P.FREQUENCY_HZ, THETA_GRID_DEG, P.PHI_DEG);
USER_VS_PEAK_DB = zeros(NUM_SCENARIOS, 1);
CHUNK = 1000;
for FIRST = 1:CHUNK:NUM_SCENARIOS
    ROWS = FIRST:min(FIRST + CHUNK - 1, NUM_SCENARIOS);
    PEAK = max(abs(conj(WEIGHTS(ROWS, :)) * GRID_STEERING), [], 2);
    STEER_DES = COMPUTE_LCMV_STEERING_VECTOR(X_POSITIONS_M, Y_POSITIONS_M, ...
        P.FREQUENCY_HZ, THETA_DES(ROWS).', P.PHI_DEG);
    RESPONSE_DES = abs(sum(conj(WEIGHTS(ROWS, :)).' .* STEER_DES, 1)).';
    USER_VS_PEAK_DB(ROWS) = 20*log10(RESPONSE_DES ./ PEAK);
end
end

function VALUE = PERCENTILE_LOW(DATA, PERCENT)
% Percentile without the Statistics Toolbox (nearest rank).
SORTED = sort(DATA(:));
VALUE = SORTED(max(1, ceil(PERCENT / 100 * numel(SORTED))));
end
