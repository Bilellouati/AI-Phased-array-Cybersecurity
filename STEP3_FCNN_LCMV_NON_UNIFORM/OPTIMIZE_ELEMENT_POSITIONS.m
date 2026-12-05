%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%                                                                         %
%     *** Step 3 - Optimization of the non-uniform element positions ***  %
%                                                                         %
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% Description: chooses the positions of the 8 elements of a linear array %
%              of fixed length, with a minimum spacing between            %
%              neighbours, so that LCMV performs well when jammers are    %
%              close to the user (directions at least MIN_SEPARATION_DEG  %
%              apart, 1 to 4 jammers).                                    %
%                                                                         %
% Criterion:   on a fixed set of random design scenarios, maximize        %
%                 mean(SINR) + mean(worst WORST_FRACTION of the SINR)     %
%              (both in dB). The second term protects the worst cases,   %
%              such as a jammer on a grating lobe of the user.            %
%                                                                         %
% Method:      the 7 gaps are written as                                  %
%                 gap = MIN_SPACING + (spare length) x softmax(z),        %
%              so that every z gives a valid array; z is optimized with   %
%              fminsearch from several starting points (base MATLAB).     %
%                                                                         %
% Check:       the best array is compared with the uniform lambda/2 array %
%              and the hand-picked array on an independent set of         %
%              scenarios.                                                 %
%                                                                         %
% Writes:      OUTPUT/POSITIONS/ (positions, check table, figure). Copy   %
%              the printed positions into MAIN_FCNN_LCMV_NON_UNIFORM.m.   %
% Requires:    base MATLAB only (no toolbox).                             %
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

clearvars;
close all;
clc;

%% .. INPUT PARAMETERS ..
% .. Array ..
NUM_ELEMENTS = 8;
ARRAY_LENGTH_WL = 7.0;              % First to last element [wavelengths]
MIN_SPACING_WL = 0.5;               % Smallest gap between neighbours [wavelengths]

% .. Signal scenario (same as the FCNN steps) ..
SIGNAL_POWER = 1.0;
NOISE_POWER = 1.0;
INT_POWER = 100;
DIAGONAL_LOADING = 1.0e-3;

% .. Scenarios ..
MAX_NUM_JAMMERS = 4;
THETA_MIN_DEG = -60;
THETA_MAX_DEG = 60;
MIN_SEPARATION_DEG = 4;             % Same as the step 3 dataset
NUM_DESIGN_PER_K = 150;             % Scenarios used by the optimization
NUM_CHECK_PER_K = 1000;             % Independent scenarios for the check
DESIGN_SEED = 2;
CHECK_SEED = 3;

% .. Optimization ..
WORST_FRACTION = 0.10;              % Share of worst scenarios in the criterion
SINR_FLOOR_DB = -30;                % Clip of the SINR (no-solution cases)
NUM_RANDOM_STARTS = 6;              % Random starting arrays (+ hand-picked + uniform)
MAX_FUN_EVALS = 1500;               % fminsearch budget per start
OPTIMIZATION_SEED = 1;

% .. Reference arrays (positions in wavelengths) ..
HAND_PICKED_WL = [0 0.6 1.5 2.4 3.6 4.8 6.0 7.0];
UNIFORM_WL = (0:NUM_ELEMENTS-1) * 0.5;

% .. Check ..
USER_ON_PEAK_DB = -1;               % "User on the beam": within 1 dB of the peak
NUM_SAMPLE_THETA = 721;             % Pattern grid over [-90, 90] deg

% .. Output ..
OUTPUT_FOLDER = fullfile('OUTPUT', 'POSITIONS');

%% .. Design and check scenarios ..
SCENARIO_ARGS = {MAX_NUM_JAMMERS, THETA_MIN_DEG, THETA_MAX_DEG, MIN_SEPARATION_DEG};
[DESIGN_DES, DESIGN_INT] = DRAW_SCENARIOS(NUM_DESIGN_PER_K, SCENARIO_ARGS{:}, DESIGN_SEED);
[CHECK_DES, CHECK_INT] = DRAW_SCENARIOS(NUM_CHECK_PER_K, SCENARIO_ARGS{:}, CHECK_SEED);
SINR_ARGS = {SIGNAL_POWER, NOISE_POWER, INT_POWER, DIAGONAL_LOADING};

%% .. Optimization from several starting points ..
SPARE_LENGTH_WL = ARRAY_LENGTH_WL - (NUM_ELEMENTS - 1) * MIN_SPACING_WL;
if SPARE_LENGTH_WL <= 0
    error('ARRAY_LENGTH_WL is too short for NUM_ELEMENTS and MIN_SPACING_WL.');
end
TO_POSITIONS = @(Z) [0, cumsum(MIN_SPACING_WL + SPARE_LENGTH_WL * exp(Z(:).' - max(Z)) ...
    / sum(exp(Z(:).' - max(Z))))];
TO_Z = @(POSITIONS_WL) log(max(diff(POSITIONS_WL) - MIN_SPACING_WL, 1e-3));
COST = @(Z) -CRITERION(SCENARIO_SINR_DB(TO_POSITIONS(Z), DESIGN_DES, DESIGN_INT, ...
    SINR_ARGS{:}), WORST_FRACTION, SINR_FLOOR_DB);

rng(OPTIMIZATION_SEED);
HAND_PICKED_SCALED = HAND_PICKED_WL * ARRAY_LENGTH_WL / HAND_PICKED_WL(end);
STARTS = [{TO_Z(HAND_PICKED_SCALED), zeros(1, NUM_ELEMENTS - 1)}, ...
    arrayfun(@(~) randn(1, NUM_ELEMENTS - 1), 1:NUM_RANDOM_STARTS, 'UniformOutput', false)];
START_NAMES = [{'hand-picked', 'uniform'}, ...
    arrayfun(@(I) sprintf('random %d', I), 1:NUM_RANDOM_STARTS, 'UniformOutput', false)];
OPTIONS = optimset('MaxFunEvals', MAX_FUN_EVALS, 'MaxIter', MAX_FUN_EVALS, 'Display', 'off');
BEST_COST = Inf;
fprintf('Optimizing the positions (%d starts, %d design scenarios)...\n', ...
    numel(STARTS), numel(DESIGN_DES));
for START_INDEX = 1:numel(STARTS)
    START_COST = COST(STARTS{START_INDEX});
    [Z, FINAL_COST] = fminsearch(COST, STARTS{START_INDEX}, OPTIONS);
    fprintf('  start %-12s criterion %6.2f -> %6.2f dB, positions %s\n', ...
        START_NAMES{START_INDEX}, -START_COST, -FINAL_COST, mat2str(TO_POSITIONS(Z), 3));
    if FINAL_COST < BEST_COST
        BEST_COST = FINAL_COST;
        BEST_Z = Z;
    end
end
OPTIMIZED_WL = round(TO_POSITIONS(BEST_Z), 2);

%% .. Check on independent scenarios ..
ARRAY_NAMES = {'Uniform 0.5 lambda', 'Hand-picked', 'Optimized'};
ARRAY_POSITIONS_WL = {UNIFORM_WL, HAND_PICKED_SCALED, OPTIMIZED_WL};
THETA_GRID_DEG = linspace(-90, 90, NUM_SAMPLE_THETA);
CHECK_MIN_GAP = arrayfun(@(M) min(diff(sort([CHECK_DES(M), ...
    CHECK_INT(M, ~isnan(CHECK_INT(M, :)))]))), (1:numel(CHECK_DES)).');
CHECK_K = sum(~isnan(CHECK_INT), 2);
CLOSE = CHECK_MIN_GAP < 8;

LINES = {};
LINES{end+1} = sprintf('========= Step 3: element positions (%d elements) =========', NUM_ELEMENTS);
LINES{end+1} = sprintf('Length %.1f lambda, spacing >= %.1f lambda, directions >= %g deg apart', ...
    ARRAY_LENGTH_WL, MIN_SPACING_WL, MIN_SEPARATION_DEG);
LINES{end+1} = sprintf('Optimized positions [lambda]: %s', mat2str(OPTIMIZED_WL));
LINES{end+1} = sprintf('Check on %d independent scenarios (%d per K); best SINR without jammer %.2f dB', ...
    numel(CHECK_DES), NUM_CHECK_PER_K, 10*log10(NUM_ELEMENTS * SIGNAL_POWER / NOISE_POWER));
LINES{end+1} = '';
LINES{end+1} = sprintf('%-20s | %-27s | %-27s | %s', '', 'median SINR [dB]', ...
    '5th percentile SINR [dB]', 'user within 1 dB of peak');
LINES{end+1} = sprintf('%-20s | %5s %5s %5s %5s %5s | %5s %5s %5s %5s %5s | %6s %6s', 'array', ...
    'K=1', 'K=2', 'K=3', 'K=4', '<8deg', 'K=1', 'K=2', 'K=3', 'K=4', '<8deg', 'all', '<8deg');
for ARRAY_INDEX = 1:numel(ARRAY_NAMES)
    [SINR_DB, USER_DB] = SCENARIO_SINR_DB(ARRAY_POSITIONS_WL{ARRAY_INDEX}, ...
        CHECK_DES, CHECK_INT, SINR_ARGS{:}, THETA_GRID_DEG);
    MEDIANS = arrayfun(@(K) median(SINR_DB(CHECK_K == K)), 1:MAX_NUM_JAMMERS);
    LOWS = arrayfun(@(K) PERCENTILE_LOW(SINR_DB(CHECK_K == K), 5), 1:MAX_NUM_JAMMERS);
    LINES{end+1} = sprintf('%-20s | %5.2f %5.2f %5.2f %5.2f %5.2f | %5.2f %5.2f %5.2f %5.2f %5.2f | %5.1f%% %5.1f%%', ...
        ARRAY_NAMES{ARRAY_INDEX}, MEDIANS, median(SINR_DB(CLOSE)), LOWS, ...
        PERCENTILE_LOW(SINR_DB(CLOSE), 5), 100*mean(USER_DB >= USER_ON_PEAK_DB), ...
        100*mean(USER_DB(CLOSE) >= USER_ON_PEAK_DB)); %#ok<SAGROW>
end
LINES{end+1} = '("<8deg": scenarios whose closest pair of directions is less than 8 deg apart)';
LINES{end+1} = '=============================================================';
fprintf('\n%s\n', strjoin(LINES, newline));

%% .. Write the results ..
if ~exist(OUTPUT_FOLDER, 'dir')
    mkdir(OUTPUT_FOLDER);
end
FILE_ID = fopen(fullfile(OUTPUT_FOLDER, 'POSITIONS_SUMMARY.txt'), 'w');
fprintf(FILE_ID, '%s\n', LINES{:});
fclose(FILE_ID);
save(fullfile(OUTPUT_FOLDER, 'POSITIONS.mat'), 'OPTIMIZED_WL', 'ARRAY_NAMES', ...
    'ARRAY_POSITIONS_WL', 'ARRAY_LENGTH_WL', 'MIN_SPACING_WL', 'MIN_SEPARATION_DEG');

FIGURE_HANDLE = figure('Color', 'w', 'Position', [100 100 1100 420], 'Name', 'Positions');
subplot(1, 2, 1);
for ARRAY_INDEX = 1:numel(ARRAY_NAMES)
    POSITIONS_WL = ARRAY_POSITIONS_WL{ARRAY_INDEX};
    plot(POSITIONS_WL - mean(POSITIONS_WL), ARRAY_INDEX * ones(size(POSITIONS_WL)), ...
        'o', 'MarkerSize', 9, 'LineWidth', 2);
    hold on;
end
yticks(1:numel(ARRAY_NAMES));
yticklabels(ARRAY_NAMES);
ylim([0.5, numel(ARRAY_NAMES) + 0.5]);
grid on;
xlabel('Element position [\lambda]');
title('Element positions');
subplot(1, 2, 2);
for ARRAY_INDEX = [1 3]
    POSITIONS_WL = ARRAY_POSITIONS_WL{ARRAY_INDEX};
    STEERING = exp(1i*2*pi*POSITIONS_WL(:) * sind(THETA_GRID_DEG));
    PATTERN = abs(sum(STEERING, 1)) / NUM_ELEMENTS;
    plot(THETA_GRID_DEG, 20*log10(max(PATTERN, 1e-6)), 'LineWidth', 1.5);
    hold on;
end
grid on;
xlim([-90 90]);
ylim([-40 1]);
xlabel('\theta [deg]');
ylabel('Normalized pattern [dB]');
title('Uniform-amplitude beam toward broadside');
legend(ARRAY_NAMES([1 3]), 'Location', 'south');
exportgraphics(FIGURE_HANDLE, fullfile(OUTPUT_FOLDER, 'FIG_POSITIONS.png'), 'Resolution', 150);
fprintf('Outputs written to the folder: %s\n', OUTPUT_FOLDER);

%% .. Local functions ..
function [THETA_DES, THETA_INT] = DRAW_SCENARIOS(NUM_PER_K, MAX_NUM_JAMMERS, ...
    THETA_MIN, THETA_MAX, MIN_SEPARATION, SEED)
% Random scenarios, NUM_PER_K for each number of jammers; all directions
% at least MIN_SEPARATION apart. Absent jammers are NaN.
rng(SEED);
THETA_DES = zeros(NUM_PER_K * MAX_NUM_JAMMERS, 1);
THETA_INT = nan(NUM_PER_K * MAX_NUM_JAMMERS, MAX_NUM_JAMMERS);
ROW = 0;
for NUM_JAM = 1:MAX_NUM_JAMMERS
    for SCENARIO_INDEX = 1:NUM_PER_K
        while true
            DIRECTIONS = THETA_MIN + (THETA_MAX - THETA_MIN) * rand(1, NUM_JAM + 1);
            if min(diff(sort(DIRECTIONS))) >= MIN_SEPARATION
                break;
            end
        end
        ROW = ROW + 1;
        THETA_DES(ROW) = DIRECTIONS(1);
        THETA_INT(ROW, 1:NUM_JAM) = DIRECTIONS(2:end);
    end
end
end

function [SINR_DB, USER_VS_PEAK_DB] = SCENARIO_SINR_DB(POSITIONS_WL, THETA_DES, ...
    THETA_INT, SIGNAL_POWER, NOISE_POWER, INT_POWER, DIAGONAL_LOADING, THETA_GRID_DEG)
% LCMV output SINR of every scenario (covariance without loading) and,
% if THETA_GRID_DEG is given, level of the pattern toward the user relative
% to its peak. Same LCMV as COMPUTE_LCMV_WEIGHTS, written compactly for speed.
X = POSITIONS_WL(:);
NUM_ELEMENTS = numel(X);
IDENTITY = eye(NUM_ELEMENTS);
NUM_SCENARIOS = numel(THETA_DES);
SINR_DB = zeros(NUM_SCENARIOS, 1);
USER_VS_PEAK_DB = zeros(NUM_SCENARIOS, 1);
if nargin > 7
    GRID_STEERING = exp(1i*2*pi*X * sind(THETA_GRID_DEG));
end
WARNING_STATE = warning('off', 'all');
RESTORE = onCleanup(@() warning(WARNING_STATE));
for M = 1:NUM_SCENARIOS
    JAMMERS = THETA_INT(M, ~isnan(THETA_INT(M, :)));
    STEER_DES = exp(1i*2*pi*X * sind(THETA_DES(M)));
    STEER_INT = exp(1i*2*pi*X * sind(JAMMERS));
    COVARIANCE = NOISE_POWER * IDENTITY + INT_POWER * (STEER_INT * STEER_INT');
    LOADED = COVARIANCE + DIAGONAL_LOADING * real(trace(COVARIANCE)) / NUM_ELEMENTS * IDENTITY;
    CONSTRAINTS = [STEER_DES, STEER_INT];
    R_INVERSE_C = LOADED \ CONSTRAINTS;
    RESPONSE = [1; zeros(numel(JAMMERS), 1)];
    WEIGHTS = R_INVERSE_C * ((CONSTRAINTS' * R_INVERSE_C) \ RESPONSE);
    SINR_DB(M) = 10*log10(SIGNAL_POWER / real(WEIGHTS' * COVARIANCE * WEIGHTS));
    if nargin > 7
        USER_VS_PEAK_DB(M) = -20*log10(max(abs(WEIGHTS' * GRID_STEERING)));
    end
end
SINR_DB(~isfinite(SINR_DB)) = -Inf;
end

function VALUE = CRITERION(SINR_DB, WORST_FRACTION, SINR_FLOOR_DB)
% mean(SINR) + mean(worst WORST_FRACTION of the SINR), SINR clipped below.
SINR_DB = max(SINR_DB, SINR_FLOOR_DB);
SORTED = sort(SINR_DB);
NUM_WORST = max(1, round(WORST_FRACTION * numel(SORTED)));
VALUE = mean(SINR_DB) + mean(SORTED(1:NUM_WORST));
end

function VALUE = PERCENTILE_LOW(DATA, PERCENT)
% Percentile without the Statistics Toolbox (nearest rank).
SORTED = sort(DATA(:));
VALUE = SORTED(max(1, ceil(PERCENT / 100 * numel(SORTED))));
end
