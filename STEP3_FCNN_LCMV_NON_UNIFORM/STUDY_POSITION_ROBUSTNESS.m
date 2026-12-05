%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%                                                                         %
%     *** Step 3 - How good are the optimized element positions? ***      %
%                                                                         %
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% Description: OPTIMIZE_ELEMENT_POSITIONS.m finds the positions with a     %
%              local search (fminsearch, 8 starts). This script checks     %
%              how far the result can be trusted, with four tests:         %
%                                                                         %
%   Test 1 - Restarts:    more starting points (12 per seed) and three    %
%                         different sets of design scenarios. Is there a  %
%                         clearly better array that the first run missed? %
%   Test 2 - Tolerance:   random errors on the element positions (std     %
%                         0.01 to 0.10 lambda). How much is lost if the   %
%                         array is not built exactly?                     %
%   Test 3 - Length:      the same optimization for array lengths 4 to    %
%                         10 lambda. Is 7 lambda a sensible choice?       %
%   Test 4 - References:  300 random arrays (same length and minimum      %
%                         spacing) and a minimum-redundancy array from    %
%                         the literature. Where does the optimized array  %
%                         rank?                                           %
%                                                                         %
%              Every array is scored on the same independent check        %
%              scenarios (4000, not used by any optimization), with the   %
%              same criterion as the optimization:                        %
%                 mean(SINR) + mean(worst 10 % of the SINR)   [dB]        %
%              The SINR is the output SINR of LCMV (same model as the     %
%              FCNN steps: 8 elements, jammers 20 dB above the noise).    %
%                                                                         %
% Writes:      OUTPUT/ROBUSTNESS/ (summary, results, figure).             %
% Requires:    base MATLAB only (no toolbox). About 15 to 25 minutes.     %
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

clearvars;
close all;
clc;

%% .. INPUT PARAMETERS ..
% .. Arrays (positions in wavelengths) ..
NUM_ELEMENTS = 8;
ARRAY_LENGTH_WL = 7.0;
MIN_SPACING_WL = 0.5;
OPTIMIZED_WL = [0 0.5 1.66 2.22 3.93 5.12 6.23 7];   % Positions used in MAIN_FCNN_LCMV_NON_UNIFORM.m
HAND_PICKED_WL = [0 0.6 1.5 2.4 3.6 4.8 6.0 7.0];
UNIFORM_WL = (0:NUM_ELEMENTS-1) * 0.5;
MRA_UNITS = [0 1 4 10 16 18 21 23];                % 8-element minimum-redundancy array
MRA_UNIT_WL = 0.5;                                  % Its unit spacing [wavelengths]

% .. Signal scenario (same as the FCNN steps) ..
SIGNAL_POWER = 1.0;
NOISE_POWER = 1.0;
INT_POWER = 100;
DIAGONAL_LOADING = 1.0e-3;

% .. Scenarios (same as OPTIMIZE_ELEMENT_POSITIONS.m) ..
MAX_NUM_JAMMERS = 4;
THETA_MIN_DEG = -60;
THETA_MAX_DEG = 60;
MIN_SEPARATION_DEG = 4;
NUM_DESIGN_PER_K = 150;
NUM_CHECK_PER_K = 1000;
CHECK_SEED = 3;
CLOSE_GAP_DEG = 8;                                  % "Close": a pair of directions < 8 deg apart

% .. Criterion and optimizer (same as OPTIMIZE_ELEMENT_POSITIONS.m) ..
WORST_FRACTION = 0.10;
SINR_FLOOR_DB = -30;
MAX_FUN_EVALS = 1500;

% .. Test 1: restarts ..
DESIGN_SEEDS = [2 4 5];                             % 2 = the seed of the original run
NUM_RANDOM_STARTS = 10;                             % + hand-picked + uniform = 12 starts per seed

% .. Test 2: tolerance ..
POSITION_ERROR_STD_WL = [0.01 0.02 0.05 0.10];
NUM_ERROR_DRAWS = 50;
ERROR_SEED = 7;

% .. Test 3: length ..
LENGTHS_WL = [4 5 6 7 8 9 10 11.5];         % 11.5 = length of the minimum-redundancy array
NUM_LENGTH_RANDOM_STARTS = 2;                       % + hand-picked + uniform = 4 starts per length
LENGTH_DESIGN_SEED = 2;

% .. Test 4: references ..
NUM_RANDOM_ARRAYS = 300;
RANDOM_ARRAY_SEED = 11;

% .. Output ..
OUTPUT_FOLDER = fullfile('OUTPUT', 'ROBUSTNESS');

%% .. Common objects ..
SCENARIO_ARGS = {MAX_NUM_JAMMERS, THETA_MIN_DEG, THETA_MAX_DEG, MIN_SEPARATION_DEG};
SINR_ARGS = {SIGNAL_POWER, NOISE_POWER, INT_POWER, DIAGONAL_LOADING};
CRITERION_ARGS = {WORST_FRACTION, SINR_FLOOR_DB};
[CHECK.DES, CHECK.INT] = DRAW_SCENARIOS(NUM_CHECK_PER_K, SCENARIO_ARGS{:}, CHECK_SEED);
CHECK.K = sum(~isnan(CHECK.INT), 2);
CHECK.CLOSE = arrayfun(@(M) min(diff(sort([CHECK.DES(M), ...
    CHECK.INT(M, ~isnan(CHECK.INT(M, :)))]))), (1:numel(CHECK.DES)).') < CLOSE_GAP_DEG;
CHECK.MAX_K = MAX_NUM_JAMMERS;
SCORE = @(POSITIONS_WL) EVALUATE(POSITIONS_WL, CHECK, SINR_ARGS, CRITERION_ARGS);

MRA_WL = MRA_UNITS * MRA_UNIT_WL;
DIFFERENCES = abs(MRA_UNITS(:) - MRA_UNITS(:).');
if ~all(ismember(1:MRA_UNITS(end), DIFFERENCES(:)))
    error('MRA_UNITS is not a minimum-redundancy array (some lags are missing).');
end

REFERENCE_NAMES = {'Optimized (MAIN)', 'Hand-picked', 'Uniform 0.5 lambda', ...
    sprintf('Min. redundancy (%.1f lambda)', MRA_WL(end))};
REFERENCE_WL = {OPTIMIZED_WL, HAND_PICKED_WL, UNIFORM_WL, MRA_WL};
REFERENCE = cellfun(SCORE, REFERENCE_WL, 'UniformOutput', false);
REFERENCE = [REFERENCE{:}];
fprintf('Reference arrays scored on %d check scenarios.\n', numel(CHECK.DES));

%% .. Test 1: restarts and other design scenarios ..
fprintf('\nTest 1: %d design seeds x %d starts...\n', numel(DESIGN_SEEDS), NUM_RANDOM_STARTS + 2);
RESTART_WL = {};
RESTART_SEED = [];
RESTART_DESIGN = [];
for SEED = DESIGN_SEEDS
    [DESIGN_DES, DESIGN_INT] = DRAW_SCENARIOS(NUM_DESIGN_PER_K, SCENARIO_ARGS{:}, SEED);
    rng(100 + SEED);
    STARTS = [{POSITIONS_TO_Z(HAND_PICKED_WL, MIN_SPACING_WL), zeros(1, NUM_ELEMENTS - 1)}, ...
        arrayfun(@(~) randn(1, NUM_ELEMENTS - 1), 1:NUM_RANDOM_STARTS, 'UniformOutput', false)];
    for START_INDEX = 1:numel(STARTS)
        [POSITIONS_WL, DESIGN_VALUE] = OPTIMIZE_FROM(STARTS{START_INDEX}, ARRAY_LENGTH_WL, ...
            NUM_ELEMENTS, MIN_SPACING_WL, DESIGN_DES, DESIGN_INT, SINR_ARGS, CRITERION_ARGS, MAX_FUN_EVALS);
        RESTART_WL{end+1} = POSITIONS_WL; %#ok<SAGROW>
        RESTART_SEED(end+1) = SEED; %#ok<SAGROW>
        RESTART_DESIGN(end+1) = DESIGN_VALUE; %#ok<SAGROW>
    end
    fprintf('  design seed %d done\n', SEED);
end
RESTART = cellfun(SCORE, RESTART_WL, 'UniformOutput', false);
RESTART = [RESTART{:}];
[~, BEST_RESTART] = max([RESTART.CRITERION]);

%% .. Test 2: errors on the element positions ..
fprintf('\nTest 2: position errors...\n');
rng(ERROR_SEED);
TOLERANCE_NAMES = {'Optimized (MAIN)', 'Uniform 0.5 lambda'};
TOLERANCE_WL = {OPTIMIZED_WL, UNIFORM_WL};
TOLERANCE_MEAN = zeros(numel(TOLERANCE_WL), numel(POSITION_ERROR_STD_WL));
TOLERANCE_WORST = zeros(size(TOLERANCE_MEAN));
for ARRAY_INDEX = 1:numel(TOLERANCE_WL)
    NOMINAL = REFERENCE(strcmp(REFERENCE_NAMES, TOLERANCE_NAMES{ARRAY_INDEX})).CRITERION;
    for STD_INDEX = 1:numel(POSITION_ERROR_STD_WL)
        VALUES = zeros(NUM_ERROR_DRAWS, 1);
        for DRAW = 1:NUM_ERROR_DRAWS
            NOISY_WL = sort(TOLERANCE_WL{ARRAY_INDEX} + ...
                POSITION_ERROR_STD_WL(STD_INDEX) * randn(1, NUM_ELEMENTS));
            RESULT = SCORE(NOISY_WL);
            VALUES(DRAW) = RESULT.CRITERION;
        end
        TOLERANCE_MEAN(ARRAY_INDEX, STD_INDEX) = mean(VALUES) - NOMINAL;
        TOLERANCE_WORST(ARRAY_INDEX, STD_INDEX) = min(VALUES) - NOMINAL;
    end
end

%% .. Test 3: array length ..
fprintf('\nTest 3: array lengths %s lambda...\n', mat2str(LENGTHS_WL));
[DESIGN_DES, DESIGN_INT] = DRAW_SCENARIOS(NUM_DESIGN_PER_K, SCENARIO_ARGS{:}, LENGTH_DESIGN_SEED);
rng(200);
LENGTH_WL_BEST = cell(1, numel(LENGTHS_WL));
for LENGTH_INDEX = 1:numel(LENGTHS_WL)
    LENGTH_WL = LENGTHS_WL(LENGTH_INDEX);
    STARTS = [{POSITIONS_TO_Z(HAND_PICKED_WL * LENGTH_WL / HAND_PICKED_WL(end), MIN_SPACING_WL), ...
        zeros(1, NUM_ELEMENTS - 1)}, ...
        arrayfun(@(~) randn(1, NUM_ELEMENTS - 1), 1:NUM_LENGTH_RANDOM_STARTS, 'UniformOutput', false)];
    BEST_DESIGN = -Inf;
    for START_INDEX = 1:numel(STARTS)
        [POSITIONS_WL, DESIGN_VALUE] = OPTIMIZE_FROM(STARTS{START_INDEX}, LENGTH_WL, ...
            NUM_ELEMENTS, MIN_SPACING_WL, DESIGN_DES, DESIGN_INT, SINR_ARGS, CRITERION_ARGS, MAX_FUN_EVALS);
        if DESIGN_VALUE > BEST_DESIGN
            BEST_DESIGN = DESIGN_VALUE;
            LENGTH_WL_BEST{LENGTH_INDEX} = POSITIONS_WL;
        end
    end
    fprintf('  length %4.1f lambda done\n', LENGTH_WL);
end
LENGTH_RESULT = cellfun(SCORE, LENGTH_WL_BEST, 'UniformOutput', false);
LENGTH_RESULT = [LENGTH_RESULT{:}];

%% .. Test 4: random arrays ..
fprintf('\nTest 4: %d random arrays...\n', NUM_RANDOM_ARRAYS);
rng(RANDOM_ARRAY_SEED);
RANDOM_CRITERION = zeros(NUM_RANDOM_ARRAYS, 1);
for ARRAY_INDEX = 1:NUM_RANDOM_ARRAYS
    % Gaps uniformly distributed over all valid arrays (flat Dirichlet)
    Z = log(-log(rand(1, NUM_ELEMENTS - 1)));
    RESULT = SCORE(Z_TO_POSITIONS(Z, ARRAY_LENGTH_WL, NUM_ELEMENTS, MIN_SPACING_WL));
    RANDOM_CRITERION(ARRAY_INDEX) = RESULT.CRITERION;
end
RANK_PERCENT = @(VALUE) 100 * mean(RANDOM_CRITERION < VALUE);

%% .. Summary ..
LINES = {};
LINES{end+1} = '============ Step 3: robustness of the element positions ============';
LINES{end+1} = sprintf(['Score = mean(SINR) + mean(worst %d %% of SINR) on %d independent check ', ...
    'scenarios (higher is better).'], round(100 * WORST_FRACTION), numel(CHECK.DES));
LINES{end+1} = sprintf('"close": a pair of directions less than %g deg apart (%d scenarios).', ...
    CLOSE_GAP_DEG, sum(CHECK.CLOSE));
LINES{end+1} = '';
LINES{end+1} = 'Reference arrays';
LINES = [LINES, TABLE_LINES(REFERENCE_NAMES, REFERENCE_WL, REFERENCE)];

LINES{end+1} = '';
LINES{end+1} = sprintf('Test 1 - restarts: %d optimizations (%d design seeds x %d starts)', ...
    numel(RESTART), numel(DESIGN_SEEDS), NUM_RANDOM_STARTS + 2);
SCORES = [RESTART.CRITERION];
LINES{end+1} = sprintf('  score of the %d results: min %.2f, median %.2f, max %.2f dB', ...
    numel(SCORES), min(SCORES), median(SCORES), max(SCORES));
LINES{end+1} = sprintf('  optimized array of MAIN: %.2f dB (better than %d of the %d results)', ...
    REFERENCE(1).CRITERION, sum(SCORES < REFERENCE(1).CRITERION), numel(SCORES));
LINES{end+1} = sprintf('  best result: %.2f dB, positions %s (design seed %d)', ...
    SCORES(BEST_RESTART), mat2str(RESTART_WL{BEST_RESTART}, 3), RESTART_SEED(BEST_RESTART));
for SEED = DESIGN_SEEDS
    [~, BEST] = max(RESTART_DESIGN .* (RESTART_SEED == SEED) - 1e9 * (RESTART_SEED ~= SEED));
    LINES{end+1} = sprintf('  seed %d best on its design set: %s -> score %.2f dB', ...
        SEED, mat2str(RESTART_WL{BEST}, 3), RESTART(BEST).CRITERION); %#ok<SAGROW>
end

LINES{end+1} = '';
LINES{end+1} = sprintf('Test 2 - position errors: change of the score [dB], %d draws per error level', ...
    NUM_ERROR_DRAWS);
LINES{end+1} = sprintf('  %-20s | %s', 'error std [lambda]', ...
    strjoin(arrayfun(@(S) sprintf('%13.2f', S), POSITION_ERROR_STD_WL, 'UniformOutput', false), ' '));
for ARRAY_INDEX = 1:numel(TOLERANCE_NAMES)
    CELLS = arrayfun(@(I) sprintf('%5.2f (%5.2f)', TOLERANCE_MEAN(ARRAY_INDEX, I), ...
        TOLERANCE_WORST(ARRAY_INDEX, I)), 1:numel(POSITION_ERROR_STD_WL), 'UniformOutput', false);
    LINES{end+1} = sprintf('  %-20s | %s', TOLERANCE_NAMES{ARRAY_INDEX}, strjoin(CELLS, ' ')); %#ok<SAGROW>
end
LINES{end+1} = '  (mean change, worst change in brackets)';

LINES{end+1} = '';
LINES{end+1} = sprintf('Test 3 - array length (best of %d starts per length, design seed %d)', ...
    NUM_LENGTH_RANDOM_STARTS + 2, LENGTH_DESIGN_SEED);
LENGTH_NAMES = arrayfun(@(L) sprintf('Length %4.1f lambda', L), LENGTHS_WL, 'UniformOutput', false);
LINES = [LINES, TABLE_LINES([{'Uniform 0.5 lambda'}, LENGTH_NAMES], ...
    [{UNIFORM_WL}, LENGTH_WL_BEST], [REFERENCE(3), LENGTH_RESULT])];

LINES{end+1} = '';
LINES{end+1} = sprintf('Test 4 - %d random arrays (length %.1f lambda, spacing >= %.1f lambda)', ...
    NUM_RANDOM_ARRAYS, ARRAY_LENGTH_WL, MIN_SPACING_WL);
LINES{end+1} = sprintf('  score of the random arrays: min %.2f, median %.2f, max %.2f dB', ...
    min(RANDOM_CRITERION), median(RANDOM_CRITERION), max(RANDOM_CRITERION));
for REFERENCE_INDEX = 1:numel(REFERENCE_NAMES)
    LINES{end+1} = sprintf('  %-30s score %6.2f dB, better than %5.1f %% of the random arrays', ...
        REFERENCE_NAMES{REFERENCE_INDEX}, REFERENCE(REFERENCE_INDEX).CRITERION, ...
        RANK_PERCENT(REFERENCE(REFERENCE_INDEX).CRITERION)); %#ok<SAGROW>
end
LINES{end+1} = '======================================================================';
fprintf('\n%s\n', strjoin(LINES, newline));

%% .. Write the results ..
if ~exist(OUTPUT_FOLDER, 'dir')
    mkdir(OUTPUT_FOLDER);
end
FILE_ID = fopen(fullfile(OUTPUT_FOLDER, 'ROBUSTNESS_SUMMARY.txt'), 'w');
fprintf(FILE_ID, '%s\n', LINES{:});
fclose(FILE_ID);
save(fullfile(OUTPUT_FOLDER, 'ROBUSTNESS.mat'), 'REFERENCE_NAMES', 'REFERENCE_WL', 'REFERENCE', ...
    'RESTART_WL', 'RESTART_SEED', 'RESTART_DESIGN', 'RESTART', 'POSITION_ERROR_STD_WL', ...
    'TOLERANCE_NAMES', 'TOLERANCE_MEAN', 'TOLERANCE_WORST', 'LENGTHS_WL', 'LENGTH_WL_BEST', ...
    'LENGTH_RESULT', 'RANDOM_CRITERION');

FIGURE_HANDLE = figure('Color', 'w', 'Position', [80 80 1250 820], 'Name', 'Robustness');
REFERENCE_COLORS = [0.03 0.57 0.70; 0.55 0.36 0.80; 0.31 0.27 0.90; 0.90 0.49 0.13];

subplot(2, 2, 1);
for SEED_INDEX = 1:numel(DESIGN_SEEDS)
    SELECT = RESTART_SEED == DESIGN_SEEDS(SEED_INDEX);
    plot(SEED_INDEX + 0.08 * randn(1, sum(SELECT)), SCORES(SELECT), 'o', ...
        'Color', [0.4 0.4 0.4], 'MarkerFaceColor', [0.75 0.75 0.75]);
    hold on;
end
yline(REFERENCE(1).CRITERION, '-', 'Optimized (MAIN)', 'Color', REFERENCE_COLORS(1, :), 'LineWidth', 1.5);
yline(REFERENCE(2).CRITERION, '--', 'Hand-picked', 'Color', REFERENCE_COLORS(2, :), 'LineWidth', 1.2);
xticks(1:numel(DESIGN_SEEDS));
xticklabels(arrayfun(@(S) sprintf('design seed %d', S), DESIGN_SEEDS, 'UniformOutput', false));
xlim([0.5, numel(DESIGN_SEEDS) + 0.5]);
grid on;
ylabel('Score on check scenarios [dB]');
title('Test 1 - every restart of the optimization');

subplot(2, 2, 2);
for ARRAY_INDEX = 1:numel(TOLERANCE_NAMES)
    plot(POSITION_ERROR_STD_WL, TOLERANCE_MEAN(ARRAY_INDEX, :), '-o', 'LineWidth', 1.5, ...
        'Color', REFERENCE_COLORS(2 * ARRAY_INDEX - 1, :));
    hold on;
    plot(POSITION_ERROR_STD_WL, TOLERANCE_WORST(ARRAY_INDEX, :), ':s', 'LineWidth', 1.2, ...
        'Color', REFERENCE_COLORS(2 * ARRAY_INDEX - 1, :));
end
grid on;
xlabel('Position error std [\lambda]');
ylabel('Change of the score [dB]');
title('Test 2 - errors on the element positions');
legend({'Optimized, mean', 'Optimized, worst', 'Uniform, mean', 'Uniform, worst'}, 'Location', 'southwest');

subplot(2, 2, 3);
ALL_LENGTHS = [UNIFORM_WL(end), LENGTHS_WL];
ALL_RESULTS = [REFERENCE(3), LENGTH_RESULT];
plot(ALL_LENGTHS, [ALL_RESULTS.MEDIAN_CLOSE], '-o', 'LineWidth', 1.5);
hold on;
plot(ALL_LENGTHS, [ALL_RESULTS.LOW_CLOSE], '-s', 'LineWidth', 1.5);
plot(ALL_LENGTHS, [ALL_RESULTS.MEDIAN_SEPARATED], '-^', 'LineWidth', 1.5);
xline(ARRAY_LENGTH_WL, '--', 'MAIN', 'Color', [0.4 0.4 0.4]);
grid on;
xlabel('Array length [\lambda] (3.5 = uniform \lambda/2)');
ylabel('SINR [dB]');
title('Test 3 - optimized array for each length');
legend({'close: median', 'close: 5th percentile', 'separated: median'}, 'Location', 'southeast');

subplot(2, 2, 4);
histogram(RANDOM_CRITERION, 30, 'FaceColor', [0.8 0.8 0.8], 'EdgeColor', [0.5 0.5 0.5]);
hold on;
for REFERENCE_INDEX = 1:numel(REFERENCE_NAMES)
    xline(REFERENCE(REFERENCE_INDEX).CRITERION, '-', REFERENCE_NAMES{REFERENCE_INDEX}, ...
        'Color', REFERENCE_COLORS(REFERENCE_INDEX, :), 'LineWidth', 1.5, ...
        'LabelVerticalAlignment', 'middle');
end
grid on;
xlabel('Score on check scenarios [dB]');
ylabel('Number of random arrays');
title(sprintf('Test 4 - %d random arrays of length %.0f\\lambda', NUM_RANDOM_ARRAYS, ARRAY_LENGTH_WL));
exportgraphics(FIGURE_HANDLE, fullfile(OUTPUT_FOLDER, 'FIG_ROBUSTNESS.png'), 'Resolution', 150);
fprintf('Outputs written to the folder: %s\n', OUTPUT_FOLDER);

%% .. Local functions ..
function [POSITIONS_WL, DESIGN_VALUE] = OPTIMIZE_FROM(Z0, LENGTH_WL, NUM_ELEMENTS, ...
    MIN_SPACING_WL, DESIGN_DES, DESIGN_INT, SINR_ARGS, CRITERION_ARGS, MAX_FUN_EVALS)
% Same optimization as OPTIMIZE_ELEMENT_POSITIONS.m, for any array length.
COST = @(Z) -CRITERION(SCENARIO_SINR_DB(Z_TO_POSITIONS(Z, LENGTH_WL, NUM_ELEMENTS, ...
    MIN_SPACING_WL), DESIGN_DES, DESIGN_INT, SINR_ARGS{:}), CRITERION_ARGS{:});
OPTIONS = optimset('MaxFunEvals', MAX_FUN_EVALS, 'MaxIter', MAX_FUN_EVALS, 'Display', 'off');
[Z, FINAL_COST] = fminsearch(COST, Z0, OPTIONS);
POSITIONS_WL = round(Z_TO_POSITIONS(Z, LENGTH_WL, NUM_ELEMENTS, MIN_SPACING_WL), 2);
DESIGN_VALUE = -FINAL_COST;
end

function POSITIONS_WL = Z_TO_POSITIONS(Z, LENGTH_WL, NUM_ELEMENTS, MIN_SPACING_WL)
% gap = MIN_SPACING + (spare length) x softmax(z): always a valid array.
SPARE_LENGTH_WL = LENGTH_WL - (NUM_ELEMENTS - 1) * MIN_SPACING_WL;
if SPARE_LENGTH_WL <= 0
    error('Length %.2f lambda is too short for %d elements.', LENGTH_WL, NUM_ELEMENTS);
end
WEIGHTS = exp(Z(:).' - max(Z));
POSITIONS_WL = [0, cumsum(MIN_SPACING_WL + SPARE_LENGTH_WL * WEIGHTS / sum(WEIGHTS))];
end

function Z = POSITIONS_TO_Z(POSITIONS_WL, MIN_SPACING_WL)
Z = log(max(diff(POSITIONS_WL) - MIN_SPACING_WL, 1e-3));
end

function RESULT = EVALUATE(POSITIONS_WL, CHECK, SINR_ARGS, CRITERION_ARGS)
% Score and SINR statistics of one array on the check scenarios.
SINR_DB = SCENARIO_SINR_DB(POSITIONS_WL, CHECK.DES, CHECK.INT, SINR_ARGS{:});
RESULT.CRITERION = CRITERION(SINR_DB, CRITERION_ARGS{:});
RESULT.MEDIAN_K = arrayfun(@(K) median(SINR_DB(CHECK.K == K)), 1:CHECK.MAX_K);
RESULT.MEDIAN_SEPARATED = median(SINR_DB(~CHECK.CLOSE));
RESULT.MEDIAN_CLOSE = median(SINR_DB(CHECK.CLOSE));
RESULT.LOW_CLOSE = PERCENTILE_LOW(SINR_DB(CHECK.CLOSE), 5);
RESULT.LOW_K_MAX = PERCENTILE_LOW(SINR_DB(CHECK.K == CHECK.MAX_K), 5);
end

function LINES = TABLE_LINES(NAMES, POSITIONS, RESULTS)
% Table: score, median SINR per K, close / separated statistics, positions.
LINES = {sprintf('  %-30s | %6s | %5s %5s %5s %5s | %6s %6s %6s | %s', 'array', 'score', ...
    'K=1', 'K=2', 'K=3', 'K=4', 'sep.', 'close', 'cl.5%', 'positions [lambda]')};
for INDEX = 1:numel(NAMES)
    R = RESULTS(INDEX);
    LINES{end+1} = sprintf('  %-30s | %6.2f | %5.2f %5.2f %5.2f %5.2f | %6.2f %6.2f %6.2f | %s', ...
        NAMES{INDEX}, R.CRITERION, R.MEDIAN_K, R.MEDIAN_SEPARATED, R.MEDIAN_CLOSE, R.LOW_CLOSE, ...
        mat2str(POSITIONS{INDEX}, 3)); %#ok<AGROW>
end
LINES{end+1} = '  (K=1..4 and sep.: median SINR [dB]; close: median SINR; cl.5%: 5th percentile in close scenarios)';
end

function [THETA_DES, THETA_INT] = DRAW_SCENARIOS(NUM_PER_K, MAX_NUM_JAMMERS, ...
    THETA_MIN, THETA_MAX, MIN_SEPARATION, SEED)
% Same scenarios as OPTIMIZE_ELEMENT_POSITIONS.m. Absent jammers are NaN.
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

function SINR_DB = SCENARIO_SINR_DB(POSITIONS_WL, THETA_DES, THETA_INT, ...
    SIGNAL_POWER, NOISE_POWER, INT_POWER, DIAGONAL_LOADING)
% LCMV output SINR of every scenario (same as OPTIMIZE_ELEMENT_POSITIONS.m).
X = POSITIONS_WL(:);
NUM_ELEMENTS = numel(X);
IDENTITY = eye(NUM_ELEMENTS);
SINR_DB = zeros(numel(THETA_DES), 1);
WARNING_STATE = warning('off', 'all');
RESTORE = onCleanup(@() warning(WARNING_STATE));
for M = 1:numel(THETA_DES)
    JAMMERS = THETA_INT(M, ~isnan(THETA_INT(M, :)));
    STEER_DES = exp(1i*2*pi*X * sind(THETA_DES(M)));
    STEER_INT = exp(1i*2*pi*X * sind(JAMMERS));
    COVARIANCE = NOISE_POWER * IDENTITY + INT_POWER * (STEER_INT * STEER_INT');
    LOADED = COVARIANCE + DIAGONAL_LOADING * real(trace(COVARIANCE)) / NUM_ELEMENTS * IDENTITY;
    CONSTRAINTS = [STEER_DES, STEER_INT];
    R_INVERSE_C = LOADED \ CONSTRAINTS;
    WEIGHTS = R_INVERSE_C * ((CONSTRAINTS' * R_INVERSE_C) \ [1; zeros(numel(JAMMERS), 1)]);
    SINR_DB(M) = 10*log10(SIGNAL_POWER / real(WEIGHTS' * COVARIANCE * WEIGHTS));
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
