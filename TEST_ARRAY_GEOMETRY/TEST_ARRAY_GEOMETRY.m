%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%                                                                         %
%   *** Can a different element spacing help with close jammers? ***     %
%                                                                         %
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% Description: when a jammer is only a few degrees from the user, it lies %
%              inside the main lobe of the 8-element lambda/2 array, and  %
%              LCMV moves the beam away from the user to null it. This    %
%              script compares, with LCMV only (no network), the current  %
%              array with longer arrays of the same 8 elements:           %
%              - uniform lambda/2 (current array);                        %
%              - uniform lambda (twice as long, grating lobes);           %
%              - non-uniform, same length as the lambda array.            %
%                                                                         %
% Test 1:      one jammer at a fixed separation from the user, for       %
%              separations of 2 to 20 deg (random user directions).       %
% Test 2:      random scenarios with 1 to 4 jammers, all directions at    %
%              least MIN_SEPARATION_DEG apart.                            %
%                                                                         %
% Metrics:     output SINR (the best possible value, without jammers, is  %
%              10 log10(N) = 9.0 dB) and the level of the pattern toward  %
%              the user relative to its peak (0 dB: the user is on the    %
%              peak of the beam).                                         %
%                                                                         %
% Writes:      OUTPUT/ (figures)                                          %
% Requires:    base MATLAB only (no toolbox).                             %
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

clearvars;
close all;
clc;

%% .. INPUT PARAMETERS ..
% .. Fixed scenario (same values as the FCNN steps) ..
FREQUENCY_HZ = 3.0e9;
PHI_DEG = 0;
SIGNAL_POWER = 1.0;
NOISE_POWER = 1.0;
INT_POWER = 100;                    % Each jammer 20 dB above noise
DIAGONAL_LOADING = 1.0e-3;
THETA_MIN_DEG = -60;
THETA_MAX_DEG = 60;

% .. Array geometries: element positions in wavelengths (8 elements) ..
GEOMETRY_NAMES = {'Uniform 0.5\lambda (current)', 'Uniform 1.0\lambda', ...
    'Non-uniform (same length)'};
GEOMETRY_POSITIONS_WL = { ...
    (0:7) * 0.5, ...
    (0:7) * 1.0, ...
    [0 0.6 1.5 2.4 3.6 4.8 6.0 7.0]};
GEOMETRY_COLORS = [0 0.447 0.741; 0.850 0.325 0.098; 0.466 0.674 0.188];

% .. Test 1: one jammer, sweep of the user-jammer separation ..
SEPARATIONS_DEG = 2:1:20;
NUM_TRIALS_PER_SEPARATION = 300;

% .. Test 2: random scenarios with 1 to 4 jammers ..
MAX_NUM_JAMMERS = 4;
NUM_SCENARIOS_PER_K = 500;
MIN_SEPARATION_DEG = 3;             % Step 2 dataset uses 8 deg

% .. Example pattern ..
EXAMPLE_THETA_DES_DEG = 10;
EXAMPLE_THETA_INT_DEG = 15;

% .. Others ..
USER_ON_PEAK_DB = -1;               % "User on the beam": within 1 dB of the peak
NUM_SAMPLE_THETA = 1801;            % Pattern grid over [-90, 90] deg
RANDOM_SEED = 1;
OUTPUT_FOLDER = 'OUTPUT';

%% .. Prepare the geometries ..
LIGHT_SPEED = 299792458;
WAVELENGTH_M = LIGHT_SPEED / FREQUENCY_HZ;
NUM_GEOMETRIES = numel(GEOMETRY_NAMES);
THETA_GRID_DEG = linspace(-90, 90, NUM_SAMPLE_THETA);
X_POSITIONS_M = cell(1, NUM_GEOMETRIES);
Y_POSITIONS_M = cell(1, NUM_GEOMETRIES);
GRID_STEERING = cell(1, NUM_GEOMETRIES);
for GEOMETRY_INDEX = 1:NUM_GEOMETRIES
    POSITIONS_WL = GEOMETRY_POSITIONS_WL{GEOMETRY_INDEX};
    X_POSITIONS_M{GEOMETRY_INDEX} = (POSITIONS_WL - mean(POSITIONS_WL)) * WAVELENGTH_M;
    Y_POSITIONS_M{GEOMETRY_INDEX} = zeros(size(POSITIONS_WL));
    GRID_STEERING{GEOMETRY_INDEX} = COMPUTE_LCMV_STEERING_VECTOR( ...
        X_POSITIONS_M{GEOMETRY_INDEX}, Y_POSITIONS_M{GEOMETRY_INDEX}, ...
        FREQUENCY_HZ, THETA_GRID_DEG, PHI_DEG);
end
NUM_ELEMENTS = numel(GEOMETRY_POSITIONS_WL{1});
IDEAL_SINR_DB = 10*log10(NUM_ELEMENTS * SIGNAL_POWER / NOISE_POWER);

% .. One LCMV solution and its two metrics ..
SOLVE = @(GEOMETRY_INDEX, THETA_DES, THETA_INT) EVALUATE_LCMV_SCENARIO( ...
    X_POSITIONS_M{GEOMETRY_INDEX}, Y_POSITIONS_M{GEOMETRY_INDEX}, ...
    GRID_STEERING{GEOMETRY_INDEX}, FREQUENCY_HZ, PHI_DEG, SIGNAL_POWER, ...
    NOISE_POWER, INT_POWER, DIAGONAL_LOADING, THETA_DES, THETA_INT);

%% .. Test 1: one jammer, separation sweep ..
rng(RANDOM_SEED);
NUM_SEPARATIONS = numel(SEPARATIONS_DEG);
SWEEP_SINR_DB = zeros(NUM_SEPARATIONS, NUM_GEOMETRIES);
SWEEP_USER_DB = zeros(NUM_SEPARATIONS, NUM_GEOMETRIES);
for SEPARATION_INDEX = 1:NUM_SEPARATIONS
    SEPARATION = SEPARATIONS_DEG(SEPARATION_INDEX);
    THETA_DES = THETA_MIN_DEG + (THETA_MAX_DEG - THETA_MIN_DEG) * rand(NUM_TRIALS_PER_SEPARATION, 1);
    SIDE = sign(rand(NUM_TRIALS_PER_SEPARATION, 1) - 0.5);
    THETA_INT = THETA_DES + SIDE * SEPARATION;
    OUTSIDE = THETA_INT < THETA_MIN_DEG | THETA_INT > THETA_MAX_DEG;
    THETA_INT(OUTSIDE) = THETA_DES(OUTSIDE) - SIDE(OUTSIDE) * SEPARATION;
    for GEOMETRY_INDEX = 1:NUM_GEOMETRIES
        SINR_DB = zeros(NUM_TRIALS_PER_SEPARATION, 1);
        USER_DB = zeros(NUM_TRIALS_PER_SEPARATION, 1);
        for TRIAL_INDEX = 1:NUM_TRIALS_PER_SEPARATION
            [SINR_DB(TRIAL_INDEX), USER_DB(TRIAL_INDEX)] = SOLVE(GEOMETRY_INDEX, ...
                THETA_DES(TRIAL_INDEX), THETA_INT(TRIAL_INDEX));
        end
        SWEEP_SINR_DB(SEPARATION_INDEX, GEOMETRY_INDEX) = median(SINR_DB);
        SWEEP_USER_DB(SEPARATION_INDEX, GEOMETRY_INDEX) = median(USER_DB);
    end
end

%% .. Test 2: random scenarios with 1 to 4 jammers ..
rng(RANDOM_SEED);
RANDOM_SINR_DB = zeros(MAX_NUM_JAMMERS, NUM_SCENARIOS_PER_K, NUM_GEOMETRIES);
RANDOM_USER_DB = zeros(MAX_NUM_JAMMERS, NUM_SCENARIOS_PER_K, NUM_GEOMETRIES);
for NUM_JAM = 1:MAX_NUM_JAMMERS
    for SCENARIO_INDEX = 1:NUM_SCENARIOS_PER_K
        DIRECTIONS = DRAW_SEPARATED_DIRECTIONS(NUM_JAM + 1, THETA_MIN_DEG, ...
            THETA_MAX_DEG, MIN_SEPARATION_DEG);
        for GEOMETRY_INDEX = 1:NUM_GEOMETRIES
            [RANDOM_SINR_DB(NUM_JAM, SCENARIO_INDEX, GEOMETRY_INDEX), ...
                RANDOM_USER_DB(NUM_JAM, SCENARIO_INDEX, GEOMETRY_INDEX)] = ...
                SOLVE(GEOMETRY_INDEX, DIRECTIONS(1), DIRECTIONS(2:end));
        end
    end
end

%% .. Display the results ..
fprintf('\n=========== Array geometry test (LCMV, %d elements) ===========\n', NUM_ELEMENTS);
fprintf('Best possible SINR (no jammer): %.2f dB\n\n', IDEAL_SINR_DB);
fprintf('Geometries (positions in wavelengths):\n');
for GEOMETRY_INDEX = 1:NUM_GEOMETRIES
    fprintf('  %-30s length %.1f lambda, positions %s\n', ...
        strrep(GEOMETRY_NAMES{GEOMETRY_INDEX}, '\lambda', ' lambda'), ...
        range(GEOMETRY_POSITIONS_WL{GEOMETRY_INDEX}), ...
        mat2str(GEOMETRY_POSITIONS_WL{GEOMETRY_INDEX}));
end

fprintf('\n-- Test 1: one jammer at a fixed separation (%d random users each) --\n', ...
    NUM_TRIALS_PER_SEPARATION);
fprintf('Median SINR [dB] | median level toward the user vs. peak [dB]\n');
fprintf('%10s', 'sep [deg]');
for GEOMETRY_INDEX = 1:NUM_GEOMETRIES
    fprintf(' | %22s', sprintf('geometry %d', GEOMETRY_INDEX));
end
fprintf('\n');
for SEPARATION_INDEX = 1:NUM_SEPARATIONS
    fprintf('%10d', SEPARATIONS_DEG(SEPARATION_INDEX));
    for GEOMETRY_INDEX = 1:NUM_GEOMETRIES
        fprintf(' | %8.2f    %8.2f  ', SWEEP_SINR_DB(SEPARATION_INDEX, GEOMETRY_INDEX), ...
            SWEEP_USER_DB(SEPARATION_INDEX, GEOMETRY_INDEX));
    end
    fprintf('\n');
end

fprintf('\n-- Test 2: random scenarios, directions >= %g deg apart (%d per K) --\n', ...
    MIN_SEPARATION_DEG, NUM_SCENARIOS_PER_K);
fprintf('Median SINR [dB] | 5th percentile SINR [dB] | user within %g dB of the peak [%%]\n', ...
    -USER_ON_PEAK_DB);
for GEOMETRY_INDEX = 1:NUM_GEOMETRIES
    fprintf('%s\n', strrep(GEOMETRY_NAMES{GEOMETRY_INDEX}, '\lambda', ' lambda'));
    for NUM_JAM = 1:MAX_NUM_JAMMERS
        SINR_DB = squeeze(RANDOM_SINR_DB(NUM_JAM, :, GEOMETRY_INDEX));
        USER_DB = squeeze(RANDOM_USER_DB(NUM_JAM, :, GEOMETRY_INDEX));
        fprintf('  K = %d: %6.2f | %7.2f | %6.1f %%\n', NUM_JAM, median(SINR_DB), ...
            PERCENTILE_LOW(SINR_DB, 5), 100*mean(USER_DB >= USER_ON_PEAK_DB));
    end
end
fprintf('================================================================\n');

%% .. Figures ..
if ~exist(OUTPUT_FOLDER, 'dir')
    mkdir(OUTPUT_FOLDER);
end

FIGURE_SWEEP = figure('Color', 'w', 'Position', [100 100 1100 420], 'Name', 'Separation sweep');
subplot(1, 2, 1);
for GEOMETRY_INDEX = 1:NUM_GEOMETRIES
    plot(SEPARATIONS_DEG, SWEEP_SINR_DB(:, GEOMETRY_INDEX), '-o', 'LineWidth', 1.5, ...
        'Color', GEOMETRY_COLORS(GEOMETRY_INDEX, :));
    hold on;
end
yline(IDEAL_SINR_DB, ':k', 'no jammer', 'LabelHorizontalAlignment', 'left');
grid on;
xlabel('User-jammer separation [deg]');
ylabel('Median output SINR [dB]');
title('Output SINR, one jammer');
legend(GEOMETRY_NAMES, 'Location', 'southeast');
subplot(1, 2, 2);
for GEOMETRY_INDEX = 1:NUM_GEOMETRIES
    plot(SEPARATIONS_DEG, SWEEP_USER_DB(:, GEOMETRY_INDEX), '-o', 'LineWidth', 1.5, ...
        'Color', GEOMETRY_COLORS(GEOMETRY_INDEX, :));
    hold on;
end
grid on;
xlabel('User-jammer separation [deg]');
ylabel('Median level toward the user vs. peak [dB]');
title('Is the beam still on the user?');
legend(GEOMETRY_NAMES, 'Location', 'southeast');
exportgraphics(FIGURE_SWEEP, fullfile(OUTPUT_FOLDER, 'FIG_SEPARATION_SWEEP.png'), 'Resolution', 150);

FIGURE_EXAMPLE = figure('Color', 'w', 'Position', [100 100 1100 420], 'Name', 'Example');
for GEOMETRY_INDEX = 1:NUM_GEOMETRIES
    [~, ~, PATTERN_DB] = EVALUATE_LCMV_SCENARIO(X_POSITIONS_M{GEOMETRY_INDEX}, ...
        Y_POSITIONS_M{GEOMETRY_INDEX}, GRID_STEERING{GEOMETRY_INDEX}, FREQUENCY_HZ, ...
        PHI_DEG, SIGNAL_POWER, NOISE_POWER, INT_POWER, DIAGONAL_LOADING, ...
        EXAMPLE_THETA_DES_DEG, EXAMPLE_THETA_INT_DEG);
    plot(THETA_GRID_DEG, PATTERN_DB, 'LineWidth', 1.5, 'Color', GEOMETRY_COLORS(GEOMETRY_INDEX, :));
    hold on;
end
xline(EXAMPLE_THETA_DES_DEG, '--g', 'user', 'LineWidth', 1.2);
xline(EXAMPLE_THETA_INT_DEG, '--r', 'jammer', 'LineWidth', 1.2);
grid on;
xlim([-90 90]);
ylim([-60 2]);
xlabel('\theta [deg]');
ylabel('Pattern normalized to its peak [dB]');
title(sprintf('LCMV pattern, user at %g deg, jammer at %g deg', ...
    EXAMPLE_THETA_DES_DEG, EXAMPLE_THETA_INT_DEG));
legend(GEOMETRY_NAMES, 'Location', 'southwest');
exportgraphics(FIGURE_EXAMPLE, fullfile(OUTPUT_FOLDER, 'FIG_EXAMPLE_PATTERN.png'), 'Resolution', 150);
fprintf('Figures written to the folder: %s\n', OUTPUT_FOLDER);

%% .. Local functions ..
function [SINR_DB, USER_VS_PEAK_DB, PATTERN_DB] = EVALUATE_LCMV_SCENARIO( ...
    X_POSITIONS_M, Y_POSITIONS_M, GRID_STEERING, FREQUENCY_HZ, PHI_DEG, ...
    SIGNAL_POWER, NOISE_POWER, INT_POWER, DIAGONAL_LOADING, THETA_DES, THETA_INT)
% LCMV weights for one scenario, output SINR (covariance without loading)
% and level of the pattern toward the user relative to its peak.
NUM_JAM = numel(THETA_INT);
PHI_INT = PHI_DEG * ones(1, NUM_JAM);
COVARIANCE = COMPUTE_LCMV_COVARIANCE(X_POSITIONS_M, Y_POSITIONS_M, FREQUENCY_HZ, ...
    NOISE_POWER, THETA_INT, PHI_INT, INT_POWER * ones(1, NUM_JAM), DIAGONAL_LOADING);
try
    WEIGHTS = COMPUTE_LCMV_WEIGHTS(X_POSITIONS_M, Y_POSITIONS_M, FREQUENCY_HZ, ...
        THETA_DES, PHI_DEG, THETA_INT, PHI_INT, COVARIANCE);
catch
    % Constraints dependent (a jammer on a grating lobe of the user): no solution
    SINR_DB = -Inf;
    USER_VS_PEAK_DB = -Inf;
    PATTERN_DB = nan(1, size(GRID_STEERING, 2));
    return;
end
COVARIANCE_NO_LOADING = COMPUTE_LCMV_COVARIANCE(X_POSITIONS_M, Y_POSITIONS_M, ...
    FREQUENCY_HZ, NOISE_POWER, THETA_INT, PHI_INT, INT_POWER * ones(1, NUM_JAM), 0);
SINR_DB = 10*log10(SIGNAL_POWER / real(WEIGHTS' * COVARIANCE_NO_LOADING * WEIGHTS));
RESPONSE = abs(WEIGHTS' * GRID_STEERING);
USER_VS_PEAK_DB = -20*log10(max(RESPONSE));     % response toward the user is 1
PATTERN_DB = 20*log10(max(RESPONSE, 1e-12) / max(RESPONSE));
end

function DIRECTIONS = DRAW_SEPARATED_DIRECTIONS(NUM_DIRECTIONS, THETA_MIN, THETA_MAX, MIN_SEPARATION)
% Random directions, all at least MIN_SEPARATION apart (first one: the user).
while true
    DIRECTIONS = THETA_MIN + (THETA_MAX - THETA_MIN) * rand(1, NUM_DIRECTIONS);
    if NUM_DIRECTIONS == 1 || min(diff(sort(DIRECTIONS))) >= MIN_SEPARATION
        return;
    end
end
end

function VALUE = PERCENTILE_LOW(DATA, PERCENT)
% Percentile without the Statistics Toolbox (nearest rank).
SORTED = sort(DATA(:));
VALUE = SORTED(max(1, ceil(PERCENT / 100 * numel(SORTED))));
end
