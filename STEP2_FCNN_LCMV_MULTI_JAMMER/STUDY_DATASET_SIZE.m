%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%                                                                         %
%   *** Step 2 - How many training scenarios does the FCNN need? ***      %
%                                                                         %
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% Description: the same network (same architecture, loss and training   %
%              settings as MAIN_FCNN_LCMV_MULTI_JAMMER) is trained on     %
%              training sets of increasing size, and every network is    %
%              evaluated on the SAME test set. The result is the          %
%              performance versus the number of training scenarios, and   %
%              the smallest size that gives (almost) the best results.    %
%                                                                         %
% Protocol:    - dataset and split identical to MAIN (same seed);         %
%              - nested training subsets: each smaller set is contained   %
%                in the larger ones; the validation set shrinks with the  %
%                same train/valid ratio (it is data too); the test set is %
%                fixed;                                                   %
%              - same number of gradient updates for every size: smaller  %
%                sets are trained for more epochs (up to a cap), so a     %
%                small set is not penalised by a shorter training;        %
%              - the full-size network can be taken from the MAIN run     %
%                (OUTPUT/FCNN_RESULTS.mat) instead of being retrained.    %
%                                                                         %
% Writes:      OUTPUT/DATASET_SIZE_STUDY/ (summary, table, MAT, figure)   %
% Requires:    base MATLAB only (no toolbox).                             %
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

clearvars;
close all;
clc;

%% .. INPUT PARAMETERS ..
% .. Fixed scenario and full dataset (same values as MAIN_FCNN_LCMV_MULTI_JAMMER) ..
NUM_ELEMENT_X = 8;
NUM_ELEMENT_Y = 1;
ELEMENT_SPACING_X = 0.5;
ELEMENT_SPACING_Y = 0.5;
FREQUENCY_HZ = 3.0e9;
PHI_DEG = 0;
SIGNAL_POWER = 1.0;
NOISE_POWER = 1.0;
INT_POWER = 100;
DIAGONAL_LOADING = 1.0e-3;
MAX_NUM_JAMMERS = 4;
NUM_SCENARIOS_PER_K = 30000;
THETA_MIN_DEG = -60;
THETA_MAX_DEG = 60;
MIN_SEPARATION_DEG = 8;
TRAIN_FRACTION = 0.80;
VALID_FRACTION = 0.10;
RANDOM_SEED = 1;

% .. Network and training (same values as MAIN, network FCNN-PHYSICS) ..
HIDDEN_LAYER_SIZES = [512 512 512 512];
ACTIVATION = 'silu';
LEARNING_RATE = 1.0e-3;
FINAL_LEARNING_RATE = 1.0e-5;
WEIGHT_DECAY = 1.0e-4;
BATCH_SIZE = 256;
MAX_EPOCHS = 200;                   % Epochs for the full training set (= MAIN)
VALIDATION_PATIENCE = 20;           % Patience for the full training set
PHYSICS_WEIGHT = 1;                 % FCNN-PHYSICS
MAIN_MODEL_INDEX = 2;               % Its index in the MAIN results

% .. Training-set sizes studied (scenarios per number of jammers K) ..
TRAIN_SIZES_PER_K = [750 1500 3000 6000 12000 24000];   % 24000 = full set
MAX_EPOCHS_CAP = 400;               % Upper limit of the epochs of small sets
PATIENCE_CAP = 60;                  % Upper limit of their patience
REUSE_MAIN_MODEL = true;            % Full size: take the network of the MAIN run

% .. Criteria ..
GAIN_TOLERANCE_DB = 0.5;
NULL_DEPTH_TARGET_DB = -40;
SIZE_TOLERANCE_DB = 2;              % "Efficient" size: median worst null within
SIZE_TOLERANCE_PCT = 2;             % 2 dB and success within 2 points of the best

% .. Output ..
OUTPUT_FOLDER = fullfile('OUTPUT', 'DATASET_SIZE_STUDY');
MAIN_RESULTS_FILE = fullfile('OUTPUT', 'FCNN_RESULTS.mat');

%% .. Generate the array geometry and the full dataset, split as in MAIN ..
[X_POSITIONS_M, Y_POSITIONS_M] = GENERATE_LCMV_ARRAY_GEOMETRY( ...
    NUM_ELEMENT_X, NUM_ELEMENT_Y, ELEMENT_SPACING_X, ELEMENT_SPACING_Y, ...
    FREQUENCY_HZ);
fprintf('Generating the LCMV dataset...\n');
DATASET = GENERATE_MULTI_JAMMER_DATASET( ...
    X_POSITIONS_M, Y_POSITIONS_M, FREQUENCY_HZ, PHI_DEG, ...
    NOISE_POWER, INT_POWER, DIAGONAL_LOADING, ...
    MAX_NUM_JAMMERS, NUM_SCENARIOS_PER_K, ...
    THETA_MIN_DEG, THETA_MAX_DEG, MIN_SEPARATION_DEG, RANDOM_SEED);
[TRAIN_FULL, VALID_FULL, TEST_SET] = SPLIT_MULTI_JAMMER_DATASET( ...
    DATASET, TRAIN_FRACTION, VALID_FRACTION, RANDOM_SEED);
clear DATASET;
FULL_PER_K = TRAIN_FULL.NUM_EXAMPLES / MAX_NUM_JAMMERS;
VALID_RATIO = VALID_FRACTION / TRAIN_FRACTION;

%% .. Train one network per training-set size ..
NUM_SIZES = numel(TRAIN_SIZES_PER_K);
MODELS = cell(1, NUM_SIZES);
MODEL_TAGS = cell(1, NUM_SIZES);
WEIGHTS_MODELS = cell(1, NUM_SIZES);
NUM_TRAIN = zeros(NUM_SIZES, 1);
NUM_VALID = zeros(NUM_SIZES, 1);
EPOCH_LIMIT = zeros(NUM_SIZES, 1);
for SIZE_INDEX = 1:NUM_SIZES
    PER_K = TRAIN_SIZES_PER_K(SIZE_INDEX);
    TRAIN_SET = SUBSAMPLE_MULTI_JAMMER_SET(TRAIN_FULL, PER_K, RANDOM_SEED);
    VALID_SET = SUBSAMPLE_MULTI_JAMMER_SET(VALID_FULL, ...
        round(VALID_RATIO * PER_K), RANDOM_SEED);
    NUM_TRAIN(SIZE_INDEX) = TRAIN_SET.NUM_EXAMPLES;
    NUM_VALID(SIZE_INDEX) = VALID_SET.NUM_EXAMPLES;
    MODEL_TAGS{SIZE_INDEX} = sprintf('TRAIN_%d', NUM_TRAIN(SIZE_INDEX));

    % .. Same number of gradient updates: more epochs for smaller sets ..
    SCALE = FULL_PER_K / PER_K;
    EPOCH_LIMIT(SIZE_INDEX) = min(MAX_EPOCHS_CAP, round(MAX_EPOCHS * SCALE));
    PATIENCE = min(PATIENCE_CAP, round(VALIDATION_PATIENCE * SCALE));

    if PER_K == FULL_PER_K && REUSE_MAIN_MODEL && isfile(MAIN_RESULTS_FILE)
        MAIN_RESULTS = load(MAIN_RESULTS_FILE, 'MODELS', 'PARAMETERS');
        P = MAIN_RESULTS.PARAMETERS;
        if P.NUM_SCENARIOS_PER_K == NUM_SCENARIOS_PER_K && ...
                P.RANDOM_SEED == RANDOM_SEED && P.MIN_SEPARATION_DEG == MIN_SEPARATION_DEG
            MODELS{SIZE_INDEX} = MAIN_RESULTS.MODELS{MAIN_MODEL_INDEX};
            fprintf('Size %6d: network taken from the MAIN run (%d epochs).\n', ...
                NUM_TRAIN(SIZE_INDEX), MODELS{SIZE_INDEX}.NUM_EPOCHS_RUN);
        end
        clear MAIN_RESULTS;
    end
    if isempty(MODELS{SIZE_INDEX})
        fprintf('Size %6d: training (%d validation scenarios, up to %d epochs)...\n', ...
            NUM_TRAIN(SIZE_INDEX), NUM_VALID(SIZE_INDEX), EPOCH_LIMIT(SIZE_INDEX));
        MODELS{SIZE_INDEX} = TRAIN_FCNN_MODEL(TRAIN_SET, VALID_SET, ...
            HIDDEN_LAYER_SIZES, ACTIVATION, LEARNING_RATE, FINAL_LEARNING_RATE, ...
            WEIGHT_DECAY, BATCH_SIZE, EPOCH_LIMIT(SIZE_INDEX), PATIENCE, ...
            PHYSICS_WEIGHT, RANDOM_SEED, false);
        fprintf('             best epoch %d of %d, %.0f s\n', MODELS{SIZE_INDEX}.BEST_EPOCH, ...
            MODELS{SIZE_INDEX}.NUM_EPOCHS_RUN, MODELS{SIZE_INDEX}.TRAINING_TIME_S);
    end
    WEIGHTS_MODELS{SIZE_INDEX} = PREDICT_FCNN_WEIGHTS(MODELS{SIZE_INDEX}, ...
        TEST_SET.THETA_DES_DEG, TEST_SET.THETA_INT_DEG, ...
        X_POSITIONS_M, Y_POSITIONS_M, FREQUENCY_HZ, PHI_DEG);
end

%% .. Evaluate all the networks on the same test set ..
[~, SUMMARY] = EVALUATE_MULTI_JAMMER_PERFORMANCE( ...
    TEST_SET, WEIGHTS_MODELS, MODEL_TAGS, ...
    X_POSITIONS_M, Y_POSITIONS_M, FREQUENCY_HZ, PHI_DEG, ...
    SIGNAL_POWER, NOISE_POWER, INT_POWER, ...
    GAIN_TOLERANCE_DB, NULL_DEPTH_TARGET_DB);

% .. Results table: one row per size, columns per K (1..KMAX) and all (KMAX+1) ..
NUM_GROUPS = MAX_NUM_JAMMERS + 1;
MEDIAN_WORST_NULL = zeros(NUM_SIZES, NUM_GROUPS);
P95_WORST_NULL = zeros(NUM_SIZES, NUM_GROUPS);
NULL_BELOW_PCT = zeros(NUM_SIZES, NUM_GROUPS);
MEDIAN_SINR_LOSS = zeros(NUM_SIZES, NUM_GROUPS);
MEDIAN_NMSE = zeros(NUM_SIZES, NUM_GROUPS);
TRAINING_TIME_S = zeros(NUM_SIZES, 1);
BEST_EPOCH = zeros(NUM_SIZES, 1);
for SIZE_INDEX = 1:NUM_SIZES
    S = SUMMARY.(MODEL_TAGS{SIZE_INDEX});
    for GROUP_INDEX = 1:NUM_GROUPS
        MEDIAN_WORST_NULL(SIZE_INDEX, GROUP_INDEX) = S(GROUP_INDEX).WORST_NULL_DB.MEDIAN;
        P95_WORST_NULL(SIZE_INDEX, GROUP_INDEX) = S(GROUP_INDEX).WORST_NULL_DB.P95;
        NULL_BELOW_PCT(SIZE_INDEX, GROUP_INDEX) = S(GROUP_INDEX).NULL_BELOW_TARGET_PCT;
        MEDIAN_SINR_LOSS(SIZE_INDEX, GROUP_INDEX) = S(GROUP_INDEX).SINR_LOSS_DB.MEDIAN;
        MEDIAN_NMSE(SIZE_INDEX, GROUP_INDEX) = S(GROUP_INDEX).WEIGHT_NMSE_DB.MEDIAN;
    end
    TRAINING_TIME_S(SIZE_INDEX) = MODELS{SIZE_INDEX}.TRAINING_TIME_S;
    BEST_EPOCH(SIZE_INDEX) = MODELS{SIZE_INDEX}.BEST_EPOCH;
end

% .. Smallest size within the tolerance of the best size (all K together) ..
[BEST_NULL, BEST_INDEX] = min(MEDIAN_WORST_NULL(:, end));
BEST_PCT = max(NULL_BELOW_PCT(:, end));
EFFICIENT_INDEX = find(MEDIAN_WORST_NULL(:, end) <= BEST_NULL + SIZE_TOLERANCE_DB & ...
    NULL_BELOW_PCT(:, end) >= BEST_PCT - SIZE_TOLERANCE_PCT, 1, 'first');

%% .. Display and write the results ..
if ~exist(OUTPUT_FOLDER, 'dir')
    mkdir(OUTPUT_FOLDER);
end
GROUP_LABELS_SHORT = [arrayfun(@(K) sprintf('K=%d', K), 1:MAX_NUM_JAMMERS, ...
    'UniformOutput', false), {'all'}];
SUMMARY_FILE = fopen(fullfile(OUTPUT_FOLDER, 'STUDY_SUMMARY.txt'), 'w');
for FILE_ID = [1, SUMMARY_FILE]
    fprintf(FILE_ID, '\n========= STEP 2 : performance vs number of training scenarios =========\n');
    fprintf(FILE_ID, 'Network        : FCNN-PHYSICS, layers %s, %s\n', ...
        mat2str(MODELS{1}.LAYER_SIZES), ACTIVATION);
    fprintf(FILE_ID, 'Test set       : the same %d scenarios for every size (%d per K)\n', ...
        TEST_SET.NUM_EXAMPLES, TEST_SET.NUM_EXAMPLES / MAX_NUM_JAMMERS);
    fprintf(FILE_ID, 'Validation set : %.1f%% of the training size (same ratio as MAIN)\n', ...
        100*VALID_RATIO);
    fprintf(FILE_ID, 'Training       : same number of gradient updates for every size\n');
    fprintf(FILE_ID, '                 (%d epochs x %d / scenarios per K, at most %d epochs)\n\n', ...
        MAX_EPOCHS, FULL_PER_K, MAX_EPOCHS_CAP);
    fprintf(FILE_ID, '%8s %8s %7s %7s | %-39s | %10s %9s %9s\n', 'train', 'valid', ...
        'best', 'time', 'median worst null [dB]', 'all K:', 'SINR loss', 'NMSE');
    fprintf(FILE_ID, '%8s %8s %7s %7s |', 'scen.', 'scen.', 'epoch', '[min]');
    fprintf(FILE_ID, ' %7s', GROUP_LABELS_SHORT{:});
    fprintf(FILE_ID, ' | %10s %9s %9s\n', sprintf('<=%gdB', NULL_DEPTH_TARGET_DB), ...
        'med [dB]', 'med [dB]');
    for SIZE_INDEX = 1:NUM_SIZES
        fprintf(FILE_ID, '%8d %8d %7d %7.1f |', NUM_TRAIN(SIZE_INDEX), ...
            NUM_VALID(SIZE_INDEX), BEST_EPOCH(SIZE_INDEX), TRAINING_TIME_S(SIZE_INDEX)/60);
        fprintf(FILE_ID, ' %7.1f', MEDIAN_WORST_NULL(SIZE_INDEX, :));
        fprintf(FILE_ID, ' | %9.1f%% %9.3f %9.1f', NULL_BELOW_PCT(SIZE_INDEX, end), ...
            MEDIAN_SINR_LOSS(SIZE_INDEX, end), MEDIAN_NMSE(SIZE_INDEX, end));
        if SIZE_INDEX == EFFICIENT_INDEX
            fprintf(FILE_ID, '  <- efficient size');
        end
        fprintf(FILE_ID, '\n');
    end
    fprintf(FILE_ID, '\nBest median worst null : %.1f dB with %d training scenarios.\n', ...
        BEST_NULL, NUM_TRAIN(BEST_INDEX));
    fprintf(FILE_ID, ['Efficient size         : %d training scenarios (%d per K) + %d validation:\n' ...
        '                         median worst null within %g dB of the best and\n' ...
        '                         share of nulls <= %g dB within %g points of the best.\n'], ...
        NUM_TRAIN(EFFICIENT_INDEX), TRAIN_SIZES_PER_K(EFFICIENT_INDEX), ...
        NUM_VALID(EFFICIENT_INDEX), SIZE_TOLERANCE_DB, NULL_DEPTH_TARGET_DB, SIZE_TOLERANCE_PCT);
    fprintf(FILE_ID, '========================================================================\n');
end
fclose(SUMMARY_FILE);

TABLE = [NUM_TRAIN, NUM_VALID, BEST_EPOCH, TRAINING_TIME_S, MEDIAN_WORST_NULL, ...
    P95_WORST_NULL, NULL_BELOW_PCT, MEDIAN_SINR_LOSS, MEDIAN_NMSE];
GROUP_NAMES = [arrayfun(@(K) sprintf('k%d', K), 1:MAX_NUM_JAMMERS, 'UniformOutput', false), {'all'}];
HEADER = ['# num_train num_valid best_epoch training_time_s', ...
    sprintf(' median_worst_null_%s_dB', GROUP_NAMES{:}), ...
    sprintf(' p95_worst_null_%s_dB', GROUP_NAMES{:}), ...
    sprintf(' null_below_target_%s_pct', GROUP_NAMES{:}), ...
    sprintf(' median_sinr_loss_%s_dB', GROUP_NAMES{:}), ...
    sprintf(' median_nmse_%s_dB', GROUP_NAMES{:})];
TABLE_FILE = fopen(fullfile(OUTPUT_FOLDER, 'STUDY_TABLE.dat'), 'w');
fprintf(TABLE_FILE, '%s\n', HEADER);
fprintf(TABLE_FILE, ['%d %d %d %.1f', repmat(' %.3f', 1, size(TABLE, 2) - 4), '\n'], TABLE.');
fclose(TABLE_FILE);

save(fullfile(OUTPUT_FOLDER, 'STUDY_RESULTS.mat'), 'TRAIN_SIZES_PER_K', ...
    'NUM_TRAIN', 'NUM_VALID', 'MODELS', 'MODEL_TAGS', 'SUMMARY', ...
    'MEDIAN_WORST_NULL', 'P95_WORST_NULL', 'NULL_BELOW_PCT', ...
    'MEDIAN_SINR_LOSS', 'MEDIAN_NMSE', 'TRAINING_TIME_S', 'BEST_EPOCH', ...
    'EFFICIENT_INDEX', 'BEST_INDEX');

%% .. Figure: performance versus training-set size ..
FIGURE_HANDLE = figure('Name', 'Dataset size study', 'Color', 'w', ...
    'Position', [100 100 1150 750]);
GROUP_COLORS = [0.000 0.447 0.741; 0.850 0.325 0.098; 0.929 0.694 0.125; ...
    0.494 0.184 0.556; 0 0 0];
GROUP_LABELS = [arrayfun(@(K) sprintf('K = %d', K), 1:MAX_NUM_JAMMERS, ...
    'UniformOutput', false), {'All K'}];
PANEL_DATA = {MEDIAN_WORST_NULL, NULL_BELOW_PCT, MEDIAN_SINR_LOSS};
PANEL_LABELS = {'Median worst null [dB]', ...
    sprintf('Scenarios with worst null <= %g dB [%%]', NULL_DEPTH_TARGET_DB), ...
    'Median SINR loss vs LCMV [dB]'};
for PANEL_INDEX = 1:3
    subplot(2, 2, PANEL_INDEX);
    for GROUP_INDEX = 1:NUM_GROUPS
        semilogx(NUM_TRAIN, PANEL_DATA{PANEL_INDEX}(:, GROUP_INDEX), '-o', ...
            'LineWidth', 1.5 + (GROUP_INDEX == NUM_GROUPS), ...
            'Color', GROUP_COLORS(GROUP_INDEX, :));
        hold on;
    end
    if PANEL_INDEX == 1
        yline(NULL_DEPTH_TARGET_DB, '--r', 'Target');
    end
    xline(NUM_TRAIN(EFFICIENT_INDEX), ':k', 'Efficient size', 'LineWidth', 1.5);
    grid on;
    xlim([NUM_TRAIN(1)/1.3, NUM_TRAIN(end)*1.3]);
    xlabel('Number of training scenarios');
    ylabel(PANEL_LABELS{PANEL_INDEX});
    if PANEL_INDEX == 1
        legend(GROUP_LABELS, 'Location', 'northeast');
    end
end
subplot(2, 2, 4);
yyaxis left;
semilogx(NUM_TRAIN, TRAINING_TIME_S/60, '-o', 'LineWidth', 1.5);
ylabel('Training time [min]');
yyaxis right;
semilogx(NUM_TRAIN, MEDIAN_NMSE(:, end), '-s', 'LineWidth', 1.5);
ylabel('Median weight NMSE [dB]');
xline(NUM_TRAIN(EFFICIENT_INDEX), ':k', 'LineWidth', 1.5);
grid on;
xlim([NUM_TRAIN(1)/1.3, NUM_TRAIN(end)*1.3]);
xlabel('Number of training scenarios');
title('Cost and weight error');
exportgraphics(FIGURE_HANDLE, fullfile(OUTPUT_FOLDER, 'FIG_DATASET_SIZE.png'), ...
    'Resolution', 150);
fprintf('Outputs written to the folder: %s\n', OUTPUT_FOLDER);
