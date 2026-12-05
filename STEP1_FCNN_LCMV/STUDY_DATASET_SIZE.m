%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%                                                                         %
%   *** Step 1 - How many training examples does the FCNN need? ***       %
%                                                                         %
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% Description: the same network (same architecture and training         %
%              settings as MAIN_FCNN_LCMV) is trained on training sets   %
%              of increasing size, and every network is evaluated on the %
%              SAME test set. The result is the performance versus the   %
%              number of training examples, and the smallest size that   %
%              gives (almost) the best results.                          %
%                                                                         %
% Protocol:    - dataset and split identical to MAIN_FCNN_LCMV (same     %
%                grid, same seed);                                        %
%              - nested random training subsets: each smaller set is     %
%                contained in the larger ones; the validation set shrinks %
%                with the same train/valid ratio; the test set is fixed;  %
%              - same number of gradient updates for every size: smaller  %
%                sets are trained for more epochs (up to a cap), with the %
%                learning-rate drops and the patience scaled in the same  %
%                way;                                                     %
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
% .. Fixed scenario and full dataset (same values as MAIN_FCNN_LCMV) ..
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
THETA_MIN_DEG = -60;
THETA_MAX_DEG = 60;
THETA_STEP_DEG = 1;
MIN_SEPARATION_DEG = 5;
TRAIN_FRACTION = 0.70;
VALID_FRACTION = 0.15;
RANDOM_SEED = 1;

% .. Network and training (same values as MAIN_FCNN_LCMV) ..
HIDDEN_LAYER_SIZES = [128 128 128];
ACTIVATION = 'tanh';
LEARNING_RATE = 1.0e-3;
LEARNING_RATE_DROP_FACTOR = 0.5;
LEARNING_RATE_DROP_PERIOD = 250;    % For the full training set [epochs]
BATCH_SIZE = 64;
MAX_EPOCHS = 2000;                  % For the full training set
VALIDATION_PATIENCE = 150;          % For the full training set

% .. Training-set sizes studied (fractions of the full training set) ..
TRAIN_SIZE_FRACTIONS = [0.05 0.10 0.25 0.50 1.00];
MAX_EPOCHS_CAP = 10000;             % Upper limit of the epochs of small sets
REUSE_MAIN_MODEL = true;            % Full size: take the network of the MAIN run

% .. Criteria ..
GAIN_TOLERANCE_DB = 0.5;
NULL_DEPTH_TARGET_DB = -40;
SIZE_TOLERANCE_DB = 2;              % "Efficient" size: median null within
SIZE_TOLERANCE_PCT = 2;             % 2 dB and success within 2 points of the best

% .. Output ..
OUTPUT_FOLDER = fullfile('OUTPUT', 'DATASET_SIZE_STUDY');
MAIN_RESULTS_FILE = fullfile('OUTPUT', 'FCNN_RESULTS.mat');

%% .. Generate the array geometry and the full dataset, split as in MAIN ..
[X_POSITIONS_M, Y_POSITIONS_M] = GENERATE_LCMV_ARRAY_GEOMETRY( ...
    NUM_ELEMENT_X, NUM_ELEMENT_Y, ELEMENT_SPACING_X, ELEMENT_SPACING_Y, ...
    FREQUENCY_HZ);
fprintf('Generating the LCMV dataset...\n');
THETA_LIST_DEG = THETA_MIN_DEG:THETA_STEP_DEG:THETA_MAX_DEG;
DATASET = GENERATE_FCNN_DATASET( ...
    X_POSITIONS_M, Y_POSITIONS_M, FREQUENCY_HZ, PHI_DEG, ...
    NOISE_POWER, INT_POWER, DIAGONAL_LOADING, ...
    THETA_LIST_DEG, MIN_SEPARATION_DEG);
[TRAIN_FULL, VALID_FULL, TEST_SET] = SPLIT_FCNN_DATASET( ...
    DATASET, TRAIN_FRACTION, VALID_FRACTION, RANDOM_SEED);
VALID_RATIO = VALID_FRACTION / TRAIN_FRACTION;

%% .. Train one network per training-set size ..
NUM_SIZES = numel(TRAIN_SIZE_FRACTIONS);
MODELS = cell(1, NUM_SIZES);
NUM_TRAIN = zeros(NUM_SIZES, 1);
NUM_VALID = zeros(NUM_SIZES, 1);
SUMMARIES = cell(1, NUM_SIZES);
for SIZE_INDEX = 1:NUM_SIZES
    FRACTION = TRAIN_SIZE_FRACTIONS(SIZE_INDEX);
    NUM_TRAIN(SIZE_INDEX) = round(FRACTION * TRAIN_FULL.NUM_EXAMPLES);
    NUM_VALID(SIZE_INDEX) = round(FRACTION * VALID_FULL.NUM_EXAMPLES);
    TRAIN_SET = SUBSAMPLE_FCNN_SET(TRAIN_FULL, NUM_TRAIN(SIZE_INDEX), RANDOM_SEED);
    VALID_SET = SUBSAMPLE_FCNN_SET(VALID_FULL, NUM_VALID(SIZE_INDEX), RANDOM_SEED);

    % .. Same number of gradient updates: more epochs for smaller sets ..
    EPOCH_LIMIT = min(MAX_EPOCHS_CAP, round(MAX_EPOCHS / FRACTION));
    EPOCH_SCALE = EPOCH_LIMIT / MAX_EPOCHS;
    DROP_PERIOD = round(LEARNING_RATE_DROP_PERIOD * EPOCH_SCALE);
    PATIENCE = round(VALIDATION_PATIENCE * EPOCH_SCALE);

    if FRACTION == 1 && REUSE_MAIN_MODEL && isfile(MAIN_RESULTS_FILE)
        MAIN_RESULTS = load(MAIN_RESULTS_FILE, 'FCNN', 'PARAMETERS');
        P = MAIN_RESULTS.PARAMETERS;
        if P.THETA_STEP_DEG == THETA_STEP_DEG && P.RANDOM_SEED == RANDOM_SEED && ...
                P.MIN_SEPARATION_DEG == MIN_SEPARATION_DEG
            fprintf('Size %6d: network taken from the MAIN run.\n', NUM_TRAIN(SIZE_INDEX));
            MODELS{SIZE_INDEX} = MAIN_RESULTS.FCNN;
        end
        clear MAIN_RESULTS;
    end
    if isempty(MODELS{SIZE_INDEX})
        fprintf('Size %6d: training (%d validation examples, up to %d epochs)...\n', ...
            NUM_TRAIN(SIZE_INDEX), NUM_VALID(SIZE_INDEX), EPOCH_LIMIT);
        MODELS{SIZE_INDEX} = TRAIN_FCNN_MODEL(TRAIN_SET, VALID_SET, ...
            HIDDEN_LAYER_SIZES, ACTIVATION, LEARNING_RATE, ...
            LEARNING_RATE_DROP_FACTOR, DROP_PERIOD, ...
            BATCH_SIZE, EPOCH_LIMIT, PATIENCE, RANDOM_SEED, false);
        fprintf('             best epoch %d of %d, %.0f s\n', MODELS{SIZE_INDEX}.BEST_EPOCH, ...
            MODELS{SIZE_INDEX}.NUM_EPOCHS_RUN, MODELS{SIZE_INDEX}.TRAINING_TIME_S);
    end

    % .. Evaluate on the fixed test set ..
    WEIGHTS_FCNN = PREDICT_FCNN_WEIGHTS(MODELS{SIZE_INDEX}, TEST_SET.INPUTS);
    [~, SUMMARIES{SIZE_INDEX}] = EVALUATE_FCNN_PERFORMANCE( ...
        TEST_SET.INPUTS, TEST_SET.WEIGHTS, WEIGHTS_FCNN, ...
        X_POSITIONS_M, Y_POSITIONS_M, FREQUENCY_HZ, PHI_DEG, ...
        SIGNAL_POWER, NOISE_POWER, INT_POWER, ...
        GAIN_TOLERANCE_DB, NULL_DEPTH_TARGET_DB);
end

% .. Results table: one row per size ..
MEDIAN_NULL = cellfun(@(S) S.FCNN_NULL_DEPTH_DB.MEDIAN, SUMMARIES).';
P95_NULL = cellfun(@(S) S.FCNN_NULL_DEPTH_DB.P95, SUMMARIES).';
NULL_BELOW_PCT = cellfun(@(S) S.FCNN_NULL_BELOW_TARGET_PCT, SUMMARIES).';
SUCCESS_PCT = cellfun(@(S) S.FCNN_SUCCESS_PCT, SUMMARIES).';
MEDIAN_GAIN_ERROR = cellfun(@(S) S.FCNN_ABS_DES_GAIN_DB.MEDIAN, SUMMARIES).';
MEDIAN_SINR_LOSS = cellfun(@(S) S.FCNN_SINR_LOSS_DB.MEDIAN, SUMMARIES).';
MEDIAN_NMSE = cellfun(@(S) S.FCNN_WEIGHT_NMSE_DB.MEDIAN, SUMMARIES).';
TRAINING_TIME_S = cellfun(@(M) M.TRAINING_TIME_S, MODELS).';
BEST_EPOCH = cellfun(@(M) M.BEST_EPOCH, MODELS).';

% .. Smallest size within the tolerance of the best size ..
[BEST_NULL, BEST_INDEX] = min(MEDIAN_NULL);
BEST_PCT = max(SUCCESS_PCT);
EFFICIENT_INDEX = find(MEDIAN_NULL <= BEST_NULL + SIZE_TOLERANCE_DB & ...
    SUCCESS_PCT >= BEST_PCT - SIZE_TOLERANCE_PCT, 1, 'first');

%% .. Display and write the results ..
if ~exist(OUTPUT_FOLDER, 'dir')
    mkdir(OUTPUT_FOLDER);
end
SUMMARY_FILE = fopen(fullfile(OUTPUT_FOLDER, 'STUDY_SUMMARY.txt'), 'w');
for FILE_ID = [1, SUMMARY_FILE]
    fprintf(FILE_ID, '\n========= STEP 1 : performance vs number of training examples =========\n');
    fprintf(FILE_ID, 'Network        : layers %s, %s\n', ...
        mat2str(MODELS{end}.LAYER_SIZES), ACTIVATION);
    fprintf(FILE_ID, 'Test set       : the same %d grid pairs for every size\n', TEST_SET.NUM_EXAMPLES);
    fprintf(FILE_ID, 'Validation set : %.1f%% of the training size (same ratio as MAIN)\n', ...
        100*VALID_RATIO);
    fprintf(FILE_ID, 'Training       : same number of gradient updates for every size\n');
    fprintf(FILE_ID, '                 (%d epochs / fraction, at most %d epochs)\n\n', ...
        MAX_EPOCHS, MAX_EPOCHS_CAP);
    fprintf(FILE_ID, '%8s %8s %7s %7s | %9s %9s %9s %9s | %9s %9s %9s\n', 'train', ...
        'valid', 'best', 'time', 'null', 'null', 'null<=', 'success', 'gain err', ...
        'SINR loss', 'NMSE');
    fprintf(FILE_ID, '%8s %8s %7s %7s | %9s %9s %9s %9s | %9s %9s %9s\n', 'examples', ...
        'examples', 'epoch', '[min]', 'med [dB]', '95% [dB]', ...
        sprintf('%gdB', NULL_DEPTH_TARGET_DB), '[%]', 'med [dB]', 'med [dB]', 'med [dB]');
    for SIZE_INDEX = 1:NUM_SIZES
        fprintf(FILE_ID, '%8d %8d %7d %7.1f | %9.1f %9.1f %8.2f%% %8.2f%% | %9.3f %9.3f %9.1f', ...
            NUM_TRAIN(SIZE_INDEX), NUM_VALID(SIZE_INDEX), BEST_EPOCH(SIZE_INDEX), ...
            TRAINING_TIME_S(SIZE_INDEX)/60, MEDIAN_NULL(SIZE_INDEX), P95_NULL(SIZE_INDEX), ...
            NULL_BELOW_PCT(SIZE_INDEX), SUCCESS_PCT(SIZE_INDEX), ...
            MEDIAN_GAIN_ERROR(SIZE_INDEX), MEDIAN_SINR_LOSS(SIZE_INDEX), MEDIAN_NMSE(SIZE_INDEX));
        if SIZE_INDEX == EFFICIENT_INDEX
            fprintf(FILE_ID, '  <- efficient size');
        end
        fprintf(FILE_ID, '\n');
    end
    fprintf(FILE_ID, '\nBest median null depth : %.1f dB with %d training examples.\n', ...
        BEST_NULL, NUM_TRAIN(BEST_INDEX));
    fprintf(FILE_ID, ['Efficient size         : %d training examples + %d validation:\n' ...
        '                         median null within %g dB of the best and\n' ...
        '                         success rate within %g points of the best.\n'], ...
        NUM_TRAIN(EFFICIENT_INDEX), NUM_VALID(EFFICIENT_INDEX), SIZE_TOLERANCE_DB, ...
        SIZE_TOLERANCE_PCT);
    fprintf(FILE_ID, '========================================================================\n');
end
fclose(SUMMARY_FILE);

TABLE = [NUM_TRAIN, NUM_VALID, BEST_EPOCH, TRAINING_TIME_S, MEDIAN_NULL, P95_NULL, ...
    NULL_BELOW_PCT, SUCCESS_PCT, MEDIAN_GAIN_ERROR, MEDIAN_SINR_LOSS, MEDIAN_NMSE];
TABLE_FILE = fopen(fullfile(OUTPUT_FOLDER, 'STUDY_TABLE.dat'), 'w');
fprintf(TABLE_FILE, ['# num_train num_valid best_epoch training_time_s median_null_dB ' ...
    'p95_null_dB null_below_target_pct success_pct median_gain_error_dB ' ...
    'median_sinr_loss_dB median_nmse_dB\n']);
fprintf(TABLE_FILE, '%d %d %d %.1f %.3f %.3f %.3f %.3f %.4f %.4f %.3f\n', TABLE.');
fclose(TABLE_FILE);

save(fullfile(OUTPUT_FOLDER, 'STUDY_RESULTS.mat'), 'TRAIN_SIZE_FRACTIONS', ...
    'NUM_TRAIN', 'NUM_VALID', 'MODELS', 'SUMMARIES', 'MEDIAN_NULL', 'P95_NULL', ...
    'NULL_BELOW_PCT', 'SUCCESS_PCT', 'MEDIAN_GAIN_ERROR', 'MEDIAN_SINR_LOSS', ...
    'MEDIAN_NMSE', 'TRAINING_TIME_S', 'BEST_EPOCH', 'EFFICIENT_INDEX', 'BEST_INDEX');

%% .. Figure: performance versus training-set size ..
FIGURE_HANDLE = figure('Name', 'Dataset size study', 'Color', 'w', ...
    'Position', [100 100 1150 750]);
subplot(2, 2, 1);
semilogx(NUM_TRAIN, MEDIAN_NULL, '-o', 'LineWidth', 2);
hold on;
semilogx(NUM_TRAIN, P95_NULL, '--s', 'LineWidth', 1.5);
yline(NULL_DEPTH_TARGET_DB, '--r', 'Target');
legend('Median', '95th percentile', 'Location', 'northeast');
ylabel('FCNN null depth [dB]');
subplot(2, 2, 2);
semilogx(NUM_TRAIN, SUCCESS_PCT, '-o', 'LineWidth', 2);
ylabel(sprintf('Null <= %g dB and |gain error| <= %g dB [%%]', ...
    NULL_DEPTH_TARGET_DB, GAIN_TOLERANCE_DB));
subplot(2, 2, 3);
semilogx(NUM_TRAIN, MEDIAN_SINR_LOSS, '-o', 'LineWidth', 2);
ylabel('Median SINR loss vs LCMV [dB]');
subplot(2, 2, 4);
yyaxis left;
semilogx(NUM_TRAIN, TRAINING_TIME_S/60, '-o', 'LineWidth', 1.5);
ylabel('Training time [min]');
yyaxis right;
semilogx(NUM_TRAIN, MEDIAN_NMSE, '-s', 'LineWidth', 1.5);
ylabel('Median weight NMSE [dB]');
title('Cost and weight error');
for PANEL_INDEX = 1:4
    subplot(2, 2, PANEL_INDEX);
    xline(NUM_TRAIN(EFFICIENT_INDEX), ':k', 'Efficient size', 'LineWidth', 1.5);
    grid on;
    xlim([NUM_TRAIN(1)/1.3, NUM_TRAIN(end)*1.3]);
    xlabel('Number of training examples');
end
exportgraphics(FIGURE_HANDLE, fullfile(OUTPUT_FOLDER, 'FIG_DATASET_SIZE.png'), ...
    'Resolution', 150);
fprintf('Outputs written to the folder: %s\n', OUTPUT_FOLDER);
