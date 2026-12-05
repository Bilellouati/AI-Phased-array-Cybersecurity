function WRITE_MULTI_JAMMER_OUTPUT(OUTPUT_FOLDER, FILENAME_OUT_SUMMARY, ...
    FILENAME_OUT_TEST, FILENAME_OUT_MAT, PARAMETERS, DATASET, TRAIN_SET, ...
    VALID_SET, TEST_SET, MODELS, MODEL_TAGS, MODEL_NAMES, WEIGHTS_MODELS, ...
    METRICS, SUMMARY, TIMING, TIMED_MODEL_INDEX, ...
    FIGURE_HANDLES, FIGURE_NAMES, SAVE_FIGURES)
% Write the experiment outputs to OUTPUT_FOLDER:
% - a text summary (same content as the command-window summary);
% - a per-scenario table of the test set: number of jammers, directions,
%   metrics of LCMV and of every network, then the real and imaginary
%   parts of the LCMV weights and of the weights of every network;
% - a MAT file with the dataset sets, the trained networks, the predicted
%   weights and the metrics;
% - optionally, the figures as PNG files.

if ~exist(OUTPUT_FOLDER, 'dir')
    mkdir(OUTPUT_FOLDER);
end
MAX_K = TEST_SET.MAX_NUM_JAMMERS;
NUM_ELEMENTS = TEST_SET.NUM_ELEMENTS;

%% .. Text summary ..
SUMMARY_FILE = fopen(fullfile(OUTPUT_FOLDER, FILENAME_OUT_SUMMARY), 'w');
if SUMMARY_FILE < 0
    error('Could not open summary output file: %s', FILENAME_OUT_SUMMARY);
end
SUMMARY_CLEANUP = onCleanup(@() fclose(SUMMARY_FILE));
PRINT_MULTI_JAMMER_SUMMARY(SUMMARY_FILE, PARAMETERS, DATASET, TRAIN_SET, ...
    VALID_SET, TEST_SET, MODELS, MODEL_TAGS, MODEL_NAMES, SUMMARY, TIMING, ...
    TIMED_MODEL_INDEX);
clear SUMMARY_CLEANUP;

%% .. Per-scenario test results: metrics and weights ..
HEADER = ['# num_jammers theta_des_deg', sprintf(' theta_jam%d_deg', 1:MAX_K), ...
    ' lcmv_gain_dB lcmv_worst_null_dB lcmv_sinr_dB'];
TABLE = [TEST_SET.NUM_JAMMERS, TEST_SET.THETA_DES_DEG, TEST_SET.THETA_INT_DEG, ...
    METRICS.LCMV.DES_GAIN_DB, METRICS.LCMV.WORST_NULL_DB, METRICS.LCMV.SINR_DB];
for MODEL_INDEX = 1:numel(MODEL_TAGS)
    TAG = MODEL_TAGS{MODEL_INDEX};
    NAME = lower(TAG);
    HEADER = [HEADER, sprintf([' %1$s_gain_dB %1$s_worst_null_dB %1$s_sinr_dB ' ...
        '%1$s_sinr_loss_dB %1$s_weight_nmse_dB'], NAME)]; %#ok<AGROW>
    TABLE = [TABLE, METRICS.(TAG).DES_GAIN_DB, METRICS.(TAG).WORST_NULL_DB, ...
        METRICS.(TAG).SINR_DB, METRICS.(TAG).SINR_LOSS_DB, ...
        METRICS.(TAG).WEIGHT_NMSE_DB]; %#ok<AGROW>
end
WEIGHT_NAMES = [{'lcmv'}, cellfun(@lower, MODEL_TAGS, 'UniformOutput', false)];
WEIGHT_SETS = [{TEST_SET.WEIGHTS}, WEIGHTS_MODELS];
for SET_INDEX = 1:numel(WEIGHT_SETS)
    HEADER = [HEADER, sprintf([' re_' WEIGHT_NAMES{SET_INDEX} '_w%d'], 1:NUM_ELEMENTS), ...
        sprintf([' im_' WEIGHT_NAMES{SET_INDEX} '_w%d'], 1:NUM_ELEMENTS)]; %#ok<AGROW>
    TABLE = [TABLE, real(WEIGHT_SETS{SET_INDEX}), imag(WEIGHT_SETS{SET_INDEX})]; %#ok<AGROW>
end
NUM_METRIC_COLUMNS = size(TABLE, 2) - 2*NUM_ELEMENTS*numel(WEIGHT_SETS);
ROW_FORMAT = ['%d', repmat(' %.3f', 1, NUM_METRIC_COLUMNS - 1), ...
    repmat(' %.8f', 1, 2*NUM_ELEMENTS*numel(WEIGHT_SETS)), '\n'];

TEST_FILE = fopen(fullfile(OUTPUT_FOLDER, FILENAME_OUT_TEST), 'w');
if TEST_FILE < 0
    error('Could not open test output file: %s', FILENAME_OUT_TEST);
end
TEST_CLEANUP = onCleanup(@() fclose(TEST_FILE));
fprintf(TEST_FILE, '%s\n', HEADER);
fprintf(TEST_FILE, ROW_FORMAT, TABLE.');
clear TEST_CLEANUP;

%% .. MAT file (without the jammer steering vectors, rebuilt from the angles) ..
TRAIN_SET = rmfield(TRAIN_SET, 'JAMMER_STEERING'); %#ok<NASGU>
VALID_SET = rmfield(VALID_SET, 'JAMMER_STEERING'); %#ok<NASGU>
TEST_SET = rmfield(TEST_SET, 'JAMMER_STEERING'); %#ok<NASGU>
save(fullfile(OUTPUT_FOLDER, FILENAME_OUT_MAT), 'PARAMETERS', 'TRAIN_SET', ...
    'VALID_SET', 'TEST_SET', 'MODELS', 'MODEL_TAGS', 'MODEL_NAMES', ...
    'WEIGHTS_MODELS', 'METRICS', 'SUMMARY', 'TIMING');

%% .. Figures ..
if SAVE_FIGURES
    for FIGURE_INDEX = 1:numel(FIGURE_HANDLES)
        if isgraphics(FIGURE_HANDLES(FIGURE_INDEX))
            exportgraphics(FIGURE_HANDLES(FIGURE_INDEX), fullfile(OUTPUT_FOLDER, ...
                ['FIG_' FIGURE_NAMES{FIGURE_INDEX} '.png']), 'Resolution', 150);
        end
    end
end
end
