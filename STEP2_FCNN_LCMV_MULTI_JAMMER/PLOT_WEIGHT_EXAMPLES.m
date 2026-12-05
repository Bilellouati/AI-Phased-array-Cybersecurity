%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%                                                                         %
%     *** Step 2 - Pictures of the LCMV and FCNN weights, per K ***       %
%                                                                         %
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% Description: for each number of jammers K, take the test scenario with %
%              the median worst null of the reference network and        %
%              compare the complex excitation weights of LCMV and of the %
%              two networks: amplitudes, phases and the weights in the   %
%              complex plane.                                            %
%                                                                         %
% Requires:    OUTPUT/FCNN_RESULTS.mat, written by                       %
%              MAIN_FCNN_LCMV_MULTI_JAMMER.                               %
% Writes:      OUTPUT/WEIGHTS/FIG_WEIGHTS_K<K>.png                        %
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

clearvars;
close all;
clc;

%% .. INPUT PARAMETERS ..
RESULTS_FILE = fullfile('OUTPUT', 'FCNN_RESULTS.mat');
OUTPUT_FOLDER = fullfile('OUTPUT', 'WEIGHTS');
REFERENCE_MODEL_INDEX = 2;          % Scenario choice: median of FCNN-PHYSICS
METHOD_COLORS = [0 0.447 0.741; 0.850 0.325 0.098; 0.494 0.184 0.556];

%% .. Load the test results ..
if ~isfile(RESULTS_FILE)
    error('File %s not found: run MAIN_FCNN_LCMV_MULTI_JAMMER first.', RESULTS_FILE);
end
RESULTS = load(RESULTS_FILE, 'TEST_SET', 'WEIGHTS_MODELS', 'METRICS', ...
    'MODEL_TAGS', 'MODEL_NAMES');
TEST_SET = RESULTS.TEST_SET;
REFERENCE_TAG = RESULTS.MODEL_TAGS{REFERENCE_MODEL_INDEX};
WORST_NULL_DB = RESULTS.METRICS.(REFERENCE_TAG).WORST_NULL_DB;

%% .. One figure per number of jammers ..
if ~exist(OUTPUT_FOLDER, 'dir')
    mkdir(OUTPUT_FOLDER);
end
for NUM_JAM = 1:TEST_SET.MAX_NUM_JAMMERS
    CANDIDATES = find(TEST_SET.NUM_JAMMERS == NUM_JAM);
    [~, ORDER] = sort(WORST_NULL_DB(CANDIDATES));
    EXAMPLE = CANDIDATES(ORDER(round(end/2)));

    WEIGHTS_LIST = {TEST_SET.WEIGHTS(EXAMPLE, :).'};
    for MODEL_INDEX = 1:numel(RESULTS.WEIGHTS_MODELS)
        WEIGHTS_LIST{end+1} = RESULTS.WEIGHTS_MODELS{MODEL_INDEX}(EXAMPLE, :).'; %#ok<SAGROW>
    end
    THETA_INT = TEST_SET.THETA_INT_DEG(EXAMPLE, 1:NUM_JAM);
    TITLE_TEXT = sprintf(['K = %d, median test scenario: \\theta_d = %.1f deg, ' ...
        '\\theta_j = [%s] deg | worst null %s %.1f dB, %s %.1f dB'], NUM_JAM, ...
        TEST_SET.THETA_DES_DEG(EXAMPLE), strjoin(compose('%.1f', THETA_INT), ', '), ...
        RESULTS.MODEL_NAMES{1}, RESULTS.METRICS.(RESULTS.MODEL_TAGS{1}).WORST_NULL_DB(EXAMPLE), ...
        RESULTS.MODEL_NAMES{2}, RESULTS.METRICS.(RESULTS.MODEL_TAGS{2}).WORST_NULL_DB(EXAMPLE));
    FIGURE_HANDLE = PLOT_WEIGHT_COMPARISON(WEIGHTS_LIST, ...
        [{'LCMV'}, RESULTS.MODEL_NAMES], METHOD_COLORS, TITLE_TEXT);
    exportgraphics(FIGURE_HANDLE, fullfile(OUTPUT_FOLDER, ...
        sprintf('FIG_WEIGHTS_K%d.png', NUM_JAM)), 'Resolution', 150);
    fprintf('K = %d: scenario %d, worst null %.1f dB\n', NUM_JAM, EXAMPLE, WORST_NULL_DB(EXAMPLE));
end
fprintf('Figures written to the folder: %s\n', OUTPUT_FOLDER);
