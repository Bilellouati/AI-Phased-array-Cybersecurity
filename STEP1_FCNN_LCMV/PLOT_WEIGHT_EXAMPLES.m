%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%                                                                         %
%         *** Step 1 - Pictures of the LCMV and FCNN weights ***          %
%                                                                         %
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% Description: for a few test pairs (never seen in training), compare    %
%              the complex excitation weights predicted by the FCNN with %
%              the reference LCMV weights: amplitudes, phases and the    %
%              weights in the complex plane. The pairs are chosen from   %
%              the FCNN null depth on the test set:                      %
%              - the best pair, the median pair and the worst pair.      %
%                                                                         %
% Requires:    OUTPUT/FCNN_RESULTS.mat, written by MAIN_FCNN_LCMV.       %
% Writes:      OUTPUT/WEIGHTS/FIG_WEIGHTS_<case>.png                      %
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

clearvars;
close all;
clc;

%% .. INPUT PARAMETERS ..
RESULTS_FILE = fullfile('OUTPUT', 'FCNN_RESULTS.mat');
OUTPUT_FOLDER = fullfile('OUTPUT', 'WEIGHTS');
CASE_NAMES = {'BEST', 'MEDIAN', 'WORST'};
METHOD_COLORS = [0 0.447 0.741; 0.850 0.325 0.098];

%% .. Load the test results ..
if ~isfile(RESULTS_FILE)
    error('File %s not found: run MAIN_FCNN_LCMV first.', RESULTS_FILE);
end
RESULTS = load(RESULTS_FILE, 'TEST_SET', 'WEIGHTS_FCNN', 'METRICS');
NULL_DEPTH_DB = RESULTS.METRICS.FCNN.NULL_DEPTH_DB;
[~, ORDER] = sort(NULL_DEPTH_DB);
CASE_INDEX = [ORDER(1), ORDER(round(end/2)), ORDER(end)];

%% .. One figure per case ..
if ~exist(OUTPUT_FOLDER, 'dir')
    mkdir(OUTPUT_FOLDER);
end
for CASE_NUMBER = 1:numel(CASE_INDEX)
    EXAMPLE = CASE_INDEX(CASE_NUMBER);
    WEIGHTS_LCMV = RESULTS.TEST_SET.WEIGHTS(EXAMPLE, :).';
    WEIGHTS_FCNN = RESULTS.WEIGHTS_FCNN(EXAMPLE, :).';
    TITLE_TEXT = sprintf(['%s test pair: \\theta_d = %g deg, \\theta_i = %g deg ' ...
        '| FCNN null depth %.1f dB, weight NMSE %.1f dB'], lower(CASE_NAMES{CASE_NUMBER}), ...
        RESULTS.TEST_SET.INPUTS(EXAMPLE, 1), RESULTS.TEST_SET.INPUTS(EXAMPLE, 2), ...
        NULL_DEPTH_DB(EXAMPLE), RESULTS.METRICS.FCNN.WEIGHT_NMSE_DB(EXAMPLE));
    FIGURE_HANDLE = PLOT_WEIGHT_COMPARISON({WEIGHTS_LCMV, WEIGHTS_FCNN}, ...
        {'LCMV', 'FCNN'}, METHOD_COLORS, TITLE_TEXT);
    exportgraphics(FIGURE_HANDLE, fullfile(OUTPUT_FOLDER, ...
        ['FIG_WEIGHTS_' CASE_NAMES{CASE_NUMBER} '.png']), 'Resolution', 150);
    fprintf('%-6s pair: theta_d = %6.1f, theta_i = %6.1f deg, null %6.1f dB\n', ...
        CASE_NAMES{CASE_NUMBER}, RESULTS.TEST_SET.INPUTS(EXAMPLE, :), NULL_DEPTH_DB(EXAMPLE));
end
fprintf('Figures written to the folder: %s\n', OUTPUT_FOLDER);
