%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%                                                                         %
%  *** FCNN - Learning the LCMV Beamformer, Non-Uniform Array ***         %
%                              (Step 3)                                   %
%                                                                         %
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% Description: a fully connected neural network (FCNN) is trained to      %
%              predict the complex LCMV excitation weights of a linear    %
%              array from the desired signal direction and the directions %
%              of a variable number of jammers (1 to MAX_NUM_JAMMERS).    %
%              Same method as step 2, but the 8 elements are NOT equally  %
%              spaced: the array is twice as long (7 lambda), so its      %
%              beam is twice as narrow, without grating lobes. Jammers    %
%              can therefore be much closer to the user (4 deg instead of %
%              8 deg). The positions come from OPTIMIZE_ELEMENT_POSITIONS.%
%              On this long array the weights change quickly with the     %
%              angle, so the network also receives the steering-vector    %
%              phases of every direction (see ENCODE_FCNN_INPUTS).        %
%                                                                         %
% Workflow:    1) generate random scenarios and their LCMV weights;      %
%              2) split them into training, validation and test sets,    %
%                 per number of jammers (test scenarios never used in    %
%                 training);                                              %
%              3) train two networks with the same architecture:          %
%                 - FCNN-MSE     : imitation of LCMV only;                %
%                 - FCNN-PHYSICS : imitation + a term that penalizes the  %
%                                  response toward the jammers;           %
%              4) compare both networks with LCMV on the test set, for    %
%                 each number of jammers: null depth toward the jammers,  %
%                 output SINR, weight error, computation time.            %
%                                                                         %
% Geometry:    elements along x; broadside direction along +z.            %
% Angles:      theta measured from +z; phi from +x toward +y.             %
% Requires:    base MATLAB only (no toolbox).                             %
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

clearvars;
close all;
clc;

%% .. INPUT PARAMETERS ..
% .. Array geometry: non-uniform linear array, 8 elements along x ..
% Positions [wavelengths] from OPTIMIZE_ELEMENT_POSITIONS (length 7 lambda,
% neighbours at least 0.5 lambda apart). Centered on the origin in the code.
ELEMENT_POSITIONS_WL = [0 0.5 1.66 2.22 3.93 5.12 6.23 7];

% .. Operating frequency (kept fixed) ..
FREQUENCY_HZ = 3.0e9;

% .. Signal scenario (kept fixed, same as step 1) ..
PHI_DEG = 0;                        % Azimuth of all directions [deg]
SIGNAL_POWER = 1.0;                 % Desired signal power (SINR metric only)
NOISE_POWER = 1.0;                  % Noise power
INT_POWER = 100;                    % Power of each jammer, relative to noise
DIAGONAL_LOADING = 1.0e-3;          % Fraction of mean covariance diagonal

% .. Dataset ..
MAX_NUM_JAMMERS = 4;                % Scenarios with 1 to MAX_NUM_JAMMERS jammers
NUM_SCENARIOS_PER_K = 30000;        % Random scenarios for each number of jammers
THETA_MIN_DEG = -60;                % Smallest direction [deg]
THETA_MAX_DEG = 60;                 % Largest direction [deg]
MIN_SEPARATION_DEG = 4;             % Minimum gap between any two directions [deg]
TRAIN_FRACTION = 0.80;              % Fraction of scenarios for training
VALID_FRACTION = 0.10;              % Fraction for validation (rest: test)
RANDOM_SEED = 1;                    % Seed for the scenarios, split and training

% .. FCNN inputs ..
% 'steering_slots': sin, cos and steering-vector phases of each direction
% (see ENCODE_FCNN_INPUTS); 'sincos_slots': sin and cos only, as in step 2.
INPUT_ENCODING = 'steering_slots';

% .. FCNN architecture and training (same for both networks) ..
HIDDEN_LAYER_SIZES = [512 512 512 512]; % Neurons per hidden layer
ACTIVATION = 'silu';                % Hidden activation: 'silu', 'tanh' or 'relu'
LEARNING_RATE = 1.0e-3;             % Initial AdamW learning rate
FINAL_LEARNING_RATE = 1.0e-5;       % Learning rate at the last epoch (cosine)
WEIGHT_DECAY = 1.0e-4;              % AdamW weight decay
BATCH_SIZE = 256;                   % Mini-batch size
MAX_EPOCHS = 200;                   % Maximum number of epochs
VALIDATION_PATIENCE = 20;           % Early stopping patience [epochs]
VERBOSE = true;                     % Print the training progress

% .. The two networks: weight of the physics term in the loss ..
MODEL_NAMES = {'FCNN-MSE', 'FCNN-PHYSICS'};
MODEL_TAGS = {'FCNN_MSE', 'FCNN_PHYSICS'};
PHYSICS_WEIGHTS = [0, 1];           % 0: imitation only; 1: imitation + nulls
TIMED_MODEL_INDEX = 2;              % Network used for the timing and pattern plots

% .. Performance criteria ..
GAIN_TOLERANCE_DB = 0.5;            % Accepted |desired gain| error [dB]
NULL_DEPTH_TARGET_DB = -40;         % Required depth of the worst null [dB]
NUM_TIMING_EXAMPLES = 500;          % Test scenarios per K for the timing

% .. Angular samples for the pattern plots ..
THETA_MIN_PLOT_DEG = -90;
THETA_MAX_PLOT_DEG = 90;
NUM_SAMPLE_THETA = 721;
MIN_PATTERN_DB = -80;

% .. Output controls ..
WRITE_OUTPUT = true;
SAVE_FIGURES = true;
OUTPUT_FOLDER = 'OUTPUT';
FILENAME_OUT_SUMMARY = 'FCNN_SUMMARY.txt';
FILENAME_OUT_TEST = 'FCNN_TEST.dat';
FILENAME_OUT_MAT = 'FCNN_RESULTS.mat';

%% .. Generate the array geometry ..
[X_POSITIONS_M, Y_POSITIONS_M] = GENERATE_NON_UNIFORM_ARRAY_GEOMETRY( ...
    ELEMENT_POSITIONS_WL, FREQUENCY_HZ);

%% .. Generate the dataset with the reference LCMV beamformer ..
fprintf('Generating the LCMV dataset...\n');
DATASET = GENERATE_MULTI_JAMMER_DATASET( ...
    X_POSITIONS_M, Y_POSITIONS_M, FREQUENCY_HZ, PHI_DEG, ...
    NOISE_POWER, INT_POWER, DIAGONAL_LOADING, ...
    MAX_NUM_JAMMERS, NUM_SCENARIOS_PER_K, ...
    THETA_MIN_DEG, THETA_MAX_DEG, MIN_SEPARATION_DEG, RANDOM_SEED, INPUT_ENCODING);
fprintf('  %d scenarios generated.\n', DATASET.NUM_EXAMPLES);

%% .. Split into training, validation and test sets (per number of jammers) ..
[TRAIN_SET, VALID_SET, TEST_SET] = SPLIT_MULTI_JAMMER_DATASET( ...
    DATASET, TRAIN_FRACTION, VALID_FRACTION, RANDOM_SEED);

%% .. Train the networks ..
MODELS = cell(1, numel(MODEL_NAMES));
for MODEL_INDEX = 1:numel(MODEL_NAMES)
    fprintf('Training %s (physics weight %g)...\n', MODEL_NAMES{MODEL_INDEX}, ...
        PHYSICS_WEIGHTS(MODEL_INDEX));
    MODELS{MODEL_INDEX} = TRAIN_FCNN_MODEL(TRAIN_SET, VALID_SET, ...
        HIDDEN_LAYER_SIZES, ACTIVATION, LEARNING_RATE, FINAL_LEARNING_RATE, ...
        WEIGHT_DECAY, BATCH_SIZE, MAX_EPOCHS, VALIDATION_PATIENCE, ...
        PHYSICS_WEIGHTS(MODEL_INDEX), RANDOM_SEED, VERBOSE);
    MODELS{MODEL_INDEX}.INPUT_ENCODING = INPUT_ENCODING;
end

%% .. Predict the weights of the test scenarios ..
WEIGHTS_MODELS = cell(1, numel(MODELS));
for MODEL_INDEX = 1:numel(MODELS)
    WEIGHTS_MODELS{MODEL_INDEX} = PREDICT_FCNN_WEIGHTS(MODELS{MODEL_INDEX}, ...
        TEST_SET.THETA_DES_DEG, TEST_SET.THETA_INT_DEG, ...
        X_POSITIONS_M, Y_POSITIONS_M, FREQUENCY_HZ, PHI_DEG);
end

%% .. Compare the networks and LCMV on the test set ..
[METRICS, SUMMARY] = EVALUATE_MULTI_JAMMER_PERFORMANCE( ...
    TEST_SET, WEIGHTS_MODELS, MODEL_TAGS, ...
    X_POSITIONS_M, Y_POSITIONS_M, FREQUENCY_HZ, PHI_DEG, ...
    SIGNAL_POWER, NOISE_POWER, INT_POWER, ...
    GAIN_TOLERANCE_DB, NULL_DEPTH_TARGET_DB);

TIMING = MEASURE_COMPUTATION_TIME(MODELS{TIMED_MODEL_INDEX}, TEST_SET, ...
    X_POSITIONS_M, Y_POSITIONS_M, FREQUENCY_HZ, PHI_DEG, ...
    NOISE_POWER, INT_POWER, DIAGONAL_LOADING, NUM_TIMING_EXAMPLES);

%% .. Display results ..
PARAMETERS = struct('ELEMENT_POSITIONS_WL', ELEMENT_POSITIONS_WL, ...
    'FREQUENCY_HZ', FREQUENCY_HZ, 'PHI_DEG', PHI_DEG, ...
    'SIGNAL_POWER', SIGNAL_POWER, 'NOISE_POWER', NOISE_POWER, ...
    'INT_POWER', INT_POWER, 'DIAGONAL_LOADING', DIAGONAL_LOADING, ...
    'MAX_NUM_JAMMERS', MAX_NUM_JAMMERS, 'NUM_SCENARIOS_PER_K', NUM_SCENARIOS_PER_K, ...
    'THETA_MIN_DEG', THETA_MIN_DEG, 'THETA_MAX_DEG', THETA_MAX_DEG, ...
    'MIN_SEPARATION_DEG', MIN_SEPARATION_DEG, 'RANDOM_SEED', RANDOM_SEED, ...
    'BATCH_SIZE', BATCH_SIZE, 'LEARNING_RATE', LEARNING_RATE, ...
    'FINAL_LEARNING_RATE', FINAL_LEARNING_RATE, 'WEIGHT_DECAY', WEIGHT_DECAY, ...
    'MAX_EPOCHS', MAX_EPOCHS, 'VALIDATION_PATIENCE', VALIDATION_PATIENCE, ...
    'GAIN_TOLERANCE_DB', GAIN_TOLERANCE_DB, ...
    'NULL_DEPTH_TARGET_DB', NULL_DEPTH_TARGET_DB, 'INPUT_ENCODING', INPUT_ENCODING);

PRINT_MULTI_JAMMER_SUMMARY(1, PARAMETERS, DATASET, TRAIN_SET, VALID_SET, ...
    TEST_SET, MODELS, MODEL_TAGS, MODEL_NAMES, SUMMARY, TIMING, TIMED_MODEL_INDEX);

[FIGURE_HANDLES, FIGURE_NAMES] = PLOT_MULTI_JAMMER_RESULTS(MODELS, ...
    MODEL_TAGS, MODEL_NAMES, TEST_SET, WEIGHTS_MODELS, METRICS, SUMMARY, ...
    X_POSITIONS_M, Y_POSITIONS_M, FREQUENCY_HZ, PHI_DEG, THETA_MIN_PLOT_DEG, ...
    THETA_MAX_PLOT_DEG, NUM_SAMPLE_THETA, MIN_PATTERN_DB, NULL_DEPTH_TARGET_DB, ...
    TIMED_MODEL_INDEX);

%% .. Write the output files ..
if WRITE_OUTPUT
    WRITE_MULTI_JAMMER_OUTPUT(OUTPUT_FOLDER, FILENAME_OUT_SUMMARY, ...
        FILENAME_OUT_TEST, FILENAME_OUT_MAT, PARAMETERS, DATASET, TRAIN_SET, ...
        VALID_SET, TEST_SET, MODELS, MODEL_TAGS, MODEL_NAMES, WEIGHTS_MODELS, ...
        METRICS, SUMMARY, TIMING, TIMED_MODEL_INDEX, ...
        FIGURE_HANDLES, FIGURE_NAMES, SAVE_FIGURES);
    fprintf('Outputs written to the folder: %s\n', OUTPUT_FOLDER);
end
