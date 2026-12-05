%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%                                                                         %
%     *** Export the trained step-3 FCNN for the web interface ***        %
%                                                                         %
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% Description: read one of the networks trained by                       %
%              MAIN_FCNN_LCMV_NON_UNIFORM and save it, with the fixed    %
%              scenario, as plain matrices in one MAT file. The web      %
%              interface (INTERFACE/backend) reads this file and runs    %
%              the same encoding, forward pass and rescaling as          %
%              PREDICT_FCNN_WEIGHTS, without MATLAB.                     %
%                                                                         %
% Requires:    OUTPUT/FCNN_RESULTS.mat, written by                       %
%              MAIN_FCNN_LCMV_NON_UNIFORM.                                %
% Writes:      INTERFACE/backend/model/FCNN_STEP3_MODEL.mat              %
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

clearvars;
clc;

%% .. INPUT PARAMETERS ..
RESULTS_FILE = fullfile('OUTPUT', 'FCNN_RESULTS.mat');
EXPORT_FOLDER = fullfile('..', 'INTERFACE', 'backend', 'model');
EXPORT_FILE = 'FCNN_STEP3_MODEL.mat';
EXPORTED_MODEL_INDEX = 2;           % 1: FCNN-MSE, 2: FCNN-PHYSICS

%% .. Load the trained networks and the fixed scenario ..
if ~isfile(RESULTS_FILE)
    error('File %s not found: run MAIN_FCNN_LCMV_NON_UNIFORM first.', RESULTS_FILE);
end
RESULTS = load(RESULTS_FILE, 'MODELS', 'MODEL_NAMES', 'PARAMETERS');
FCNN = RESULTS.MODELS{EXPORTED_MODEL_INDEX};
PARAMETERS = RESULTS.PARAMETERS;

%% .. Build the export structure (plain matrices, one field per layer) ..
MODEL = struct();
MODEL.MODEL_NAME = sprintf('Step 3 %s (MATLAB, non-uniform array, 1 to %d jammers)', ...
    RESULTS.MODEL_NAMES{EXPORTED_MODEL_INDEX}, FCNN.MAX_NUM_JAMMERS);
MODEL.INPUT_ENCODING = FCNN.INPUT_ENCODING;   % ENCODE_FCNN_INPUTS (phases use the centered positions)
MODEL.RESCALE_TO_DESIRED = 1;            % W = u / conj(u'' a(THETA_DES))
MODEL.ACTIVATION = FCNN.ACTIVATION;
MODEL.LAYER_SIZES = FCNN.LAYER_SIZES;
MODEL.NUM_LAYERS = numel(FCNN.LAYER_WEIGHTS);
for LAYER_INDEX = 1:MODEL.NUM_LAYERS
    MODEL.(sprintf('WEIGHTS_%d', LAYER_INDEX)) = FCNN.LAYER_WEIGHTS{LAYER_INDEX};
    MODEL.(sprintf('BIASES_%d', LAYER_INDEX)) = FCNN.LAYER_BIASES{LAYER_INDEX};
end
MODEL.INPUT_MEAN = FCNN.INPUT_MEAN;
MODEL.INPUT_STD = FCNN.INPUT_STD;
MODEL.OUTPUT_MEAN = FCNN.OUTPUT_MEAN;
MODEL.OUTPUT_STD = FCNN.OUTPUT_STD;

% .. Fixed scenario the network was trained on ..
MODEL.ARRAY_GEOMETRY = 'non_uniform';
MODEL.ELEMENT_POSITIONS_WL = PARAMETERS.ELEMENT_POSITIONS_WL;  % [wavelengths], array centered by the reader
MODEL.NUM_ELEMENT_X = numel(PARAMETERS.ELEMENT_POSITIONS_WL);
MODEL.FREQUENCY_HZ = PARAMETERS.FREQUENCY_HZ;
MODEL.PHI_DEG = PARAMETERS.PHI_DEG;
MODEL.SIGNAL_POWER = PARAMETERS.SIGNAL_POWER;
MODEL.NOISE_POWER = PARAMETERS.NOISE_POWER;
MODEL.INT_POWER = PARAMETERS.INT_POWER;
MODEL.DIAGONAL_LOADING = PARAMETERS.DIAGONAL_LOADING;
MODEL.THETA_MIN_DEG = PARAMETERS.THETA_MIN_DEG;
MODEL.THETA_MAX_DEG = PARAMETERS.THETA_MAX_DEG;
MODEL.MIN_SEPARATION_DEG = PARAMETERS.MIN_SEPARATION_DEG;
MODEL.MAX_NUM_JAMMERS = FCNN.MAX_NUM_JAMMERS;

% .. Training information, shown by the interface ..
MODEL.NUM_PARAMETERS = FCNN.NUM_PARAMETERS;
MODEL.BEST_EPOCH = FCNN.BEST_EPOCH;
MODEL.BEST_VALID_LOSS = FCNN.BEST_VALID_LOSS;
MODEL.PHYSICS_WEIGHT = FCNN.PHYSICS_WEIGHT;

%% .. Write the MAT file (version 7, readable from Python) ..
if ~exist(EXPORT_FOLDER, 'dir')
    mkdir(EXPORT_FOLDER);
end
save(fullfile(EXPORT_FOLDER, EXPORT_FILE), '-struct', 'MODEL', '-v7');
fprintf('Model exported to: %s\n', fullfile(EXPORT_FOLDER, EXPORT_FILE));
