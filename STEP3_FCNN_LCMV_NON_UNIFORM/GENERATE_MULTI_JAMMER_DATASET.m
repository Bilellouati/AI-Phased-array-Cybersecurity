function DATASET = GENERATE_MULTI_JAMMER_DATASET( ...
    X_POSITIONS_M, Y_POSITIONS_M, FREQUENCY_HZ, PHI_DEG, ...
    NOISE_POWER, INT_POWER, DIAGONAL_LOADING, ...
    MAX_NUM_JAMMERS, NUM_SCENARIOS_PER_K, ...
    THETA_MIN_DEG, THETA_MAX_DEG, MIN_SEPARATION_DEG, RANDOM_SEED, INPUT_ENCODING)
% Build the multi-jammer dataset by running the reference LCMV beamformer
% on random scenarios with 1 to MAX_NUM_JAMMERS jammers.
%
% Each scenario has one desired direction and K jammer directions, drawn
% uniformly (continuous angles) in [THETA_MIN_DEG, THETA_MAX_DEG]. A draw is
% kept only if ANY two directions (desired one included) are at least
% MIN_SEPARATION_DEG apart. All jammers have the same power INT_POWER.
%
% For each scenario:
%   - the covariance matrix contains noise plus the K jammers;
%   - the LCMV constraints are unit response at THETA_DES and one null at
%     each jammer direction.
%
% NETWORK TARGETS
%   The LCMV weight norm grows quickly when directions get close. The
%   targets are therefore the NORMALIZED weights W / ||W||. Because the LCMV
%   constraint gives W' a(THETA_DES) = 1 (real and positive), the phase
%   reference is the same for every example. After prediction, the weights
%   are rescaled so that the response toward THETA_DES is exactly 1.
%
% OUTPUT FIELDS (M = MAX_NUM_JAMMERS * NUM_SCENARIOS_PER_K examples)
%   THETA_DES_DEG    [M x 1]      desired direction
%   THETA_INT_DEG    [M x KMAX]   jammer directions, sorted, NaN if absent
%   NUM_JAMMERS      [M x 1]      number of jammers K
%   WEIGHTS          [M x N]      complex LCMV weights
%   WEIGHT_NORM      [M x 1]      ||WEIGHTS||
%   INPUTS           [M x ...]    network inputs (ENCODE_FCNN_INPUTS, INPUT_ENCODING)
%   INPUT_ENCODING   name of the input encoding
%   OUTPUTS          [M x 2N]     [real(W/||W||), imag(W/||W||)]
%   JAMMER_STEERING  [M x N x KMAX]  steering vectors of the jammers
%                                    (zero if absent), for the physics loss

RANDOM_STREAM = RandStream('mt19937ar', 'Seed', RANDOM_SEED);
NUM_EXAMPLES = MAX_NUM_JAMMERS * NUM_SCENARIOS_PER_K;
NUM_ELEMENTS = numel(X_POSITIONS_M);

THETA_DES_DEG = zeros(NUM_EXAMPLES, 1);
THETA_INT_DEG = nan(NUM_EXAMPLES, MAX_NUM_JAMMERS);
NUM_JAMMERS = zeros(NUM_EXAMPLES, 1);
WEIGHTS = complex(zeros(NUM_EXAMPLES, NUM_ELEMENTS));
JAMMER_STEERING = complex(zeros(NUM_EXAMPLES, NUM_ELEMENTS, MAX_NUM_JAMMERS, 'single'));

%% .. Draw the scenarios and run LCMV ..
EXAMPLE_INDEX = 0;
for NUM_JAM = 1:MAX_NUM_JAMMERS
    for SCENARIO_INDEX = 1:NUM_SCENARIOS_PER_K
        % .. Random directions with the minimum separation ..
        while true
            ANGLES_DEG = THETA_MIN_DEG + (THETA_MAX_DEG - THETA_MIN_DEG) * ...
                rand(RANDOM_STREAM, 1, NUM_JAM + 1);
            if min(diff(sort(ANGLES_DEG))) >= MIN_SEPARATION_DEG
                break;
            end
        end
        THETA_DES = ANGLES_DEG(1);
        THETA_INT = sort(ANGLES_DEG(2:end));

        % .. Covariance: noise + the K jammers ..
        COVARIANCE_MATRIX = COMPUTE_LCMV_COVARIANCE( ...
            X_POSITIONS_M, Y_POSITIONS_M, FREQUENCY_HZ, NOISE_POWER, ...
            THETA_INT, PHI_DEG*ones(1, NUM_JAM), INT_POWER*ones(1, NUM_JAM), ...
            DIAGONAL_LOADING);

        % .. LCMV weights: unit response at THETA_DES, null at each jammer ..
        WEIGHTS_EXAMPLE = COMPUTE_LCMV_WEIGHTS( ...
            X_POSITIONS_M, Y_POSITIONS_M, FREQUENCY_HZ, ...
            THETA_DES, PHI_DEG, THETA_INT, PHI_DEG*ones(1, NUM_JAM), ...
            COVARIANCE_MATRIX);

        EXAMPLE_INDEX = EXAMPLE_INDEX + 1;
        THETA_DES_DEG(EXAMPLE_INDEX) = THETA_DES;
        THETA_INT_DEG(EXAMPLE_INDEX, 1:NUM_JAM) = THETA_INT;
        NUM_JAMMERS(EXAMPLE_INDEX) = NUM_JAM;
        WEIGHTS(EXAMPLE_INDEX, :) = WEIGHTS_EXAMPLE.';
        for JAMMER_INDEX = 1:NUM_JAM
            JAMMER_STEERING(EXAMPLE_INDEX, :, JAMMER_INDEX) = ...
                COMPUTE_LCMV_STEERING_VECTOR(X_POSITIONS_M, Y_POSITIONS_M, ...
                FREQUENCY_HZ, THETA_INT(JAMMER_INDEX), PHI_DEG).';
        end
    end
end

%% .. Network inputs and targets ..
WEIGHT_NORM = sqrt(sum(abs(WEIGHTS).^2, 2));
WEIGHTS_NORMALIZED = WEIGHTS ./ WEIGHT_NORM;

DATASET.THETA_DES_DEG = THETA_DES_DEG;
DATASET.THETA_INT_DEG = THETA_INT_DEG;
DATASET.NUM_JAMMERS = NUM_JAMMERS;
DATASET.WEIGHTS = WEIGHTS;
DATASET.WEIGHT_NORM = WEIGHT_NORM;
X_POSITIONS_WL = X_POSITIONS_M * FREQUENCY_HZ / 299792458;
DATASET.INPUTS = ENCODE_FCNN_INPUTS(THETA_DES_DEG, THETA_INT_DEG, MAX_NUM_JAMMERS, ...
    INPUT_ENCODING, X_POSITIONS_WL);
DATASET.INPUT_ENCODING = INPUT_ENCODING;
DATASET.OUTPUTS = [real(WEIGHTS_NORMALIZED), imag(WEIGHTS_NORMALIZED)];
DATASET.JAMMER_STEERING = JAMMER_STEERING;
DATASET.NUM_EXAMPLES = NUM_EXAMPLES;
DATASET.NUM_ELEMENTS = NUM_ELEMENTS;
DATASET.MAX_NUM_JAMMERS = MAX_NUM_JAMMERS;
end
