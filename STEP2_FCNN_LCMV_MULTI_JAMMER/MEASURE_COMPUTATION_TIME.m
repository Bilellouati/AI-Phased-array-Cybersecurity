function TIMING = MEASURE_COMPUTATION_TIME(FCNN, TEST_SET, ...
    X_POSITIONS_M, Y_POSITIONS_M, FREQUENCY_HZ, PHI_DEG, ...
    NOISE_POWER, INT_POWER, DIAGONAL_LOADING, NUM_TIMING_EXAMPLES)
% Measure, for each number of jammers K, the average time needed to obtain
% the weights of one scenario:
% - LCMV : covariance construction + constrained linear solve;
% - FCNN : encoding + forward pass + rescaling, either scenario by
%          scenario (online use) or for all scenarios at once (batch use).
% Up to NUM_TIMING_EXAMPLES test scenarios are used per K.
% Times are given in microseconds; TIMING(K) holds the results for K jammers.

% .. Warm-up (first calls include MATLAB compilation overhead) ..
WARMUP_COVARIANCE = COMPUTE_LCMV_COVARIANCE(X_POSITIONS_M, Y_POSITIONS_M, ...
    FREQUENCY_HZ, NOISE_POWER, TEST_SET.THETA_INT_DEG(1, 1), PHI_DEG, ...
    INT_POWER, DIAGONAL_LOADING);
COMPUTE_LCMV_WEIGHTS(X_POSITIONS_M, Y_POSITIONS_M, FREQUENCY_HZ, ...
    TEST_SET.THETA_DES_DEG(1), PHI_DEG, TEST_SET.THETA_INT_DEG(1, 1), PHI_DEG, ...
    WARMUP_COVARIANCE);
PREDICT_FCNN_WEIGHTS(FCNN, TEST_SET.THETA_DES_DEG(1), TEST_SET.THETA_INT_DEG(1, 1), ...
    X_POSITIONS_M, Y_POSITIONS_M, FREQUENCY_HZ, PHI_DEG);

for NUM_JAM = 1:TEST_SET.MAX_NUM_JAMMERS
    INDEX = find(TEST_SET.NUM_JAMMERS == NUM_JAM, NUM_TIMING_EXAMPLES);
    NUM_EXAMPLES = numel(INDEX);
    THETA_DES = TEST_SET.THETA_DES_DEG(INDEX);
    THETA_INT = TEST_SET.THETA_INT_DEG(INDEX, 1:NUM_JAM);

    % .. LCMV, scenario by scenario ..
    LCMV_TIMER = tic;
    for EXAMPLE_INDEX = 1:NUM_EXAMPLES
        COVARIANCE_MATRIX = COMPUTE_LCMV_COVARIANCE( ...
            X_POSITIONS_M, Y_POSITIONS_M, FREQUENCY_HZ, NOISE_POWER, ...
            THETA_INT(EXAMPLE_INDEX, :), PHI_DEG*ones(1, NUM_JAM), ...
            INT_POWER*ones(1, NUM_JAM), DIAGONAL_LOADING);
        COMPUTE_LCMV_WEIGHTS(X_POSITIONS_M, Y_POSITIONS_M, FREQUENCY_HZ, ...
            THETA_DES(EXAMPLE_INDEX), PHI_DEG, THETA_INT(EXAMPLE_INDEX, :), ...
            PHI_DEG*ones(1, NUM_JAM), COVARIANCE_MATRIX);
    end
    TIMING(NUM_JAM).LCMV_PER_EXAMPLE_US = 1e6*toc(LCMV_TIMER)/NUM_EXAMPLES; %#ok<AGROW>

    % .. FCNN, scenario by scenario ..
    FCNN_TIMER = tic;
    for EXAMPLE_INDEX = 1:NUM_EXAMPLES
        PREDICT_FCNN_WEIGHTS(FCNN, THETA_DES(EXAMPLE_INDEX), ...
            THETA_INT(EXAMPLE_INDEX, :), X_POSITIONS_M, Y_POSITIONS_M, ...
            FREQUENCY_HZ, PHI_DEG);
    end
    TIMING(NUM_JAM).FCNN_PER_EXAMPLE_US = 1e6*toc(FCNN_TIMER)/NUM_EXAMPLES;

    % .. FCNN, all scenarios in one batch ..
    BATCH_TIMER = tic;
    PREDICT_FCNN_WEIGHTS(FCNN, THETA_DES, THETA_INT, X_POSITIONS_M, ...
        Y_POSITIONS_M, FREQUENCY_HZ, PHI_DEG);
    TIMING(NUM_JAM).FCNN_BATCH_PER_EXAMPLE_US = 1e6*toc(BATCH_TIMER)/NUM_EXAMPLES;
    TIMING(NUM_JAM).NUM_EXAMPLES = NUM_EXAMPLES;
end
end
