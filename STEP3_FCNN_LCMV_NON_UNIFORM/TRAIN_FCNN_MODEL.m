function FCNN = TRAIN_FCNN_MODEL(TRAIN_SET, VALID_SET, ...
    HIDDEN_LAYER_SIZES, ACTIVATION, LEARNING_RATE, FINAL_LEARNING_RATE, ...
    WEIGHT_DECAY, BATCH_SIZE, MAX_EPOCHS, VALIDATION_PATIENCE, ...
    PHYSICS_WEIGHT, RANDOM_SEED, VERBOSE)
% Train a fully connected neural network (FCNN) that maps the encoded
% scenario (desired direction + up to KMAX jammers) to the 2N real outputs
% [real(W/||W||), imag(W/||W||)].
%
% Implementation (base MATLAB only, no toolbox required):
% - inputs and outputs are standardized with training-set statistics;
% - loss: COMPUTE_FCNN_LOSS, i.e. mean squared error on the standardized
%   outputs + PHYSICS_WEIGHT * mean |u' a(THETA_J)|^2 over the jammers
%   (PHYSICS_WEIGHT = 0: pure imitation of LCMV);
% - optimizer: Adam with decoupled weight decay (AdamW) and mini-batches;
%   the learning rate follows a cosine decay from LEARNING_RATE to
%   FINAL_LEARNING_RATE over MAX_EPOCHS;
% - early stopping: the validation loss is computed after every epoch;
%   training stops when it has not improved for VALIDATION_PATIENCE epochs,
%   and the parameters with the lowest validation loss are kept;
% - computations in single precision (faster), results stored in double.

%% .. Standardization (statistics from the training set only) ..
INPUT_MEAN = mean(TRAIN_SET.INPUTS, 1);
INPUT_STD = std(TRAIN_SET.INPUTS, 0, 1);
OUTPUT_MEAN = mean(TRAIN_SET.OUTPUTS, 1);
OUTPUT_STD = std(TRAIN_SET.OUTPUTS, 0, 1);
INPUT_STD(INPUT_STD == 0) = 1;
OUTPUT_STD(OUTPUT_STD == 0) = 1;

TRAIN_INPUTS = single((TRAIN_SET.INPUTS - INPUT_MEAN) ./ INPUT_STD);
TRAIN_TARGETS = single((TRAIN_SET.OUTPUTS - OUTPUT_MEAN) ./ OUTPUT_STD);
VALID_INPUTS = single((VALID_SET.INPUTS - INPUT_MEAN) ./ INPUT_STD);
VALID_TARGETS = single((VALID_SET.OUTPUTS - OUTPUT_MEAN) ./ OUTPUT_STD);
TRAIN_STEERING = single(TRAIN_SET.JAMMER_STEERING);
VALID_STEERING = single(VALID_SET.JAMMER_STEERING);
OUTPUT_MEAN_SINGLE = single(OUTPUT_MEAN);
OUTPUT_STD_SINGLE = single(OUTPUT_STD);

%% .. Network initialization (Glorot uniform, zero biases) ..
RANDOM_STREAM = RandStream('mt19937ar', 'Seed', RANDOM_SEED);
LAYER_SIZES = [size(TRAIN_INPUTS, 2), HIDDEN_LAYER_SIZES(:).', ...
    size(TRAIN_TARGETS, 2)];
NUM_LAYERS = numel(LAYER_SIZES) - 1;
LAYER_WEIGHTS = cell(NUM_LAYERS, 1);
LAYER_BIASES = cell(NUM_LAYERS, 1);
for LAYER_INDEX = 1:NUM_LAYERS
    FAN_IN = LAYER_SIZES(LAYER_INDEX);
    FAN_OUT = LAYER_SIZES(LAYER_INDEX+1);
    INIT_LIMIT = sqrt(6/(FAN_IN + FAN_OUT));
    LAYER_WEIGHTS{LAYER_INDEX} = single(INIT_LIMIT * ...
        (2*rand(RANDOM_STREAM, FAN_IN, FAN_OUT) - 1));
    LAYER_BIASES{LAYER_INDEX} = zeros(1, FAN_OUT, 'single');
end

%% .. Adam optimizer state ..
ADAM_BETA1 = 0.9;
ADAM_BETA2 = 0.999;
ADAM_EPSILON = 1e-8;
MOMENT1_W = cellfun(@(W) zeros(size(W), 'single'), LAYER_WEIGHTS, 'UniformOutput', false);
MOMENT2_W = MOMENT1_W;
MOMENT1_B = cellfun(@(B) zeros(size(B), 'single'), LAYER_BIASES, 'UniformOutput', false);
MOMENT2_B = MOMENT1_B;
ADAM_STEP = 0;

%% .. Training loop ..
NUM_TRAIN = size(TRAIN_INPUTS, 1);
NUM_BATCHES = ceil(NUM_TRAIN / BATCH_SIZE);
HISTORY_TRAIN_LOSS = zeros(MAX_EPOCHS, 1);
HISTORY_VALID_LOSS = zeros(MAX_EPOCHS, 1);
HISTORY_VALID_MSE = zeros(MAX_EPOCHS, 1);
HISTORY_VALID_PHYSICS = zeros(MAX_EPOCHS, 1);
HISTORY_LEARNING_RATE = zeros(MAX_EPOCHS, 1);
BEST_VALID_LOSS = inf;
BEST_EPOCH = 0;
BEST_WEIGHTS = LAYER_WEIGHTS;
BEST_BIASES = LAYER_BIASES;
EPOCHS_WITHOUT_IMPROVEMENT = 0;

TRAINING_TIMER = tic;
for EPOCH = 1:MAX_EPOCHS
    CURRENT_RATE = FINAL_LEARNING_RATE + 0.5*(LEARNING_RATE - FINAL_LEARNING_RATE) * ...
        (1 + cos(pi*(EPOCH - 1)/max(MAX_EPOCHS - 1, 1)));
    SHUFFLE = randperm(RANDOM_STREAM, NUM_TRAIN);
    EPOCH_LOSS_SUM = 0;

    for BATCH_INDEX = 1:NUM_BATCHES
        BATCH = SHUFFLE((BATCH_INDEX-1)*BATCH_SIZE+1 : ...
            min(BATCH_INDEX*BATCH_SIZE, NUM_TRAIN));

        % .. Forward pass ..
        [BATCH_OUTPUTS, ACTIVATIONS, PRE_ACTIVATIONS] = FORWARD_FCNN_NETWORK( ...
            LAYER_WEIGHTS, LAYER_BIASES, TRAIN_INPUTS(BATCH, :), ACTIVATION);

        % .. Loss and its gradient with respect to the outputs ..
        [BATCH_LOSS, ~, ~, DELTA] = COMPUTE_FCNN_LOSS(BATCH_OUTPUTS, ...
            TRAIN_TARGETS(BATCH, :), TRAIN_STEERING(BATCH, :, :), ...
            OUTPUT_MEAN_SINGLE, OUTPUT_STD_SINGLE, PHYSICS_WEIGHT);
        EPOCH_LOSS_SUM = EPOCH_LOSS_SUM + double(BATCH_LOSS) * numel(BATCH);

        % .. Backward pass ..
        GRAD_W = cell(NUM_LAYERS, 1);
        GRAD_B = cell(NUM_LAYERS, 1);
        for LAYER_INDEX = NUM_LAYERS:-1:1
            GRAD_W{LAYER_INDEX} = ACTIVATIONS{LAYER_INDEX}.' * DELTA;
            GRAD_B{LAYER_INDEX} = sum(DELTA, 1);
            if LAYER_INDEX > 1
                DELTA = DELTA * LAYER_WEIGHTS{LAYER_INDEX}.';
                PRE_ACTIVATION = PRE_ACTIVATIONS{LAYER_INDEX-1};
                switch ACTIVATION
                    case 'silu'
                        SIGMOID = 1 ./ (1 + exp(-PRE_ACTIVATION));
                        DELTA = DELTA .* SIGMOID .* (1 + PRE_ACTIVATION .* (1 - SIGMOID));
                    case 'tanh'
                        DELTA = DELTA .* (1 - ACTIVATIONS{LAYER_INDEX}.^2);
                    case 'relu'
                        DELTA = DELTA .* (PRE_ACTIVATION > 0);
                end
            end
        end

        % .. AdamW update (weight decay on the weights, not on the biases) ..
        ADAM_STEP = ADAM_STEP + 1;
        BIAS_CORRECTION1 = 1 - ADAM_BETA1^ADAM_STEP;
        BIAS_CORRECTION2 = 1 - ADAM_BETA2^ADAM_STEP;
        for LAYER_INDEX = 1:NUM_LAYERS
            MOMENT1_W{LAYER_INDEX} = ADAM_BETA1*MOMENT1_W{LAYER_INDEX} + ...
                (1-ADAM_BETA1)*GRAD_W{LAYER_INDEX};
            MOMENT2_W{LAYER_INDEX} = ADAM_BETA2*MOMENT2_W{LAYER_INDEX} + ...
                (1-ADAM_BETA2)*GRAD_W{LAYER_INDEX}.^2;
            MOMENT1_B{LAYER_INDEX} = ADAM_BETA1*MOMENT1_B{LAYER_INDEX} + ...
                (1-ADAM_BETA1)*GRAD_B{LAYER_INDEX};
            MOMENT2_B{LAYER_INDEX} = ADAM_BETA2*MOMENT2_B{LAYER_INDEX} + ...
                (1-ADAM_BETA2)*GRAD_B{LAYER_INDEX}.^2;
            LAYER_WEIGHTS{LAYER_INDEX} = LAYER_WEIGHTS{LAYER_INDEX} * ...
                (1 - CURRENT_RATE*WEIGHT_DECAY) - ...
                CURRENT_RATE * (MOMENT1_W{LAYER_INDEX}/BIAS_CORRECTION1) ./ ...
                (sqrt(MOMENT2_W{LAYER_INDEX}/BIAS_CORRECTION2) + ADAM_EPSILON);
            LAYER_BIASES{LAYER_INDEX} = LAYER_BIASES{LAYER_INDEX} - ...
                CURRENT_RATE * (MOMENT1_B{LAYER_INDEX}/BIAS_CORRECTION1) ./ ...
                (sqrt(MOMENT2_B{LAYER_INDEX}/BIAS_CORRECTION2) + ADAM_EPSILON);
        end
    end

    % .. Losses at the end of the epoch ..
    VALID_OUTPUTS = FORWARD_FCNN_NETWORK(LAYER_WEIGHTS, LAYER_BIASES, ...
        VALID_INPUTS, ACTIVATION);
    [VALID_LOSS, VALID_MSE, VALID_PHYSICS] = COMPUTE_FCNN_LOSS(VALID_OUTPUTS, ...
        VALID_TARGETS, VALID_STEERING, OUTPUT_MEAN_SINGLE, OUTPUT_STD_SINGLE, ...
        PHYSICS_WEIGHT);
    if PHYSICS_WEIGHT == 0
        % .. physics term monitored only (not part of the loss) ..
        [~, ~, VALID_PHYSICS] = COMPUTE_FCNN_LOSS(VALID_OUTPUTS, ...
            VALID_TARGETS, VALID_STEERING, OUTPUT_MEAN_SINGLE, ...
            OUTPUT_STD_SINGLE, 1);
    end
    HISTORY_TRAIN_LOSS(EPOCH) = EPOCH_LOSS_SUM / NUM_TRAIN;
    HISTORY_VALID_LOSS(EPOCH) = double(VALID_LOSS);
    HISTORY_VALID_MSE(EPOCH) = double(VALID_MSE);
    HISTORY_VALID_PHYSICS(EPOCH) = double(VALID_PHYSICS);
    HISTORY_LEARNING_RATE(EPOCH) = CURRENT_RATE;

    % .. Early stopping on the validation loss ..
    if VALID_LOSS < BEST_VALID_LOSS
        BEST_VALID_LOSS = double(VALID_LOSS);
        BEST_EPOCH = EPOCH;
        BEST_WEIGHTS = LAYER_WEIGHTS;
        BEST_BIASES = LAYER_BIASES;
        EPOCHS_WITHOUT_IMPROVEMENT = 0;
    else
        EPOCHS_WITHOUT_IMPROVEMENT = EPOCHS_WITHOUT_IMPROVEMENT + 1;
    end

    if VERBOSE && (EPOCH == 1 || mod(EPOCH, 5) == 0)
        fprintf(['  Epoch %4d | train loss %.3e | valid loss %.3e ' ...
            '(MSE %.3e, physics %.3e) | lr %.1e | %.0f s\n'], EPOCH, ...
            HISTORY_TRAIN_LOSS(EPOCH), VALID_LOSS, VALID_MSE, VALID_PHYSICS, ...
            CURRENT_RATE, toc(TRAINING_TIMER));
    end
    if EPOCHS_WITHOUT_IMPROVEMENT >= VALIDATION_PATIENCE
        break;
    end
end
TRAINING_TIME_S = toc(TRAINING_TIMER);

%% .. Store the trained network (best validation epoch, double precision) ..
FCNN.LAYER_WEIGHTS = cellfun(@double, BEST_WEIGHTS, 'UniformOutput', false);
FCNN.LAYER_BIASES = cellfun(@double, BEST_BIASES, 'UniformOutput', false);
FCNN.ACTIVATION = ACTIVATION;
FCNN.LAYER_SIZES = LAYER_SIZES;
FCNN.INPUT_MEAN = INPUT_MEAN;
FCNN.INPUT_STD = INPUT_STD;
FCNN.OUTPUT_MEAN = OUTPUT_MEAN;
FCNN.OUTPUT_STD = OUTPUT_STD;
FCNN.MAX_NUM_JAMMERS = TRAIN_SET.MAX_NUM_JAMMERS;
FCNN.PHYSICS_WEIGHT = PHYSICS_WEIGHT;
FCNN.NUM_PARAMETERS = sum(cellfun(@numel, BEST_WEIGHTS)) + ...
    sum(cellfun(@numel, BEST_BIASES));
FCNN.BEST_EPOCH = BEST_EPOCH;
FCNN.NUM_EPOCHS_RUN = EPOCH;
FCNN.BEST_VALID_LOSS = BEST_VALID_LOSS;
FCNN.TRAINING_TIME_S = TRAINING_TIME_S;
FCNN.HISTORY.EPOCH = (1:EPOCH).';
FCNN.HISTORY.TRAIN_LOSS = HISTORY_TRAIN_LOSS(1:EPOCH);
FCNN.HISTORY.VALID_LOSS = HISTORY_VALID_LOSS(1:EPOCH);
FCNN.HISTORY.VALID_MSE = HISTORY_VALID_MSE(1:EPOCH);
FCNN.HISTORY.VALID_PHYSICS = HISTORY_VALID_PHYSICS(1:EPOCH);
FCNN.HISTORY.LEARNING_RATE = HISTORY_LEARNING_RATE(1:EPOCH);
end
