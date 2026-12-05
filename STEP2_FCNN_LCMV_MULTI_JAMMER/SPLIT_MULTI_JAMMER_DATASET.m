function [TRAIN_SET, VALID_SET, TEST_SET] = SPLIT_MULTI_JAMMER_DATASET( ...
    DATASET, TRAIN_FRACTION, VALID_FRACTION, RANDOM_SEED)
% Divide the dataset into training, validation and test sets, stratified by
% the number of jammers: every set holds the same share of scenarios with
% 1, 2, ..., MAX_NUM_JAMMERS jammers.
%
% The angles are continuous random values, so a scenario never repeats:
% the validation and test sets only contain scenarios never used during
% training. This is verified explicitly at the end of the function.
%
% The test fraction is 1 - TRAIN_FRACTION - VALID_FRACTION.

if TRAIN_FRACTION <= 0 || VALID_FRACTION < 0 || ...
        TRAIN_FRACTION + VALID_FRACTION >= 1
    error('Fractions must satisfy 0 < TRAIN, 0 <= VALID, TRAIN+VALID < 1.');
end

RANDOM_STREAM = RandStream('mt19937ar', 'Seed', RANDOM_SEED);
TRAIN_INDEX = [];
VALID_INDEX = [];
TEST_INDEX = [];

%% .. Random split inside each group of scenarios with K jammers ..
for NUM_JAM = 1:DATASET.MAX_NUM_JAMMERS
    GROUP = find(DATASET.NUM_JAMMERS == NUM_JAM);
    GROUP = GROUP(randperm(RANDOM_STREAM, numel(GROUP)));
    NUM_TRAIN = round(TRAIN_FRACTION * numel(GROUP));
    NUM_VALID = round(VALID_FRACTION * numel(GROUP));
    TRAIN_INDEX = [TRAIN_INDEX; GROUP(1:NUM_TRAIN)]; %#ok<AGROW>
    VALID_INDEX = [VALID_INDEX; GROUP(NUM_TRAIN+1:NUM_TRAIN+NUM_VALID)]; %#ok<AGROW>
    TEST_INDEX = [TEST_INDEX; GROUP(NUM_TRAIN+NUM_VALID+1:end)]; %#ok<AGROW>
end

TRAIN_SET = SELECT_EXAMPLES(DATASET, TRAIN_INDEX);
VALID_SET = SELECT_EXAMPLES(DATASET, VALID_INDEX);
TEST_SET = SELECT_EXAMPLES(DATASET, TEST_INDEX);

%% .. Check that no scenario is shared between the sets ..
TRAIN_KEYS = SCENARIO_KEYS(TRAIN_SET);
if ~isempty(intersect(TRAIN_KEYS, SCENARIO_KEYS(TEST_SET), 'rows')) || ...
        ~isempty(intersect(TRAIN_KEYS, SCENARIO_KEYS(VALID_SET), 'rows'))
    error('A scenario appears in more than one set.');
end
end

function SUBSET = SELECT_EXAMPLES(DATASET, INDEX)
% Extract the examples INDEX from the dataset structure.
SUBSET.THETA_DES_DEG = DATASET.THETA_DES_DEG(INDEX);
SUBSET.THETA_INT_DEG = DATASET.THETA_INT_DEG(INDEX, :);
SUBSET.NUM_JAMMERS = DATASET.NUM_JAMMERS(INDEX);
SUBSET.WEIGHTS = DATASET.WEIGHTS(INDEX, :);
SUBSET.WEIGHT_NORM = DATASET.WEIGHT_NORM(INDEX);
SUBSET.INPUTS = DATASET.INPUTS(INDEX, :);
SUBSET.OUTPUTS = DATASET.OUTPUTS(INDEX, :);
SUBSET.JAMMER_STEERING = DATASET.JAMMER_STEERING(INDEX, :, :);
SUBSET.NUM_EXAMPLES = numel(INDEX);
SUBSET.NUM_ELEMENTS = DATASET.NUM_ELEMENTS;
SUBSET.MAX_NUM_JAMMERS = DATASET.MAX_NUM_JAMMERS;
end

function KEYS = SCENARIO_KEYS(SUBSET)
% One row per scenario: [THETA_DES, THETA_INT] with absent jammers = -999.
KEYS = [SUBSET.THETA_DES_DEG, SUBSET.THETA_INT_DEG];
KEYS(isnan(KEYS)) = -999;
end
