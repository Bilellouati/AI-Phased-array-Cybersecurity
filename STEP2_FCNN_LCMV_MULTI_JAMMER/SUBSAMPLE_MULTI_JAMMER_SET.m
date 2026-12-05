function SUBSET = SUBSAMPLE_MULTI_JAMMER_SET(DATA_SET, NUM_PER_K, RANDOM_SEED)
% Keep NUM_PER_K scenarios of each number of jammers K from DATA_SET.
%
% The scenarios of each K are put in a random order fixed by RANDOM_SEED,
% and the first NUM_PER_K are kept: with the same seed, a smaller subset is
% always contained in a larger one (nested subsets), so that the effect of
% the dataset size is not mixed with the effect of a different draw.

RANDOM_STREAM = RandStream('mt19937ar', 'Seed', RANDOM_SEED);
KEEP_INDEX = [];
for NUM_JAM = 1:DATA_SET.MAX_NUM_JAMMERS
    GROUP = find(DATA_SET.NUM_JAMMERS == NUM_JAM);
    if NUM_PER_K > numel(GROUP)
        error('Only %d scenarios with K = %d are available.', numel(GROUP), NUM_JAM);
    end
    GROUP = GROUP(randperm(RANDOM_STREAM, numel(GROUP)));
    KEEP_INDEX = [KEEP_INDEX; GROUP(1:NUM_PER_K)]; %#ok<AGROW>
end
KEEP_INDEX = sort(KEEP_INDEX);

FIELDS = {'THETA_DES_DEG', 'THETA_INT_DEG', 'NUM_JAMMERS', 'WEIGHTS', ...
    'WEIGHT_NORM', 'INPUTS', 'OUTPUTS', 'JAMMER_STEERING'};
SUBSET = DATA_SET;
for FIELD_INDEX = 1:numel(FIELDS)
    VALUES = DATA_SET.(FIELDS{FIELD_INDEX});
    SUBSET.(FIELDS{FIELD_INDEX}) = VALUES(KEEP_INDEX, :, :);
end
SUBSET.NUM_EXAMPLES = numel(KEEP_INDEX);
end
