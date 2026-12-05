function SUBSET = SUBSAMPLE_FCNN_SET(DATA_SET, NUM_KEEP, RANDOM_SEED)
% Keep NUM_KEEP examples of DATA_SET, chosen at random.
%
% The examples are put in a random order fixed by RANDOM_SEED and the first
% NUM_KEEP are kept: with the same seed, a smaller subset is always
% contained in a larger one (nested subsets), so that the effect of the
% dataset size is not mixed with the effect of a different draw.

if NUM_KEEP > DATA_SET.NUM_EXAMPLES
    error('Only %d examples are available.', DATA_SET.NUM_EXAMPLES);
end
RANDOM_STREAM = RandStream('mt19937ar', 'Seed', RANDOM_SEED);
ORDER = randperm(RANDOM_STREAM, DATA_SET.NUM_EXAMPLES);
KEEP_INDEX = sort(ORDER(1:NUM_KEEP));

SUBSET = DATA_SET;
SUBSET.INPUTS = DATA_SET.INPUTS(KEEP_INDEX, :);
SUBSET.WEIGHTS = DATA_SET.WEIGHTS(KEEP_INDEX, :);
SUBSET.OUTPUTS = DATA_SET.OUTPUTS(KEEP_INDEX, :);
SUBSET.NUM_EXAMPLES = NUM_KEEP;
end
