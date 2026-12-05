function INPUTS = ENCODE_FCNN_INPUTS(THETA_DES_DEG, THETA_INT_DEG, MAX_NUM_JAMMERS, ...
    INPUT_ENCODING, X_POSITIONS_WL)
% Encode the directions of one scenario per row into the network inputs.
%
% The number of jammers varies, so the jammers fill MAX_NUM_JAMMERS slots,
% sorted by angle, with a PRESENT flag (1 for a jammer). An empty slot is
% all zeros. Two encodings exist:
%
% 'sincos_slots' (step 2): each direction is given by [sin, cos] of its
%     angle. Inputs: [sin, cos](THETA_DES) + KMAX x [sin, cos, PRESENT].
%     Size 2 + 3*KMAX.
%
% 'steering_slots' (step 3, default): each direction is also given by its
%     steering-vector phases, cos and sin of 2*pi*x_n*sin(theta) for every
%     element n (x_n in wavelengths, array centered). On a long, irregular
%     array these phases change quickly with the angle; computing them
%     exactly leaves the network only their combination to learn.
%     Inputs: [sin, cos, cos(phase) x N, sin(phase) x N](THETA_DES)
%             + KMAX x [sin, cos, cos(phase) x N, sin(phase) x N, PRESENT].
%     Size (2 + 2N) + KMAX*(3 + 2N).
%
% THETA_DES_DEG   [M x 1]   desired direction
% THETA_INT_DEG   [M x K]   jammer directions, NaN for absent jammers
%                           (K <= MAX_NUM_JAMMERS)
% INPUT_ENCODING  'steering_slots' (default) or 'sincos_slots'
% X_POSITIONS_WL  [1 x N]   element positions [wavelengths], centered
%                           (only for 'steering_slots')

if nargin < 4 || isempty(INPUT_ENCODING)
    INPUT_ENCODING = 'steering_slots';
end
NUM_EXAMPLES = numel(THETA_DES_DEG);
if size(THETA_INT_DEG, 2) > MAX_NUM_JAMMERS
    error('At most %d jammers can be encoded.', MAX_NUM_JAMMERS);
end
THETA_INT_PADDED = nan(NUM_EXAMPLES, MAX_NUM_JAMMERS);
THETA_INT_PADDED(:, 1:size(THETA_INT_DEG, 2)) = THETA_INT_DEG;
THETA_INT_SORTED = sort(THETA_INT_PADDED, 2);       % absent jammers (NaN) last

switch INPUT_ENCODING
    case 'sincos_slots'
        DIRECTION_FEATURES = @(THETA) [sind(THETA(:)), cosd(THETA(:))];
    case 'steering_slots'
        if nargin < 5 || isempty(X_POSITIONS_WL)
            error('X_POSITIONS_WL is required for the steering_slots encoding.');
        end
        X = X_POSITIONS_WL(:).';
        DIRECTION_FEATURES = @(THETA) [sind(THETA(:)), cosd(THETA(:)), ...
            cos(2*pi*sind(THETA(:)) * X), sin(2*pi*sind(THETA(:)) * X)];
    otherwise
        error('Unknown input encoding ''%s''.', INPUT_ENCODING);
end

DESIRED = DIRECTION_FEATURES(THETA_DES_DEG);
NUM_FEATURES = size(DESIRED, 2);
SLOT_SIZE = NUM_FEATURES + 1;
INPUTS = zeros(NUM_EXAMPLES, NUM_FEATURES + MAX_NUM_JAMMERS * SLOT_SIZE);
INPUTS(:, 1:NUM_FEATURES) = DESIRED;
for SLOT_INDEX = 1:MAX_NUM_JAMMERS
    PRESENT = ~isnan(THETA_INT_SORTED(:, SLOT_INDEX));
    FIRST_COLUMN = NUM_FEATURES + SLOT_SIZE * (SLOT_INDEX - 1) + 1;
    if any(PRESENT)
        INPUTS(PRESENT, FIRST_COLUMN:FIRST_COLUMN + NUM_FEATURES - 1) = ...
            DIRECTION_FEATURES(THETA_INT_SORTED(PRESENT, SLOT_INDEX));
    end
    INPUTS(PRESENT, FIRST_COLUMN + NUM_FEATURES) = 1;
end
end
