function INPUTS = ENCODE_FCNN_INPUTS(THETA_DES_DEG, THETA_INT_DEG, MAX_NUM_JAMMERS)
% Encode the directions of one scenario per row into the network inputs.
%
% Each angle is given by its sine and cosine: the steering vector depends
% on sin(theta), and both values lie in [-1, 1]. The number of jammers
% varies, so the jammers fill MAX_NUM_JAMMERS slots, sorted by angle. Each
% slot holds [sin, cos, PRESENT], with PRESENT = 1 for a jammer and the
% whole slot = 0 when the slot is empty.
%
% THETA_DES_DEG  [M x 1]   desired direction
% THETA_INT_DEG  [M x K]   jammer directions, NaN for absent jammers
%                          (K <= MAX_NUM_JAMMERS)
% INPUTS         [M x 2+3*MAX_NUM_JAMMERS]
%                [sin(THETA_DES), cos(THETA_DES), slot 1, ..., slot KMAX]

NUM_EXAMPLES = numel(THETA_DES_DEG);
if size(THETA_INT_DEG, 2) > MAX_NUM_JAMMERS
    error('At most %d jammers can be encoded.', MAX_NUM_JAMMERS);
end
THETA_INT_PADDED = nan(NUM_EXAMPLES, MAX_NUM_JAMMERS);
THETA_INT_PADDED(:, 1:size(THETA_INT_DEG, 2)) = THETA_INT_DEG;
THETA_INT_SORTED = sort(THETA_INT_PADDED, 2);       % absent jammers (NaN) last

INPUTS = zeros(NUM_EXAMPLES, 2 + 3*MAX_NUM_JAMMERS);
INPUTS(:, 1) = sind(THETA_DES_DEG(:));
INPUTS(:, 2) = cosd(THETA_DES_DEG(:));
for SLOT_INDEX = 1:MAX_NUM_JAMMERS
    PRESENT = ~isnan(THETA_INT_SORTED(:, SLOT_INDEX));
    FIRST_COLUMN = 3 + 3*(SLOT_INDEX - 1);
    INPUTS(PRESENT, FIRST_COLUMN) = sind(THETA_INT_SORTED(PRESENT, SLOT_INDEX));
    INPUTS(PRESENT, FIRST_COLUMN + 1) = cosd(THETA_INT_SORTED(PRESENT, SLOT_INDEX));
    INPUTS(PRESENT, FIRST_COLUMN + 2) = 1;
end
end
