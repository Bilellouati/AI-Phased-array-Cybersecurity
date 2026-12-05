function [X_POSITIONS_M, Y_POSITIONS_M] = GENERATE_NON_UNIFORM_ARRAY_GEOMETRY( ...
    ELEMENT_POSITIONS_WL, FREQUENCY_HZ)
% Linear array along x with arbitrary element positions.
%
% ELEMENT_POSITIONS_WL  element positions along x [wavelengths], increasing
% FREQUENCY_HZ          operating frequency [Hz]
%
% The array is centered on the origin (same convention as
% GENERATE_LCMV_ARRAY_GEOMETRY), so the phase reference is its center.

if any(diff(ELEMENT_POSITIONS_WL) <= 0)
    error('ELEMENT_POSITIONS_WL must be strictly increasing.');
end
if FREQUENCY_HZ <= 0
    error('FREQUENCY_HZ must be positive.');
end

LIGHT_SPEED = 299792458;
WAVELENGTH_M = LIGHT_SPEED / FREQUENCY_HZ;
POSITIONS_WL = ELEMENT_POSITIONS_WL(:).';
X_POSITIONS_M = (POSITIONS_WL - mean(POSITIONS_WL)) * WAVELENGTH_M;
Y_POSITIONS_M = zeros(size(X_POSITIONS_M));
end
