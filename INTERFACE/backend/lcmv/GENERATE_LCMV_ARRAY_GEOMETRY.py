"""Python port of GENERATE_LCMV_ARRAY_GEOMETRY.m

Generate centered linear or planar array coordinates in meters.
"""
import numpy as np

LIGHT_SPEED = 299792458.0


def GENERATE_LCMV_ARRAY_GEOMETRY(NUM_ELEMENT_X, NUM_ELEMENT_Y,
                                 ELEMENT_SPACING_X, ELEMENT_SPACING_Y,
                                 FREQUENCY_HZ):
    """Return (X_POSITIONS_M, Y_POSITIONS_M) as 1-D arrays of length Nx*Ny.

    Element spacings are given in wavelengths. The element ordering matches
    MATLAB's meshgrid + column-major (:) flattening.
    """
    if (NUM_ELEMENT_X < 1 or NUM_ELEMENT_Y < 1
            or NUM_ELEMENT_X != round(NUM_ELEMENT_X)
            or NUM_ELEMENT_Y != round(NUM_ELEMENT_Y)):
        raise ValueError('The numbers of elements must be positive integers.')
    if FREQUENCY_HZ <= 0 or ELEMENT_SPACING_X <= 0 or ELEMENT_SPACING_Y <= 0:
        raise ValueError('Frequency and element spacings must be positive.')

    NUM_ELEMENT_X = int(NUM_ELEMENT_X)
    NUM_ELEMENT_Y = int(NUM_ELEMENT_Y)
    WAVELENGTH_M = LIGHT_SPEED / FREQUENCY_HZ
    X_AXIS_M = (np.arange(NUM_ELEMENT_X) - (NUM_ELEMENT_X - 1) / 2) \
        * ELEMENT_SPACING_X * WAVELENGTH_M
    Y_AXIS_M = (np.arange(NUM_ELEMENT_Y) - (NUM_ELEMENT_Y - 1) / 2) \
        * ELEMENT_SPACING_Y * WAVELENGTH_M
    X_GRID_M, Y_GRID_M = np.meshgrid(X_AXIS_M, Y_AXIS_M)
    # MATLAB X_GRID_M(:) is column-major -> order='F'
    X_POSITIONS_M = X_GRID_M.flatten(order='F')
    Y_POSITIONS_M = Y_GRID_M.flatten(order='F')
    return X_POSITIONS_M, Y_POSITIONS_M
