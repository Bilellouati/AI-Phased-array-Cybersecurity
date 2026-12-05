"""Python port of COMPUTE_LCMV_PATTERN.m

Evaluate the isotropic-element array response over one angular cut.
"""
import numpy as np

from .COMPUTE_LCMV_STEERING_VECTOR import COMPUTE_LCMV_STEERING_VECTOR


def COMPUTE_LCMV_PATTERN(WEIGHTS, X_POSITIONS_M, Y_POSITIONS_M, FREQUENCY_HZ,
                         THETA_MIN_DEG, THETA_MAX_DEG, NUM_SAMPLE_THETA,
                         CUT_PHI_DEG):
    """Return (THETA_DEG, RESPONSE, PATTERN_DB)."""
    if NUM_SAMPLE_THETA < 2 or NUM_SAMPLE_THETA != round(NUM_SAMPLE_THETA):
        raise ValueError('NUM_SAMPLE_THETA must be an integer greater than one.')
    THETA_DEG = np.linspace(THETA_MIN_DEG, THETA_MAX_DEG, int(NUM_SAMPLE_THETA))
    RESPONSE = np.zeros(THETA_DEG.shape, dtype=complex)
    for SAMPLE_INDEX in range(THETA_DEG.size):
        STEERING_VECTOR = COMPUTE_LCMV_STEERING_VECTOR(
            X_POSITIONS_M, Y_POSITIONS_M, FREQUENCY_HZ,
            THETA_DEG[SAMPLE_INDEX], CUT_PHI_DEG)
        RESPONSE[SAMPLE_INDEX] = np.vdot(WEIGHTS, STEERING_VECTOR)  # w^H a
    PATTERN_DB = 20 * np.log10(np.maximum(np.abs(RESPONSE), 1e-12))
    PATTERN_DB = PATTERN_DB - np.max(PATTERN_DB)
    return THETA_DEG, RESPONSE, PATTERN_DB
