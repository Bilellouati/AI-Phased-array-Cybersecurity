"""Python port of COMPUTE_LCMV_COVARIANCE.m

Form the spatial covariance from white noise and directional interferers:
    R = NOISE_POWER*I + sum_k INT_POWER(k) * a_k a_k^H  (+ diagonal loading)
"""
import numpy as np

from .COMPUTE_LCMV_STEERING_VECTOR import COMPUTE_LCMV_STEERING_VECTOR


def COMPUTE_LCMV_COVARIANCE(X_POSITIONS_M, Y_POSITIONS_M, FREQUENCY_HZ,
                            NOISE_POWER, INT_THETA_DEG, INT_PHI_DEG,
                            INT_POWER, DIAGONAL_LOADING):
    INT_THETA_DEG = np.atleast_1d(np.asarray(INT_THETA_DEG, dtype=float))
    INT_PHI_DEG = np.atleast_1d(np.asarray(INT_PHI_DEG, dtype=float))
    INT_POWER = np.atleast_1d(np.asarray(INT_POWER, dtype=float))

    NUM_ELEMENTS = np.size(X_POSITIONS_M)
    if np.size(Y_POSITIONS_M) != NUM_ELEMENTS:
        raise ValueError('X and Y coordinate vectors must have the same length.')
    if NOISE_POWER <= 0:
        raise ValueError('NOISE_POWER must be positive.')
    if INT_THETA_DEG.size != INT_PHI_DEG.size or INT_THETA_DEG.size != INT_POWER.size:
        raise ValueError('Interferer angle and power vectors must have equal lengths.')
    if np.any(INT_POWER < 0) or DIAGONAL_LOADING < 0:
        raise ValueError('Interferer powers and diagonal loading must be nonnegative.')

    COVARIANCE_MATRIX = NOISE_POWER * np.eye(NUM_ELEMENTS, dtype=complex)
    for INTERFERER_INDEX in range(INT_THETA_DEG.size):
        INTERFERER_STEERING = COMPUTE_LCMV_STEERING_VECTOR(
            X_POSITIONS_M, Y_POSITIONS_M, FREQUENCY_HZ,
            INT_THETA_DEG[INTERFERER_INDEX], INT_PHI_DEG[INTERFERER_INDEX])
        COVARIANCE_MATRIX = COVARIANCE_MATRIX + INT_POWER[INTERFERER_INDEX] * \
            np.outer(INTERFERER_STEERING, INTERFERER_STEERING.conj())

    COVARIANCE_MATRIX = (COVARIANCE_MATRIX + COVARIANCE_MATRIX.conj().T) / 2
    LOADING_POWER = DIAGONAL_LOADING * np.real(np.trace(COVARIANCE_MATRIX)) / NUM_ELEMENTS
    COVARIANCE_MATRIX = COVARIANCE_MATRIX + LOADING_POWER * np.eye(NUM_ELEMENTS)
    return COVARIANCE_MATRIX
