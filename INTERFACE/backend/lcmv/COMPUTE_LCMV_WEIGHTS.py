"""Python port of COMPUTE_LCMV_WEIGHTS.m

Solve   min_w  w^H R w   subject to   C^H w = f
Closed form:  w = R^{-1} C (C^H R^{-1} C)^{-1} f   (computed with linear solves)
"""
import numpy as np

from .COMPUTE_LCMV_STEERING_VECTOR import COMPUTE_LCMV_STEERING_VECTOR


def _rcond(A):
    """Reciprocal condition number in the 1-norm (like MATLAB rcond)."""
    try:
        return 1.0 / (np.linalg.norm(A, 1) * np.linalg.norm(np.linalg.inv(A), 1))
    except np.linalg.LinAlgError:
        return 0.0


def COMPUTE_LCMV_WEIGHTS(X_POSITIONS_M, Y_POSITIONS_M, FREQUENCY_HZ,
                         DESIRED_THETA_DEG, DESIRED_PHI_DEG,
                         NULL_THETA_DEG, NULL_PHI_DEG, COVARIANCE_MATRIX):
    """Return (WEIGHTS, CONSTRAINT_MATRIX, CONSTRAINT_RESPONSE)."""
    NULL_THETA_DEG = np.atleast_1d(np.asarray(NULL_THETA_DEG, dtype=float))
    NULL_PHI_DEG = np.atleast_1d(np.asarray(NULL_PHI_DEG, dtype=float))
    if NULL_THETA_DEG.size != NULL_PHI_DEG.size:
        raise ValueError('Null theta and phi vectors must have equal lengths.')
    NUM_ELEMENTS = np.size(X_POSITIONS_M)
    if COVARIANCE_MATRIX.shape != (NUM_ELEMENTS, NUM_ELEMENTS):
        raise ValueError('The covariance matrix size must match the number of elements.')

    NUM_CONSTRAINTS = 1 + NULL_THETA_DEG.size
    CONSTRAINT_MATRIX = np.zeros((NUM_ELEMENTS, NUM_CONSTRAINTS), dtype=complex)
    CONSTRAINT_MATRIX[:, 0] = COMPUTE_LCMV_STEERING_VECTOR(
        X_POSITIONS_M, Y_POSITIONS_M, FREQUENCY_HZ,
        DESIRED_THETA_DEG, DESIRED_PHI_DEG)
    for NULL_INDEX in range(NULL_THETA_DEG.size):
        CONSTRAINT_MATRIX[:, NULL_INDEX + 1] = COMPUTE_LCMV_STEERING_VECTOR(
            X_POSITIONS_M, Y_POSITIONS_M, FREQUENCY_HZ,
            NULL_THETA_DEG[NULL_INDEX], NULL_PHI_DEG[NULL_INDEX])
    CONSTRAINT_RESPONSE = np.zeros(NUM_CONSTRAINTS, dtype=complex)
    CONSTRAINT_RESPONSE[0] = 1.0

    R_INVERSE_C = np.linalg.solve(COVARIANCE_MATRIX, CONSTRAINT_MATRIX)
    CONSTRAINT_SYSTEM = CONSTRAINT_MATRIX.conj().T @ R_INVERSE_C
    if _rcond(CONSTRAINT_SYSTEM) < 1e-12:
        raise ValueError('LCMV constraints are linearly dependent or ill-conditioned. '
                         'Change the constrained directions or array geometry.')
    WEIGHTS = R_INVERSE_C @ np.linalg.solve(CONSTRAINT_SYSTEM, CONSTRAINT_RESPONSE)
    return WEIGHTS, CONSTRAINT_MATRIX, CONSTRAINT_RESPONSE
