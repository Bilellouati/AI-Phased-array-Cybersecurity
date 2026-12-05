"""Python port of COMPUTE_LCMV_STEERING_VECTOR.m

Return the narrowband phase steering vector for one direction.
The phase convention is exp(+j*k*r.u), consistent with the beamformer
output y = WEIGHTS^H * received_snapshot.
"""
import numpy as np

LIGHT_SPEED = 299792458.0


def COMPUTE_LCMV_STEERING_VECTOR(X_POSITIONS_M, Y_POSITIONS_M, FREQUENCY_HZ,
                                 THETA_DEG, PHI_DEG):
    """Return a complex column vector of shape (N,)."""
    WAVE_NUMBER = 2 * np.pi * FREQUENCY_HZ / LIGHT_SPEED
    THETA_RAD = np.deg2rad(THETA_DEG)
    PHI_RAD = np.deg2rad(PHI_DEG)
    DIRECTION_X = np.sin(THETA_RAD) * np.cos(PHI_RAD)
    DIRECTION_Y = np.sin(THETA_RAD) * np.sin(PHI_RAD)
    X = np.ravel(X_POSITIONS_M)
    Y = np.ravel(Y_POSITIONS_M)
    return np.exp(1j * WAVE_NUMBER * (X * DIRECTION_X + Y * DIRECTION_Y))
