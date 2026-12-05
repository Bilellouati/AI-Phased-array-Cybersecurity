"""FastAPI backend: the FCNN trained in MATLAB vs. the reference LCMV beamformer.

The network is read from one of the files written by the MATLAB export scripts:
  model/FCNN_STEP2_MODEL.mat  <- STEP2_FCNN_LCMV_MULTI_JAMMER/EXPORT_FCNN_MODEL.m  (1 to 4 jammers)
  model/FCNN_STEP1_MODEL.mat  <- STEP1_FCNN_LCMV/EXPORT_FCNN_MODEL.m               (1 jammer)
The step-2 model is used when its file exists; set FCNN_MODEL=step1 or FCNN_MODEL=step2 to choose.
The encoding, forward pass and rescaling below are the same as in the MATLAB code
(ENCODE_FCNN_INPUTS.m, FORWARD_FCNN_NETWORK.m, PREDICT_FCNN_WEIGHTS.m), so the interface shows
exactly the weights the MATLAB code predicts.

Run:  python -m uvicorn main:app --port 8000
"""
import os
import time
from pathlib import Path
from typing import List

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from scipy.io import loadmat

from lcmv import (GENERATE_LCMV_ARRAY_GEOMETRY, COMPUTE_LCMV_COVARIANCE,
                  COMPUTE_LCMV_WEIGHTS)

# ----------------------------------------------------------------------------- trained network (from MATLAB)
MODEL_FOLDER = Path(__file__).parent / "model"
MODEL_FILES = {"step1": MODEL_FOLDER / "FCNN_STEP1_MODEL.mat", "step2": MODEL_FOLDER / "FCNN_STEP2_MODEL.mat"}
MODEL_CHOICE = os.environ.get("FCNN_MODEL", "step2" if MODEL_FILES["step2"].exists() else "step1").lower()
if MODEL_CHOICE not in MODEL_FILES:
    raise ValueError("FCNN_MODEL must be 'step1' or 'step2'.")
MODEL_FILE = MODEL_FILES[MODEL_CHOICE]
if not MODEL_FILE.exists():
    raise FileNotFoundError(f"{MODEL_FILE} not found: run the MAIN script then EXPORT_FCNN_MODEL "
                            f"in the {MODEL_CHOICE.upper()} folder (MATLAB) first.")
MODEL = loadmat(MODEL_FILE, squeeze_me=True)
print(f"[model] {MODEL_FILE.name}: {MODEL['MODEL_NAME']}", flush=True)


def _row(name):
    return np.atleast_1d(np.asarray(MODEL[name], dtype=float))


NUM_LAYERS = int(MODEL["NUM_LAYERS"])
LAYER_WEIGHTS = [np.atleast_2d(np.asarray(MODEL[f"WEIGHTS_{l}"], dtype=float)) for l in range(1, NUM_LAYERS + 1)]
LAYER_BIASES = [_row(f"BIASES_{l}") for l in range(1, NUM_LAYERS + 1)]
ACTIVATION = str(MODEL["ACTIVATION"])
ENCODING = str(MODEL["INPUT_ENCODING"]) if "INPUT_ENCODING" in MODEL else "angles"     # step 1: raw angles
RESCALE = bool(MODEL["RESCALE_TO_DESIRED"]) if "RESCALE_TO_DESIRED" in MODEL else False
INPUT_MEAN, INPUT_STD = _row("INPUT_MEAN"), _row("INPUT_STD")
OUTPUT_MEAN, OUTPUT_STD = _row("OUTPUT_MEAN"), _row("OUTPUT_STD")

# ----------------------------------------------------------------------------- scenario (same as training)
NUM_ELEMENT_X, NUM_ELEMENT_Y = int(MODEL["NUM_ELEMENT_X"]), 1
SPACING = float(MODEL["ELEMENT_SPACING_X"])
FREQUENCY_HZ = float(MODEL["FREQUENCY_HZ"])
PHI_DEG = float(MODEL["PHI_DEG"])
SIGNAL_POWER = float(MODEL["SIGNAL_POWER"])
NOISE_POWER = float(MODEL["NOISE_POWER"])
INT_POWER = float(MODEL["INT_POWER"])
DIAGONAL_LOADING = float(MODEL["DIAGONAL_LOADING"])
THETA_RANGE = (float(MODEL["THETA_MIN_DEG"]), float(MODEL["THETA_MAX_DEG"]))
MIN_SEP = float(MODEL["MIN_SEPARATION_DEG"])
K_MAX = int(MODEL["MAX_NUM_JAMMERS"])
TIMING_BATCHES, TIMING_BATCH_SIZE = 5, 100
TIMING_REPEATS = TIMING_BATCHES * TIMING_BATCH_SIZE

X_POS, Y_POS = GENERATE_LCMV_ARRAY_GEOMETRY(NUM_ELEMENT_X, NUM_ELEMENT_Y, SPACING, SPACING, FREQUENCY_HZ)
N = X_POS.size
KX = 2 * np.pi * FREQUENCY_HZ / 299792458.0 * X_POS
if 2 * N != LAYER_WEIGHTS[-1].shape[1]:
    raise ValueError("The exported network does not match the array size.")

PATTERN_THETA = np.linspace(-90, 90, 721)
A_SCAN = np.exp(1j * np.sin(np.deg2rad(PATTERN_THETA))[:, None] * KX[None, :])   # (721, N)


def steer(theta):
    return np.exp(1j * np.sin(np.deg2rad(theta)) * KX)


# ----------------------------------------------------------------------------- FCNN and LCMV weights
def encode_inputs(theta_d, theta_j):
    """Network inputs. Step 1: [theta_d, theta_j]. Step 2: as ENCODE_FCNN_INPUTS.m,
    [sin, cos](theta_d) + K_MAX slots of [sin, cos, present](theta_j), jammers sorted, empty slots = 0."""
    if ENCODING == "angles":
        return np.array([theta_d, theta_j[0]], dtype=float)
    x = np.zeros(2 + 3 * K_MAX)
    x[0], x[1] = np.sin(np.deg2rad(theta_d)), np.cos(np.deg2rad(theta_d))
    for k, t in enumerate(sorted(theta_j)):
        x[2 + 3 * k: 5 + 3 * k] = np.sin(np.deg2rad(t)), np.cos(np.deg2rad(t)), 1.0
    return x


def activation(z):
    if ACTIVATION == "tanh":
        return np.tanh(z)
    if ACTIVATION == "silu":
        return z / (1.0 + np.exp(-z))
    return np.maximum(z, 0.0)


def fcnn_weights(theta_d, theta_j):
    """Angles in -> weights out, as PREDICT_FCNN_WEIGHTS.m: encode, standardize, forward pass,
    unstandardize, and (step 2) rescale so that w^H a(theta_d) = 1 exactly."""
    a = (encode_inputs(theta_d, theta_j) - INPUT_MEAN) / INPUT_STD
    for l in range(NUM_LAYERS):
        a = a @ LAYER_WEIGHTS[l] + LAYER_BIASES[l]
        if l < NUM_LAYERS - 1:
            a = activation(a)
    y = a * OUTPUT_STD + OUTPUT_MEAN
    u = y[:N] + 1j * y[N:]
    if RESCALE:
        u = u / np.conj(np.vdot(u, steer(theta_d)))
    return u


def lcmv_weights(theta_d, theta_j):
    K = len(theta_j)
    R = COMPUTE_LCMV_COVARIANCE(X_POS, Y_POS, FREQUENCY_HZ, NOISE_POWER,
                                list(theta_j), [PHI_DEG] * K, [INT_POWER] * K, DIAGONAL_LOADING)
    w, _, _ = COMPUTE_LCMV_WEIGHTS(X_POS, Y_POS, FREQUENCY_HZ, theta_d, PHI_DEG,
                                   list(theta_j), [PHI_DEG] * K, R)
    return w


def timed(fn, *args):
    """Return (result, seconds per call): one warm-up call, then the median of several batch means."""
    out = fn(*args)
    means = []
    for _ in range(TIMING_BATCHES):
        t0 = time.perf_counter()
        for _ in range(TIMING_BATCH_SIZE):
            fn(*args)
        means.append((time.perf_counter() - t0) / TIMING_BATCH_SIZE)
    return out, float(np.median(means))


# ----------------------------------------------------------------------------- metrics (as EVALUATE_FCNN_PERFORMANCE.m)
def pattern_db(w):
    resp = np.abs(A_SCAN @ w.conj())
    db = 20 * np.log10(np.maximum(resp, 1e-12))
    return db - db.max()


def sinr_db(w, theta_d, theta_j):
    """Output SINR with the true (unloaded) interference-plus-noise covariance."""
    Aj = np.stack([steer(t) for t in theta_j])                                   # (K, N)
    Rin = NOISE_POWER * np.eye(N) + INT_POWER * Aj.T @ Aj.conj()
    sig = SIGNAL_POWER * abs(np.vdot(w, steer(theta_d))) ** 2
    return float(10 * np.log10(sig / np.real(np.vdot(w, Rin @ w))))


def metrics(w, theta_d, theta_j):
    gain = abs(np.vdot(w, steer(theta_d)))
    nulls = [float(20 * np.log10(max(abs(np.vdot(w, steer(t))) / gain, 1e-15))) for t in theta_j]
    return {
        "gain_desired_db": float(20 * np.log10(gain)),
        "null_depths_db": nulls,
        "worst_null_db": max(nulls),
        "sinr_db": sinr_db(w, theta_d, theta_j),
    }


# ----------------------------------------------------------------------------- API
app = FastAPI(title="Antenna-array anti-jamming: FCNN (MATLAB) vs LCMV")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


class Scenario(BaseModel):
    theta_desired: float = Field(10.0, description="Desired user direction [deg]")
    jammers: List[float] = Field(..., min_length=1, max_length=4, description="Jammer directions [deg]")


@app.get("/api/config")
def config():
    return {"num_elements": N, "spacing_wavelengths": SPACING, "frequency_hz": FREQUENCY_HZ,
            "k_max": K_MAX, "theta_min": THETA_RANGE[0], "theta_max": THETA_RANGE[1],
            "min_separation": MIN_SEP, "noise_power": NOISE_POWER, "jammer_power": INT_POWER,
            "timing_repeats": TIMING_REPEATS, "model_name": str(MODEL["MODEL_NAME"]),
            "layer_sizes": [int(s) for s in np.atleast_1d(MODEL["LAYER_SIZES"])],
            "num_parameters": int(MODEL["NUM_PARAMETERS"]), "model_step": MODEL_CHOICE}


@app.post("/api/run")
async def run(s: Scenario):  # async: runs on the main thread, which gives clean, repeatable timings
    td, tj = s.theta_desired, sorted(s.jammers)
    if len(tj) > K_MAX:
        raise HTTPException(422, f"This network was trained with {K_MAX} jammer(s) at most.")
    allang = sorted([td] + tj)
    if any(not (THETA_RANGE[0] <= a <= THETA_RANGE[1]) for a in allang):
        raise HTTPException(422, f"All angles must lie in [{THETA_RANGE[0]:.0f}, {THETA_RANGE[1]:.0f}] degrees "
                                 "(the range the network was trained on).")
    gaps = np.diff(allang)
    if len(gaps) and gaps.min() < MIN_SEP:
        raise HTTPException(422, f"Any two directions (desired user included) must be at least "
                                 f"{MIN_SEP:g} degrees apart (the minimum separation used in training).")

    # Both timings: angles in -> weights out (no HTTP, no pattern/metrics computation)
    w_nn, t_nn = timed(fcnn_weights, td, tj)
    try:
        w_lc, t_lc = timed(lcmv_weights, td, tj)
    except ValueError as e:
        raise HTTPException(422, str(e))

    print(f"[run] K={len(tj)} user={td:g} jammers={tj} | "
          f"Neural network: {t_nn * 1e6:8.1f} us | LCMV: {t_lc * 1e6:8.1f} us | LCMV/NN = {t_lc / t_nn:.2f}x", flush=True)

    return {
        "theta": PATTERN_THETA.tolist(),
        "desired": td, "jammers": tj,
        "fcnn": {"pattern_db": pattern_db(w_nn).tolist(), "time_us": t_nn * 1e6, **metrics(w_nn, td, tj)},
        "lcmv": {"pattern_db": pattern_db(w_lc).tolist(), "time_us": t_lc * 1e6, **metrics(w_lc, td, tj)},
        "speedup": t_lc / t_nn,
        "timing_repeats": TIMING_REPEATS,
    }
