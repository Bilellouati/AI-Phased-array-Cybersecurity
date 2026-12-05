"""FastAPI backend: the FCNN trained in MATLAB vs. the reference LCMV beamformer.

The networks are read from the files written by the MATLAB export scripts:
  model/FCNN_STEP2_MODEL.mat  <- STEP2_FCNN_LCMV_MULTI_JAMMER/EXPORT_FCNN_MODEL.m  (uniform array, 1 to 4 jammers)
  model/FCNN_STEP3_MODEL.mat  <- STEP3_FCNN_LCMV_NON_UNIFORM/EXPORT_FCNN_MODEL.m   (non-uniform array, 1 to 4 jammers)
  model/FCNN_STEP1_MODEL.mat  <- STEP1_FCNN_LCMV/EXPORT_FCNN_MODEL.m               (uniform array, 1 jammer)
Every available file among steps 2 and 3 is loaded, and the page lets the user choose the array.
The step-1 network is used only when neither of them exists. Set FCNN_MODELS (for example
"step1" or "step2,step3") to choose the networks explicitly.

The encoding, forward pass and rescaling below are the same as in the MATLAB code
(ENCODE_FCNN_INPUTS.m, FORWARD_FCNN_NETWORK.m, PREDICT_FCNN_WEIGHTS.m), so the interface shows
exactly the weights the MATLAB code predicts. LCMV is solved for the array of the chosen network.

Run:  python -m uvicorn main:app --port 8000
"""
import os
import time
from pathlib import Path
from typing import List, Optional

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from scipy.io import loadmat

from lcmv import (GENERATE_LCMV_ARRAY_GEOMETRY, COMPUTE_LCMV_COVARIANCE,
                  COMPUTE_LCMV_WEIGHTS)

LIGHT_SPEED = 299792458.0
MODEL_FOLDER = Path(__file__).parent / "model"
MODEL_FILES = {"step1": "FCNN_STEP1_MODEL.mat", "step2": "FCNN_STEP2_MODEL.mat", "step3": "FCNN_STEP3_MODEL.mat"}
ARRAY_LABELS = {"step1": "Uniform", "step2": "Uniform", "step3": "Non-uniform"}
PATTERN_THETA = np.linspace(-90, 90, 721)
TIMING_BATCHES, TIMING_BATCH_SIZE = 5, 100
TIMING_REPEATS = TIMING_BATCHES * TIMING_BATCH_SIZE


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


class FcnnModel:
    """One network exported from MATLAB, with the array and the scenario it was trained on."""

    def __init__(self, key: str, path: Path):
        m = loadmat(path, squeeze_me=True)
        row = lambda name: np.atleast_1d(np.asarray(m[name], dtype=float))
        self.key, self.name = key, str(m["MODEL_NAME"])
        self.num_layers = int(m["NUM_LAYERS"])
        self.layer_weights = [np.atleast_2d(np.asarray(m[f"WEIGHTS_{l}"], dtype=float))
                              for l in range(1, self.num_layers + 1)]
        self.layer_biases = [row(f"BIASES_{l}") for l in range(1, self.num_layers + 1)]
        self.layer_sizes = [int(s) for s in np.atleast_1d(m["LAYER_SIZES"])]
        self.num_parameters = int(m["NUM_PARAMETERS"])
        self.activation_name = str(m["ACTIVATION"])
        self.encoding = str(m["INPUT_ENCODING"]) if "INPUT_ENCODING" in m else "angles"   # step 1: raw angles
        self.rescale = bool(m["RESCALE_TO_DESIRED"]) if "RESCALE_TO_DESIRED" in m else False
        self.input_mean, self.input_std = row("INPUT_MEAN"), row("INPUT_STD")
        self.output_mean, self.output_std = row("OUTPUT_MEAN"), row("OUTPUT_STD")

        # .. scenario (same as training) ..
        self.frequency_hz = float(m["FREQUENCY_HZ"])
        self.phi_deg = float(m["PHI_DEG"])
        self.signal_power = float(m["SIGNAL_POWER"])
        self.noise_power = float(m["NOISE_POWER"])
        self.int_power = float(m["INT_POWER"])
        self.diagonal_loading = float(m["DIAGONAL_LOADING"])
        self.theta_range = (float(m["THETA_MIN_DEG"]), float(m["THETA_MAX_DEG"]))
        self.min_sep = float(m["MIN_SEPARATION_DEG"])
        self.k_max = int(m["MAX_NUM_JAMMERS"])

        # .. array: uniform (spacing) or non-uniform (explicit positions), centered on the origin ..
        wavelength = LIGHT_SPEED / self.frequency_hz
        if "ELEMENT_POSITIONS_WL" in m:
            self.geometry = "non_uniform"
            self.positions_wl = row("ELEMENT_POSITIONS_WL")
            self.x_pos = (self.positions_wl - self.positions_wl.mean()) * wavelength
            self.y_pos = np.zeros_like(self.x_pos)
        else:
            self.geometry = "uniform"
            n_x, spacing = int(m["NUM_ELEMENT_X"]), float(m["ELEMENT_SPACING_X"])
            self.positions_wl = np.arange(n_x) * spacing
            self.x_pos, self.y_pos = GENERATE_LCMV_ARRAY_GEOMETRY(n_x, 1, spacing, spacing, self.frequency_hz)
        self.n = self.x_pos.size
        if 2 * self.n != self.layer_weights[-1].shape[1]:
            raise ValueError(f"{path.name}: the exported network does not match the array size.")
        if self.encoding != "angles" and self.input_mean.size != self.layer_sizes[0]:
            raise ValueError(f"{path.name}: {self.input_mean.size} input statistics for {self.layer_sizes[0]} inputs.")
        self.kx = 2 * np.pi * self.frequency_hz / LIGHT_SPEED * self.x_pos
        self.a_scan = np.exp(1j * np.sin(np.deg2rad(PATTERN_THETA))[:, None] * self.kx[None, :])   # (721, N)
        self.wavelength_cm = 100 * wavelength

    # ------------------------------------------------------------------------- FCNN and LCMV weights
    def steer(self, theta):
        return np.exp(1j * np.sin(np.deg2rad(theta)) * self.kx)

    def direction_features(self, theta):
        """Features of one direction, as ENCODE_FCNN_INPUTS.m.
        'sincos_slots' (step 2): [sin, cos].
        'steering_slots' (step 3): [sin, cos, cos(phase_n), sin(phase_n)], phase_n = 2 pi x_n sin(theta),
        x_n = element positions in wavelengths, array centered."""
        s, c = np.sin(np.deg2rad(theta)), np.cos(np.deg2rad(theta))
        if self.encoding == "steering_slots":
            phase = 2 * np.pi * s * (self.positions_wl - self.positions_wl.mean())
            return np.concatenate(([s, c], np.cos(phase), np.sin(phase)))
        return np.array([s, c])

    def encode_inputs(self, theta_d, theta_j):
        """Network inputs. Step 1: [theta_d, theta_j]. Steps 2-3: as ENCODE_FCNN_INPUTS.m,
        features(theta_d) + K_MAX slots of [features, present](theta_j), jammers sorted, empty slots = 0."""
        if self.encoding == "angles":
            return np.array([theta_d, theta_j[0]], dtype=float)
        desired = self.direction_features(theta_d)
        f = desired.size
        x = np.zeros(f + self.k_max * (f + 1))
        x[:f] = desired
        for k, t in enumerate(sorted(theta_j)):
            start = f + k * (f + 1)
            x[start: start + f] = self.direction_features(t)
            x[start + f] = 1.0
        return x

    def activation(self, z):
        if self.activation_name == "tanh":
            return np.tanh(z)
        if self.activation_name == "silu":
            return z / (1.0 + np.exp(-z))
        return np.maximum(z, 0.0)

    def fcnn_weights(self, theta_d, theta_j):
        """Angles in -> weights out, as PREDICT_FCNN_WEIGHTS.m: encode, standardize, forward pass,
        unstandardize, and (steps 2-3) rescale so that w^H a(theta_d) = 1 exactly."""
        a = (self.encode_inputs(theta_d, theta_j) - self.input_mean) / self.input_std
        for l in range(self.num_layers):
            a = a @ self.layer_weights[l] + self.layer_biases[l]
            if l < self.num_layers - 1:
                a = self.activation(a)
        y = a * self.output_std + self.output_mean
        u = y[:self.n] + 1j * y[self.n:]
        if self.rescale:
            u = u / np.conj(np.vdot(u, self.steer(theta_d)))
        return u

    def lcmv_weights(self, theta_d, theta_j):
        k = len(theta_j)
        r = COMPUTE_LCMV_COVARIANCE(self.x_pos, self.y_pos, self.frequency_hz, self.noise_power,
                                    list(theta_j), [self.phi_deg] * k, [self.int_power] * k,
                                    self.diagonal_loading)
        w, _, _ = COMPUTE_LCMV_WEIGHTS(self.x_pos, self.y_pos, self.frequency_hz, theta_d, self.phi_deg,
                                       list(theta_j), [self.phi_deg] * k, r)
        return w

    # ------------------------------------------------------------------------- metrics (as EVALUATE_*.m)
    def pattern_db(self, w):
        resp = np.abs(self.a_scan @ w.conj())
        db = 20 * np.log10(np.maximum(resp, 1e-12))
        return db - db.max()

    def sinr_db(self, w, theta_d, theta_j):
        """Output SINR with the true (unloaded) interference-plus-noise covariance."""
        aj = np.stack([self.steer(t) for t in theta_j])                              # (K, N)
        r_in = self.noise_power * np.eye(self.n) + self.int_power * aj.T @ aj.conj()
        sig = self.signal_power * abs(np.vdot(w, self.steer(theta_d))) ** 2
        return float(10 * np.log10(sig / np.real(np.vdot(w, r_in @ w))))

    def metrics(self, w, theta_d, theta_j):
        gain = abs(np.vdot(w, self.steer(theta_d)))
        nulls = [float(20 * np.log10(max(abs(np.vdot(w, self.steer(t))) / gain, 1e-15))) for t in theta_j]
        pattern = self.pattern_db(w)
        return {
            "pattern_db": pattern.tolist(),
            "gain_desired_db": float(20 * np.log10(gain)),
            "null_depths_db": nulls,
            "worst_null_db": max(nulls),
            "sinr_db": self.sinr_db(w, theta_d, theta_j),
            # where the beam really points, and the level toward the user relative to the peak
            "peak_theta": float(PATTERN_THETA[int(np.argmax(pattern))]),
            "user_vs_peak_db": float(np.interp(theta_d, PATTERN_THETA, pattern)),
        }

    def describe(self):
        gaps = np.diff(self.positions_wl)
        return {
            "key": self.key, "label": ARRAY_LABELS[self.key], "geometry": self.geometry,
            "model_name": self.name, "layer_sizes": self.layer_sizes, "num_parameters": self.num_parameters,
            "num_elements": self.n, "frequency_hz": self.frequency_hz, "wavelength_cm": self.wavelength_cm,
            "positions_wavelengths": (self.positions_wl - self.positions_wl[0]).tolist(),
            "gaps_wavelengths": gaps.tolist(), "length_wavelengths": float(self.positions_wl[-1] - self.positions_wl[0]),
            "k_max": self.k_max, "theta_min": self.theta_range[0], "theta_max": self.theta_range[1],
            "min_separation": self.min_sep, "noise_power": self.noise_power, "jammer_power": self.int_power,
        }


# ----------------------------------------------------------------------------- load the networks
REQUESTED = [k.strip().lower() for k in os.environ.get("FCNN_MODELS", "").split(",") if k.strip()]
if REQUESTED:
    unknown = [k for k in REQUESTED if k not in MODEL_FILES]
    if unknown:
        raise ValueError(f"FCNN_MODELS: unknown network(s) {unknown}; use step1, step2 and/or step3.")
    KEYS = REQUESTED
else:
    KEYS = [k for k in ("step2", "step3") if (MODEL_FOLDER / MODEL_FILES[k]).exists()] or ["step1"]
MODELS = {}
for key in KEYS:
    path = MODEL_FOLDER / MODEL_FILES[key]
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run the MAIN script then EXPORT_FCNN_MODEL "
                                f"in the {key.upper()} folder (MATLAB) first.")
    MODELS[key] = FcnnModel(key, path)
    print(f"[model] {path.name}: {MODELS[key].name}", flush=True)
DEFAULT_KEY = KEYS[0]

# ----------------------------------------------------------------------------- API
app = FastAPI(title="Antenna-array anti-jamming: FCNN (MATLAB) vs LCMV")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


class Scenario(BaseModel):
    theta_desired: float = Field(10.0, description="Desired user direction [deg]")
    jammers: List[float] = Field(..., min_length=1, max_length=4, description="Jammer directions [deg]")
    model: Optional[str] = Field(None, description="Network / array: 'step2' (uniform) or 'step3' (non-uniform)")


@app.get("/api/config")
def config():
    return {"models": [m.describe() for m in MODELS.values()], "default": DEFAULT_KEY,
            "timing_repeats": TIMING_REPEATS}


@app.post("/api/run")
async def run(s: Scenario):  # async: runs on the main thread, which gives clean, repeatable timings
    key = (s.model or DEFAULT_KEY).lower()
    if key not in MODELS:
        raise HTTPException(422, f"Unknown network '{key}'. Available: {', '.join(MODELS)}.")
    m = MODELS[key]
    td, tj = s.theta_desired, sorted(s.jammers)
    if len(tj) > m.k_max:
        raise HTTPException(422, f"This network was trained with {m.k_max} jammer(s) at most.")
    allang = sorted([td] + tj)
    if any(not (m.theta_range[0] <= a <= m.theta_range[1]) for a in allang):
        raise HTTPException(422, f"All angles must lie in [{m.theta_range[0]:.0f}, {m.theta_range[1]:.0f}] degrees "
                                 "(the range the network was trained on).")
    gaps = np.diff(allang)
    if len(gaps) and gaps.min() < m.min_sep:
        raise HTTPException(422, f"Any two directions (desired user included) must be at least "
                                 f"{m.min_sep:g} degrees apart with this array (the minimum separation used in training).")

    # Both timings: angles in -> weights out (no HTTP, no pattern/metrics computation)
    w_nn, t_nn = timed(m.fcnn_weights, td, tj)
    try:
        w_lc, t_lc = timed(m.lcmv_weights, td, tj)
    except ValueError as e:
        raise HTTPException(422, str(e))

    print(f"[run] {key} K={len(tj)} user={td:g} jammers={tj} | "
          f"Neural network: {t_nn * 1e6:8.1f} us | LCMV: {t_lc * 1e6:8.1f} us | LCMV/NN = {t_lc / t_nn:.2f}x", flush=True)

    return {
        "model": key,
        "theta": PATTERN_THETA.tolist(),
        "desired": td, "jammers": tj,
        "fcnn": {"time_us": t_nn * 1e6, **m.metrics(w_nn, td, tj)},
        "lcmv": {"time_us": t_lc * 1e6, **m.metrics(w_lc, td, tj)},
        "speedup": t_lc / t_nn,
        "timing_repeats": TIMING_REPEATS,
    }
