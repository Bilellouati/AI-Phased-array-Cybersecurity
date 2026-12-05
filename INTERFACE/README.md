# ArrayShield: Web Interface for the FCNN Beamformer

A web page to test a trained network on any scenario. You choose the antenna array (uniform or non-uniform), the number of jammers (1 to 4), and enter the direction of the desired user and of each jammer. The page then shows:
- the element positions of the chosen array, to scale, with the distance between neighbours in wavelengths and in centimetres;
- the radiation pattern of the FCNN trained in MATLAB;
- the radiation pattern of the reference LCMV beamformer;
- the desired gain, the null depth toward each jammer, the output SINR, the direction of the beam maximum and the level toward the user relative to that maximum, for each method.

```
INTERFACE/
├── backend/      FastAPI: main.py, lcmv/ (Python LCMV solver), model/ (exported networks)
└── frontend/     Next.js: app/page.tsx, components/PatternChart.tsx, PolarChart.tsx, ArrayGeometry.tsx, PositionDesign.tsx
```

## How it works

1. The MAIN script of a step trains the network in MATLAB.
2. `EXPORT_FCNN_MODEL.m` of that step saves the trained network and the fixed scenario to `backend/model/`:

   | Step | MATLAB folder | Exported file | Jammers |
   |---|---|---|---|
   | 1 | `STEP1_FCNN_LCMV/` | `FCNN_STEP1_MODEL.mat` | 1 |
   | 2 | `STEP2_FCNN_LCMV_MULTI_JAMMER/` | `FCNN_STEP2_MODEL.mat` (FCNN-PHYSICS, uniform array) | 1 to 4 |
   | 3 | `STEP3_FCNN_LCMV_NON_UNIFORM/` | `FCNN_STEP3_MODEL.mat` (FCNN-PHYSICS, non-uniform array) | 1 to 4 |

3. The backend reads these files. It runs, in numpy, the same steps as `PREDICT_FCNN_WEIGHTS.m`:
   - encoding of the directions (step 1: the two angles; step 2: sine, cosine and presence flag of each slot; step 3: the same plus the steering-vector phases 2π·xₙ·sin θ of every element), read from the `INPUT_ENCODING` field of the exported model;
   - standardization, forward pass, unstandardization;
   - for steps 2 and 3, rescaling so that `w' a(θ_d) = 1` exactly.

   The page therefore shows exactly the weights predicted by the MATLAB code. MATLAB is not needed at run time.
4. For the same scenario and the same array, the backend also solves the reference LCMV problem. It then returns both patterns and the metrics.

**Choosing the array.** The backend loads every available network among steps 2 and 3, and the page shows a **Uniform / Non-uniform** switch:

| Array | Network | Element positions [λ] | Length | Minimum separation |
|---|---|---|---|---|
| Uniform | step 2 | 0, 0.5, 1, …, 3.5 (equal gaps of 0.5λ) | 3.5λ (35 cm at 3 GHz) | 8° |
| Non-uniform | step 3 | 0, 0.5, 1.66, 2.22, 3.93, 5.12, 6.23, 7 (optimized) | 7λ (70 cm at 3 GHz) | 4° |

The non-uniform positions are not random: `STEP3_FCNN_LCMV_NON_UNIFORM/OPTIMIZE_ELEMENT_POSITIONS.m` chose them to keep a high SINR when jammers are close to the user. Under the non-uniform array, the panel **How were these distances computed?** explains the optimization (LCMV on random scenarios, SINR score, `fminsearch` on the gaps), shows how each position follows from the gaps, and summarizes the robustness study (`STUDY_POSITION_ROBUSTNESS.m`). The page adapts to the chosen network: number of jammers, angular range and minimum separation come from its exported file.

The step-1 network is used only when neither the step-2 nor the step-3 file exists. To choose the networks explicitly, set for example `FCNN_MODELS=step2,step3` or `FCNN_MODELS=step1` before starting the backend.

## Getting started

**Requirements:**
- Python 3.10 or later;
- Node.js 18 or later;
- MATLAB, once, to export the model.

**1. Export the trained networks** in MATLAB. For the uniform array, from `STEP2_FCNN_LCMV_MULTI_JAMMER/`:

```matlab
MAIN_FCNN_LCMV_MULTI_JAMMER   % trains the networks (skip if OUTPUT/FCNN_RESULTS.mat exists)
EXPORT_FCNN_MODEL             % writes INTERFACE/backend/model/FCNN_STEP2_MODEL.mat
```

For the non-uniform array, run `MAIN_FCNN_LCMV_NON_UNIFORM` then `EXPORT_FCNN_MODEL` from `STEP3_FCNN_LCMV_NON_UNIFORM/`. For step 1, run `MAIN_FCNN_LCMV` then `EXPORT_FCNN_MODEL` from `STEP1_FCNN_LCMV/`.

**2. Start the API** (http://localhost:8000, documentation at `/docs`):

```bash
cd INTERFACE/backend
pip install -r requirements.txt
python -m uvicorn main:app --port 8000
```

**3. Start the web page** (http://localhost:3000) in a second terminal:

```bash
cd INTERFACE/frontend
npm install
node node_modules/next/dist/bin/next dev -p 3000
```

`npm run dev` also works, unless the folder path contains a `;`, which breaks npm's command lookup on Windows.

## Input limits

A network is valid only in the conditions it was trained on. Outside them, the API refuses the request with an explanation.

| Limit | Step 1 network | Step 2 network (uniform) | Step 3 network (non-uniform) |
|---|---|---|---|
| Angles | −60° to 60° | −60° to 60° | −60° to 60° |
| Separation between any two directions | at least 5° | at least 8° | at least 4° |
| Number of jammers | 1 | 1 to 4 | 1 to 4 |

## API

| Request | Returns |
|---|---|
| `GET /api/config` | For each loaded network: array (element positions and gaps), scenario, training limits and network description |
| `POST /api/run`, body `{"theta_desired": 10, "jammers": [-40, 15], "model": "step3"}` | Both patterns (721 points, −90° to 90°, normalized to their peak), desired gain, null depth toward each jammer, output SINR, beam maximum, level toward the user relative to the maximum and run time of each method. `model` is `step2` (uniform) or `step3` (non-uniform); without it, the first loaded network is used |

The metrics follow the definitions of the MATLAB evaluation functions. The null depth is relative to the desired response, and the SINR uses the interference-plus-noise covariance without diagonal loading.

## Timing

Times are measured for **one scenario on the server CPU**, from the angles to the weights. Each time is the median of 5 batches of 100 calls, after one warm-up call. The FCNN time covers encoding, standardization, the forward pass and rebuilding the complex weights. The LCMV time covers the covariance and the constrained solve. For a single 8-element scenario, LCMV has a closed form and is already fast, so the page reports the measured ratio and does not claim a speed-up.
