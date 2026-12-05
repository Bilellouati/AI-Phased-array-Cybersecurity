# Step 3: Non-Uniform Array for Close Jammers

Step 2 used a uniform λ/2 array and required every pair of directions to be at least 8° apart. When a jammer comes closer to the user, the array cannot separate them: LCMV still places the null, but the beam moves away from the user and the SINR drops. This step:

- replaces the uniform array with a **non-uniform array** of the same 8 elements, whose positions are optimized for close jammers;
- trains the FCNN of step 2 (1 to 4 jammers, FCNN-MSE and FCNN-PHYSICS) on this array, with directions down to **4° apart**;
- gives the network the **steering-vector phases** as inputs (94 inputs instead of 14), without which it cannot learn the long, irregular array.

## Quick start

```matlab
MAIN_FCNN_LCMV_NON_UNIFORM      % dataset, two networks, results (about 70 min)
COMPARE_WITH_UNIFORM_ARRAY      % non-uniform vs. uniform array on the same scenarios
```

| | |
|---|---|
| Software | MATLAB R2024b or later; no toolbox required |
| Run time | About 70 minutes on a laptop CPU (two networks of up to 200 epochs) |
| Outputs | Command-window summary, result files and figures in `OUTPUT/` |

All parameters are defined at the top of `MAIN_FCNN_LCMV_NON_UNIFORM.m`. `COMPARE_WITH_UNIFORM_ARRAY.m` also needs the step 2 results (`../STEP2_FCNN_LCMV_MULTI_JAMMER/OUTPUT/FCNN_RESULTS.mat`).

## Why a non-uniform array

The main lobe of the 8-element λ/2 array is about 13° wide. A jammer 5° from the user is inside it. To null that jammer, LCMV must move the beam peak away from the user, and the user loses gain: with one jammer 5° away, the median SINR is 3.3 dB instead of 9 dB.

A longer array has a narrower beam. With the same 8 elements, a longer array needs larger gaps. Equal 1λ gaps create grating lobes, which are copies of the main lobe where a jammer cannot be rejected without also rejecting the user. Unequal gaps spread these lobes out. `../TEST_ARRAY_GEOMETRY/TEST_ARRAY_GEOMETRY.m` compares the three options (uniform λ/2, uniform 1λ, non-uniform) as a function of the user-jammer separation.

## Array

| Gap | 1–2 | 2–3 | 3–4 | 4–5 | 5–6 | 6–7 | 7–8 |
|---|---|---|---|---|---|---|---|
| λ | 0.50 | 1.16 | 0.56 | 1.71 | 1.19 | 1.11 | 0.77 |
| cm (3 GHz) | 5.0 | 11.6 | 5.6 | 17.1 | 11.9 | 11.1 | 7.7 |

Positions: [0, 0.5, 1.66, 2.22, 3.93, 5.12, 6.23, 7] λ. The total length is 7λ (70 cm), twice the uniform array, and every gap is at least λ/2.

## How the positions were chosen

The positions are optimized, not random. The model used is the **LCMV beamformer and its signal model** (steering vectors, 20 dB jammers, unit noise, diagonal loading 10⁻³), the same as in steps 1 and 2. The neural network plays no role in this choice: the array is chosen first, and the network then learns LCMV on it.

`OPTIMIZE_ELEMENT_POSITIONS.m`:

- **Scenarios.** 600 random design scenarios (150 for each K = 1 to 4), directions uniform in [−60°, 60°], any two at least 4° apart.
- **Criterion.** For a given array, LCMV is computed for each scenario, and the output SINR is measured. The score is mean(SINR) + mean(worst 10 % of the SINR), in dB. The second term protects the worst cases, such as a jammer on a grating lobe of the user.
- **Parametrization.** The 7 gaps are written as gap = 0.5λ + (spare length) × softmax(z). Every z gives a valid array (length 7λ, every gap ≥ λ/2), so the search is unconstrained.
- **Search.** `fminsearch` (base MATLAB) from 8 starting arrays: the uniform one, a hand-picked one, and 6 random ones. The best result is kept.
- **Check.** The best array is scored again on 4,000 independent scenarios, never used in the optimization.

This gives a **good local optimum, not a proven global one**: the criterion is not convex and the search is local. The robustness study below measures how good it is.

## Robustness of the positions

`STUDY_POSITION_ROBUSTNESS.m` scores every array on the same 4,000 check scenarios, with the same criterion (higher is better). Close: a pair of directions less than 8° apart.

| Array | Score | Median SINR, separated | Median SINR, close | 5th percentile, close |
|---|---|---|---|---|
| **Optimized (used)** | **13.03 dB** | 8.28 dB | 7.50 dB | 4.88 dB |
| Hand-picked | 11.93 dB | 8.37 dB | 7.44 dB | 3.62 dB |
| Uniform λ/2 | 6.25 dB | 8.85 dB | 4.91 dB | −4.48 dB |
| Minimum redundancy (11.5λ) | 12.54 dB | 8.05 dB | 7.14 dB | 4.33 dB |

1. **Restarts.** 36 optimizations (3 design sets × 12 starts) score 12.27 to 13.28 dB. The array used scores 13.03 dB, the median. The best one found (13.28 dB) is 0.25 dB better, a small difference compared with the 6.8 dB gained over the uniform array.
2. **Build errors.** Random position errors of standard deviation 0.01 / 0.02 / 0.05 / 0.10λ change the score by 0.00 / −0.04 / −0.17 / −0.59 dB on average (50 draws each). The uniform array loses as much (−0.00 / −0.05 / −0.20 / −0.53 dB): the optimized array is not fragile.
3. **Length.** The array optimized for each length scores 8.56 dB at 4λ, 11.35 dB at 5λ, 12.86 dB at 6λ, 13.03 dB at 7λ, 13.22 dB at 8λ, 13.23 dB at 9λ, then 12.5 dB at 10λ and 11.5λ. 7λ is on the plateau: going longer gains at most 0.2 dB, for a larger antenna.
4. **References.** Among 300 random arrays of length 7λ (gaps ≥ λ/2), the scores range from 9.03 to 13.07 dB (median 12.05 dB). The optimized array is better than 99.7 % of them. It also beats the minimum-redundancy array [0, 1, 4, 10, 16, 18, 21, 23] × λ/2, a classical non-uniform design, although that array is longer (11.5λ).

Outputs: `OUTPUT/ROBUSTNESS/` (`ROBUSTNESS_SUMMARY.txt`, `FIG_ROBUSTNESS.png`).

## Dataset

As in step 2, except for the array and the separation:

- **Labels.** LCMV on the non-uniform array: unit response toward the user, a null toward every jammer.
- **Directions.** Continuous, uniform in [−60°, 60°]. Any two directions (user included) are at least **4°** apart (8° in step 2).
- **Size and split.** 30,000 scenarios per K, so 120,000 scenarios. 96,000 training, 12,000 validation and 12,000 test scenarios, split per K with a fixed seed. No test scenario is used in training (checked).

## Network inputs

The network, loss and optimizer are those of step 2. Only the inputs change.

| | Step 2 (14 inputs) | Step 3 (94 inputs) |
|---|---|---|
| Each direction θ | sin θ, cos θ | sin θ, cos θ, cos(2π xₙ sin θ) and sin(2π xₙ sin θ) for the 8 elements |
| User | 2 | 18 |
| Each of the 4 jammer slots | 2 + presence flag = 3 | 18 + presence flag = 19 |
| Total | 2 + 4 × 3 = 14 | 18 + 4 × 19 = 94 |

xₙ is the position of element n in wavelengths, with the array centered. The added values are the real and imaginary parts of the steering vector a(θ). As in step 2, the jammers are sorted by angle and empty slots are set to 0.

**Why.** On the 7λ irregular array, the phases 2π xₙ sin θ turn by up to 38 rad across ±60°. The LCMV weights oscillate quickly with the angles, and a network given only sin θ and cos θ cannot follow them. With the phases computed exactly, the network only has to learn how to combine them.

**Effect.** With the same network, data and training, the validation MSE of FCNN-MSE drops from 4.3 × 10⁻² (sin/cos inputs) to 7.4 × 10⁻³, 6 times lower.

## Network

| | |
|---|---|
| Inputs (94) | See above |
| Outputs (16) | Re and Im of w / ‖w‖ (standardized), rescaled after prediction so that wᴴ a(θ_d) = 1 exactly |
| Architecture | 94 → 512 → 512 → 512 → 512 → 16, SiLU hidden layers, linear output |
| Parameters | 844,816 |
| Loss | FCNN-MSE: MSE. FCNN-PHYSICS: MSE + mean \|uᴴ a(θ_j)\|² over the jammers of each scenario |
| Optimizer | AdamW, batch 256, learning rate 10⁻³ → 10⁻⁵ (cosine), weight decay 10⁻⁴, 200 epochs |
| Regularization | Early stopping on the validation loss (patience 20 epochs) |
| Best epoch | FCNN-MSE: 171 of 191. FCNN-PHYSICS: 140 of 160 |

## Results

Results are on the 12,000 test scenarios (3,000 per K), directions at least 4° apart.

| K | Median worst null, FCNN-MSE | Median worst null, FCNN-PHYSICS | Worst null ≤ −40 dB (PHYSICS) | Median SINR loss (PHYSICS) |
|---|---|---|---|---|
| 1 | −52.7 dB | **−51.1 dB** | 99.8 % | 0.025 dB |
| 2 | −40.0 dB | **−41.0 dB** | 60.6 % | 0.29 dB |
| 3 | −30.3 dB | **−31.7 dB** | 2.9 % | 2.21 dB |
| 4 | −22.5 dB | **−24.1 dB** | 0.0 % | 6.82 dB |
| all | −35.2 dB | **−36.5 dB** | 40.8 % | 0.81 dB |

The desired gain is exact by construction (largest error 4 × 10⁻¹⁵ dB).

**Effect of the inputs** (FCNN-PHYSICS, median worst null):

| K | sin/cos inputs (14) | steering inputs (94) | Step 2, uniform array |
|---|---|---|---|
| 1 | −43.2 dB | **−51.1 dB** | −67.2 dB |
| 2 | −29.4 dB | **−41.0 dB** | −54.3 dB |
| 3 | −21.9 dB | **−31.7 dB** | −47.4 dB |
| 4 | −16.0 dB | **−24.1 dB** | −42.6 dB |
| all | −25.6 dB | **−36.5 dB** | −51.1 dB |

- **Inputs:** the steering inputs deepen the nulls by 8 to 12 dB for every K, and divide the median SINR loss by 7 (5.57 → 0.81 dB).
- **Limits:** the network is still behind step 2 by 13 to 19 dB. The task is harder: directions can be 4° apart instead of 8°, and on the longer array the weights change faster with the angles. With 3 or 4 jammers, a small weight error is enough to fill a null and the SINR loss reaches 2 to 7 dB.

## Non-uniform vs. uniform array

`COMPARE_WITH_UNIFORM_ARRAY.m` evaluates LCMV and the networks on the same 12,000 step 3 test scenarios, for both arrays. Close: a pair of directions less than 8° apart (29.9 % of the scenarios). The best possible SINR is 9.03 dB. Beam on user: the user is within 1 dB of the beam maximum.

| Method | Separated: median SINR | Close: median SINR | Close: 5th percentile SINR | Close: beam on user | Close: median worst null |
|---|---|---|---|---|---|
| LCMV, uniform | 8.86 dB | 4.95 dB | −4.61 dB | 33.5 % | exact |
| FCNN step 2, uniform* | 8.82 dB | 3.00 dB | −13.90 dB | 33.8 % | −29.8 dB |
| LCMV, non-uniform | 8.25 dB | **7.49 dB** | **4.51 dB** | **83.1 %** | exact |
| FCNN step 3, non-uniform | 7.81 dB | 3.44 dB | −4.91 dB | 84.4 % | −28.4 dB |

*Step 2 was trained with directions at least 8° apart, so close scenarios are outside its training domain.

Median SINR in close scenarios, per number of jammers:

| Method | K = 1 | K = 2 | K = 3 | K = 4 |
|---|---|---|---|---|
| LCMV, uniform | 4.36 dB | 4.80 dB | 5.22 dB | 4.99 dB |
| LCMV, non-uniform | 8.68 dB | 8.17 dB | 7.64 dB | 6.94 dB |
| FCNN step 3, non-uniform | 8.63 dB | 7.66 dB | 4.90 dB | −0.22 dB |

- **Array:** with close jammers, the non-uniform array raises the median SINR of LCMV from 4.95 to 7.49 dB, its 5th percentile from −4.61 to +4.51 dB, and keeps the beam on the user in 83 % of the cases instead of 34 %. The cost on separated scenarios is 0.6 dB.
- **Network:** with sin/cos inputs, FCNN step 3 reached −3.43 dB median SINR in close scenarios. With steering inputs it reaches 3.44 dB. It follows LCMV for 1 or 2 jammers (8.63 / 7.66 dB) but not yet for 3 or 4 (4.90 / −0.22 dB).

**Latency per scenario** (FCNN-PHYSICS, K = 4): LCMV about 90 µs, FCNN about 680 µs for a single scenario and about 50 µs in batch. As in step 2, the closed-form LCMV is fast for N = 8; this step evaluates accuracy.

## Files

| File | Role |
|---|---|
| `MAIN_FCNN_LCMV_NON_UNIFORM.m` | Parameters (positions, input encoding) and full workflow |
| `GENERATE_NON_UNIFORM_ARRAY_GEOMETRY.m` | Array of given element positions |
| `OPTIMIZE_ELEMENT_POSITIONS.m` | Choice of the positions (LCMV SINR criterion, fminsearch) |
| `STUDY_POSITION_ROBUSTNESS.m` | Restarts, build errors, array length, random and minimum-redundancy arrays |
| `GENERATE_MULTI_JAMMER_DATASET.m` | Random scenarios (≥ 4° apart) and their LCMV weights |
| `SPLIT_MULTI_JAMMER_DATASET.m` | Training / validation / test split per K, with an overlap check |
| `ENCODE_FCNN_INPUTS.m` | Directions → 94 network inputs (`steering_slots`), or 14 (`sincos_slots`, step 2) |
| `TRAIN_FCNN_MODEL.m`, `COMPUTE_FCNN_LOSS.m` | Training (AdamW, cosine learning rate, early stopping) and MSE + physics loss |
| `FORWARD_FCNN_NETWORK.m` | Forward pass |
| `PREDICT_FCNN_WEIGHTS.m` | Directions → complex weights, rescaled toward the user |
| `EVALUATE_MULTI_JAMMER_PERFORMANCE.m` | Per-scenario metrics and statistics per K |
| `MEASURE_COMPUTATION_TIME.m` | LCMV and FCNN latency per K |
| `PRINT_MULTI_JAMMER_SUMMARY.m` | Experiment summary |
| `PLOT_MULTI_JAMMER_RESULTS.m` | Training curves, patterns, metrics per K, null-depth distributions |
| `WRITE_MULTI_JAMMER_OUTPUT.m` | Result files and figures |
| `COMPUTE_LCMV_*.m` | LCMV beamformer and array model |
| `COMPARE_WITH_UNIFORM_ARRAY.m` | Non-uniform vs. uniform array, LCMV and networks, separated and close scenarios |
| `TEST_FCNN_ANGLES.m` | One-cell test: choose θ_d and 1 to 4 jammers, compare both networks with LCMV (Ctrl+Enter) |
| `PLOT_WEIGHT_EXAMPLES.m`, `PLOT_WEIGHT_COMPARISON.m` | Pictures of the LCMV and network weights (median test scenario of each K) |
| `EXPORT_FCNN_MODEL.m` | Export of FCNN-PHYSICS for the web interface (`../INTERFACE/`), with its input encoding |

The scripts after `MAIN_FCNN_LCMV_NON_UNIFORM.m` read `OUTPUT/FCNN_RESULTS.mat`, so run the MAIN first. They never modify the MAIN results. `OPTIMIZE_ELEMENT_POSITIONS.m` and `STUDY_POSITION_ROBUSTNESS.m` do not need the MAIN; the positions they produce are copied by hand into the MAIN.
