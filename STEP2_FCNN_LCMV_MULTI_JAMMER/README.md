# Step 2: One FCNN for 1 to 4 Jammers

Step 1 learned the LCMV beamformer for one jammer. Here a single fully connected neural network (FCNN) predicts the complex weights of the array for **1 to 4 jammers**, from the direction of the desired user and of each jammer. LCMV gives the training labels and is the reference.

Two networks with the same architecture are compared:

- **FCNN-MSE** imitates the LCMV weights;
- **FCNN-PHYSICS** also minimizes the array response toward the jammers, which deepens the nulls.

## Quick start

```matlab
MAIN_FCNN_LCMV_MULTI_JAMMER
```

| | |
|---|---|
| Software | MATLAB R2024b or later; no toolbox required |
| Run time | About 50 minutes on a laptop CPU (two networks of 200 epochs) |
| Outputs | Command-window summary, result files and figures in `OUTPUT/` |

All parameters are defined at the top of `MAIN_FCNN_LCMV_MULTI_JAMMER.m`.

## Scenario

| Parameter | Value |
|---|---|
| Array | Linear, 8 isotropic elements, λ/2 spacing |
| Frequency | 3 GHz |
| Angular convention | θ from broadside (+z), cut φ = 0° |
| Sources | 1 desired user, K = 1 to 4 jammers |
| Noise power | 1 |
| Power of each jammer | 20 dB above noise |
| Diagonal loading | 10⁻³ |

## Dataset

- **Labels.** For each scenario, LCMV gives unit response toward the user and a null toward every jammer.
- **Directions.** Continuous, drawn uniformly in [−60°, 60°]. Any two directions (user included) are at least 8° apart.
- **Size.** 30,000 scenarios for each K, so 120,000 scenarios.
- **Split.** 80 / 10 / 10 % for each K, with a fixed seed: 96,000 training, 12,000 validation and 12,000 test scenarios. The code checks that no test scenario is used in training.

## Network

| | |
|---|---|
| Inputs (14) | sin θ_d, cos θ_d, then 4 jammer slots of [sin θ_j, cos θ_j, present]; jammers sorted, empty slots set to 0 |
| Outputs (16) | Re and Im of w / ‖w‖ (standardized) |
| Rescaling | after prediction, w is divided by conj(wᴴ a(θ_d)), so that wᴴ a(θ_d) = 1 exactly |
| Architecture | 14 → 512 → 512 → 512 → 512 → 16, SiLU hidden layers, linear output |
| Parameters | 803,856 |
| Loss | FCNN-MSE: MSE. FCNN-PHYSICS: MSE + mean \|uᴴ a(θ_j)\|² over the jammers of each scenario |
| Optimizer | AdamW, batch 256, learning rate 10⁻³ → 10⁻⁵ (cosine), weight decay 10⁻⁴, 200 epochs |
| Regularization | Early stopping on the validation loss (patience 20 epochs) |

The sine and cosine inputs avoid the jump of the angle at the edges, and the presence flags tell the network how many jammers there are. The network, backpropagation and optimizer are implemented in base MATLAB, in single precision.

## Evaluation metrics

The metrics are those of step 1, computed toward every jammer. The **worst null** of a scenario is its shallowest null (maximum over its jammers): a scenario succeeds only if all its jammers are rejected.

## Results

Results are on the 12,000 test scenarios (3,000 per K).

| K | Median worst null, FCNN-MSE | Median worst null, FCNN-PHYSICS | Worst null ≤ −40 dB (PHYSICS) | Median SINR loss (PHYSICS) |
|---|---|---|---|---|
| 1 | −65.2 dB | **−67.2 dB** | 100.0 % | 0.001 dB |
| 2 | −51.3 dB | **−54.3 dB** | 99.0 % | 0.015 dB |
| 3 | −44.9 dB | **−47.4 dB** | 90.6 % | 0.083 dB |
| 4 | −40.8 dB | **−42.6 dB** | 66.5 % | 0.245 dB |
| all | −48.6 dB | **−51.1 dB** | 89.0 % | 0.034 dB |

- **Desired gain:** exact by construction (largest error 4 × 10⁻¹⁵ dB).
- **Physics loss:** FCNN-PHYSICS gives nulls 2 to 3 dB deeper than FCNN-MSE for every K, and halves the SINR loss.
- **Training length:** with 80 epochs instead of 200, the median worst null of FCNN-PHYSICS (all K) is −45.4 dB instead of −51.1 dB.
- **Limits:** the task gets harder with K. With 4 jammers, the 5 constraints (user + 4 nulls) use 5 of the 8 degrees of freedom of the array, and a small weight error is enough to fill a null.

**Latency per scenario** (FCNN-PHYSICS, K = 4):

| Method | Time |
|---|---|
| LCMV (covariance construction + linear solve) | about 30 µs |
| FCNN, single scenario | about 250 µs |
| FCNN, batched | about 35 µs |

The network has 800,000 parameters, so for N = 8 it is slower than the closed-form LCMV. As in step 1, this step evaluates accuracy. Latency gains are expected for problems without a closed-form solution.

## Dataset size

`STUDY_DATASET_SIZE.m` trains FCNN-PHYSICS on nested subsets of the training set (the same share of each K), and evaluates every network on the same 12,000 test scenarios. The validation set shrinks in the same ratio. Smaller sets are trained for more epochs (200 × full size / size, at most 400 epochs), so that they are not penalized by a shorter training. The full-size network is the one of the MAIN run.

Median worst null:

| Training scenarios | Share | K = 1 | K = 2 | K = 3 | K = 4 | All K | Worst null ≤ −40 dB |
|---|---|---|---|---|---|---|---|
| 3,000 | 3 % | −38.3 dB | −28.2 dB | −23.1 dB | −19.0 dB | −26.2 dB | 11.2 % |
| 6,000 | 6 % | −50.1 dB | −36.8 dB | −29.8 dB | −24.3 dB | −33.7 dB | 32.6 % |
| 12,000 | 12.5 % | −56.6 dB | −41.9 dB | −34.9 dB | −29.7 dB | −38.9 dB | 46.4 % |
| 24,000 | 25 % | −62.7 dB | −48.5 dB | −40.3 dB | −34.7 dB | −44.7 dB | 66.0 % |
| 48,000 | 50 % | −66.6 dB | −53.9 dB | −45.8 dB | −40.1 dB | −50.1 dB | 82.7 % |
| 96,000 | 100 % | −67.2 dB | −54.3 dB | −47.4 dB | −42.6 dB | −51.1 dB | 89.0 % |

- **1 or 2 jammers:** half the data is enough. With 48,000 scenarios, the median worst null is within 0.6 dB of the full set.
- **3 or 4 jammers:** the network still gains from more data. Half the data costs 1.6 dB (K = 3) and 2.5 dB (K = 4), and the share of scenarios at or below −40 dB drops from 89.0 % to 82.7 %.
- **Consequence:** the dataset is not too large overall, but it is badly shared. The next datasets should hold fewer scenarios with 1 jammer and more with 3 or 4 jammers.
- **Caveat:** the 400-epoch cap gives the sets of 24,000 scenarios or fewer fewer gradient updates than the full set. As a check, the 24,000-scenario network was retrained separately for 800 epochs, the same number of updates as the full set. Its median worst null is −67.4 / −52.3 / −42.1 / −35.2 dB for K = 1 to 4 (all K: −47.2 dB, 70.0 % at or below −40 dB). With one jammer, a quarter of the data already matches the full set; with 3 or 4 jammers, it stays 5 to 7 dB behind. The conclusion is unchanged.

## Files

| File | Role |
|---|---|
| `MAIN_FCNN_LCMV_MULTI_JAMMER.m` | Parameters and full workflow |
| `GENERATE_MULTI_JAMMER_DATASET.m` | Random scenarios and their LCMV weights |
| `SPLIT_MULTI_JAMMER_DATASET.m` | Training / validation / test split per K, with an overlap check |
| `ENCODE_FCNN_INPUTS.m` | Directions → 14 network inputs |
| `TRAIN_FCNN_MODEL.m`, `COMPUTE_FCNN_LOSS.m` | Training (AdamW, cosine learning rate, early stopping) and MSE + physics loss |
| `FORWARD_FCNN_NETWORK.m` | Forward pass |
| `PREDICT_FCNN_WEIGHTS.m` | Directions → complex weights, rescaled toward the user |
| `EVALUATE_MULTI_JAMMER_PERFORMANCE.m` | Per-scenario metrics and statistics per K |
| `MEASURE_COMPUTATION_TIME.m` | LCMV and FCNN latency per K |
| `PRINT_MULTI_JAMMER_SUMMARY.m` | Experiment summary |
| `PLOT_MULTI_JAMMER_RESULTS.m` | Training curves, patterns, metrics per K, null-depth distributions |
| `WRITE_MULTI_JAMMER_OUTPUT.m` | Result files and figures |
| `GENERATE_LCMV_ARRAY_GEOMETRY.m`, `COMPUTE_LCMV_*.m` | LCMV beamformer and array model |
| `TEST_FCNN_ANGLES.m` | One-cell test: choose θ_d and 1 to 4 jammers, compare both networks with LCMV (Ctrl+Enter) |
| `PLOT_WEIGHT_EXAMPLES.m`, `PLOT_WEIGHT_COMPARISON.m` | Pictures of the LCMV and network weights (median test scenario of each K) |
| `STUDY_DATASET_SIZE.m`, `SUBSAMPLE_MULTI_JAMMER_SET.m` | Performance versus the number of training scenarios |
| `EXPORT_FCNN_MODEL.m` | Export of FCNN-PHYSICS for the web interface (`../INTERFACE/`) |

The scripts after `MAIN_FCNN_LCMV_MULTI_JAMMER.m` read `OUTPUT/FCNN_RESULTS.mat`, so run the MAIN first. They never modify the MAIN results.
