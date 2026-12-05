# AI-Driven Real-Time Array Reconfiguration for Physical-Layer Cybersecurity

Deep learning for real-time phased-array beamforming. A neural network gives the complex excitation weights of an antenna array. The array keeps full gain toward the legitimate user and places deep nulls toward jammers.

---

## Motivation

Wireless and satellite links increasingly operate in dynamic environments exposed to interference, jamming and unauthorized receivers. A phased antenna array can counter these threats by shaping its radiation pattern electronically. It does this by setting the amplitude and phase of each element:

- a **beam** toward the legitimate user;
- **nulls** toward jammers and eavesdroppers.

Classical synthesis methods (convex optimization, genetic algorithms, particle swarm optimization) compute these excitations iteratively. They are too slow to follow fast-changing or moving threats. This project studies neural networks that learn the mapping from the scenario to the optimal excitations. Once trained, a single forward pass replaces the iterative solver.

## Problem formulation

Consider an array of $N$ elements with complex weights $w_n = \alpha_n e^{j\varphi_n}$. For a linear array with element positions $x_n$, the array factor is:

$$
AF(\theta) = \sum_{n=1}^{N} w_n \, e^{\,j k x_n \sin\theta}, \qquad k = \frac{2\pi}{\lambda}
$$

Given the direction of the desired user $\theta_d$, the directions of $K$ jammers $\theta_1, \dots, \theta_K$, the array geometry and the operating frequency, find $\mathbf{w}$ such that:

| Requirement | Purpose |
|---|---|
| High gain toward $\theta_d$ | Maintain the legitimate link |
| Deep nulls toward each $\theta_k$ | Reject the jammers |
| Low sidelobe level | Limit unwanted radiation elsewhere |

The weights must be computed with very low latency, as the scenario evolves.

## Approach

```
 Scenario                      Neural network          Array weights          Reconfigured pattern
 (user and jammer        ──►   (trained offline)  ──►  (α_n, φ_n)       ──►   beam → user
  directions)                                                                 nulls → jammers
```

1. **Generate optimal solutions.** The linearly constrained minimum variance (LCMV) beamformer computes the optimal weights for a large set of scenarios. It gives unit response toward the user and an exact null toward every jammer:

   $$\mathbf{w} = \mathbf{R}^{-1}\mathbf{C}\,(\mathbf{C}^H\mathbf{R}^{-1}\mathbf{C})^{-1}\mathbf{f}$$

2. **Train the model.** A fully connected neural network (FCNN) learns the mapping from the directions to the weights.
3. **Evaluate on unseen scenarios.** The network is compared with LCMV on scenarios never used in training: gain toward the user, null depth toward each jammer, output SINR and computation time.

All experiments use the same fixed setup: a linear array of 8 isotropic elements with λ/2 spacing at 3 GHz, directions in [−60°, 60°], jammers 20 dB above noise.

## Progress

| Stage | Content | Status |
|---|---|---|
| Reference beamformer | LCMV for linear and planar arrays | Done |
| Step 1 | FCNN learning LCMV, 1 jammer | Done |
| Step 2 | One FCNN for 1 to 4 jammers, physics-informed loss | Done |
| Dataset size | Minimum training set that keeps the best accuracy (steps 1 and 2) | Done |
| Web interface | Live comparison of the trained network with LCMV | Done |
| Next | Moving threats, hardware constraints, planar arrays, secrecy metrics | Planned |

## Results

### Step 1: one jammer

The network maps (θ_d, θ_i) to the 8 complex weights. Results on 2,036 direction pairs never seen in training:

| Metric | Median |
|---|---|
| Gain error toward the user | 0.013 dB |
| Null depth toward the jammer | −55.4 dB |
| SINR loss relative to LCMV | 0.009 dB |

99.2 % of the test pairs have a null at or below −40 dB. Details: [`STEP1_FCNN_LCMV/`](STEP1_FCNN_LCMV/).

### Step 2: one to four jammers

A single network handles 1 to 4 jammers:
- **Inputs:** the sine and cosine of each direction, plus a presence flag for each jammer slot.
- **Outputs:** the normalized weights, then rescaled so that the gain toward the user is exact.
- **Losses compared:** pure imitation of LCMV (FCNN-MSE), and imitation plus a physics term that minimizes the response toward the jammers (FCNN-PHYSICS).

Median worst null on 12,000 test scenarios (the worst null is the shallowest null of a scenario):

| Jammers K | FCNN-MSE | FCNN-PHYSICS | Worst null ≤ −40 dB (PHYSICS) |
|---|---|---|---|
| 1 | −65.2 dB | **−67.2 dB** | 100.0 % |
| 2 | −51.3 dB | **−54.3 dB** | 99.0 % |
| 3 | −44.9 dB | **−47.4 dB** | 90.6 % |
| 4 | −40.8 dB | **−42.6 dB** | 66.5 % |

The physics-informed loss deepens the nulls by 2 to 3 dB for every K. Details: [`STEP2_FCNN_LCMV_MULTI_JAMMER/`](STEP2_FCNN_LCMV_MULTI_JAMMER/).

### How much training data is needed?

Each step includes a study that retrains the same network on smaller subsets of the training set. Every network is evaluated on the same test set.

- **Step 1:** half of the training set (4,750 examples) gives the same accuracy as the full set: −55.1 dB against −55.4 dB.
- **Step 2:** the answer depends on K.
  - With one or two jammers, half the data costs less than 1 dB. With one jammer, a quarter of the data already matches the full set.
  - With three or four jammers, accuracy still improves with more data.

  The training set should therefore hold fewer one-jammer scenarios and more three- and four-jammer scenarios.

### Computation time

For 8 elements, the closed-form LCMV takes about 10 to 30 µs per scenario in MATLAB. The network is faster only in batch mode for one jammer (5 µs against 9 µs per scenario). The benefit of the learned approach is expected for problems without a closed-form solution, where the classical optimizer is iterative: phase-only or quantized weights, broadened nulls and planar arrays.

## Repository structure

| Folder | Content | Entry point |
|---|---|---|
| [`LCMV_REFERENCE/`](LCMV_REFERENCE/) | Reference LCMV beamformer for linear and planar arrays | `MAIN_LCMV_ARRAY.m` |
| [`STEP1_FCNN_LCMV/`](STEP1_FCNN_LCMV/) | Step 1: FCNN learning LCMV for one jammer | `MAIN_FCNN_LCMV.m` |
| [`STEP2_FCNN_LCMV_MULTI_JAMMER/`](STEP2_FCNN_LCMV_MULTI_JAMMER/) | Step 2: one FCNN for 1 to 4 jammers, MSE and physics-informed losses | `MAIN_FCNN_LCMV_MULTI_JAMMER.m` |
| [`INTERFACE/`](INTERFACE/) | Web interface: FastAPI backend and Next.js frontend | see its README |

Each step folder also contains:
- `TEST_FCNN_ANGLES.m`: test any user and jammer directions in one cell;
- `PLOT_WEIGHT_EXAMPLES.m`: pictures of the predicted and LCMV weights;
- `STUDY_DATASET_SIZE.m`: the dataset-size study;
- `EXPORT_FCNN_MODEL.m`: export of the trained network for the interface.

## Getting started

**Requirements:** MATLAB (tested on R2024b). No toolbox is required. The web interface also needs Python 3.10+ and Node.js 18+.

```matlab
cd STEP1_FCNN_LCMV
MAIN_FCNN_LCMV                  % about 5 minutes

cd ../STEP2_FCNN_LCMV_MULTI_JAMMER
MAIN_FCNN_LCMV_MULTI_JAMMER     % about 50 minutes
```

Every folder is self-contained. Each `MAIN_*.m` script defines all its parameters at the top and regenerates its dataset, trained networks, figures and result files in `OUTPUT/`. The other scripts of a folder read these results, so run the MAIN script first.

To run the web interface, follow [`INTERFACE/README.md`](INTERFACE/README.md).

## Roadmap

- [x] Phased-array model and reference LCMV beamformer
- [x] FCNN learning LCMV weights (one user, one jammer)
- [x] One network for multiple jammers (1 to 4), physics-informed loss
- [x] Training-set size study
- [x] Web interface for live comparison with LCMV
- [ ] Moving threats and broadened nulls for uncertain directions
- [ ] Hardware constraints: phase-only and quantized excitations
- [ ] Security metrics: secrecy rate against eavesdroppers
- [ ] Planar arrays

## Author

**Bilel Louati**, Master 2 ICS, Université de Rennes / IETR.

## Acknowledgements

Supervised by Prof. Nicola Anselmi (IETR, Université de Rennes), who provided the reference LCMV beamformer implementation.
