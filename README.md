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

All experiments share the same scenario: a linear array of 8 isotropic elements at 3 GHz, directions in [−60°, 60°], each jammer 20 dB above noise. Steps 1 and 2 use a uniform λ/2 array; step 3 replaces it with an optimized non-uniform array.

## How the work progresses

Each step answers one question, and its limits motivate the next one.

| Step | Question | Answer | Leads to |
|---|---|---|---|
| Reference | What are the optimal weights? | LCMV, closed form, exact nulls | Labels for every network |
| 1 | Can a network learn LCMV for one jammer? | Yes: median null −55 dB, SINR loss 0.01 dB | More jammers |
| 2 | Can one network handle 1 to 4 jammers? | Yes, with sorted jammer slots and a physics-informed loss: median worst null −51 dB | Jammers close to the user are excluded (≥ 8° apart) |
| 3 | What happens when jammers are close to the user? | The λ/2 array cannot separate them; an optimized non-uniform array can, and the network needs steering-vector inputs to learn it | Harder settings where the classical solver is iterative |
| Next | Where does a network pay off? | Phase-only or quantized weights, broadened nulls, planar arrays, secrecy objective | |

In parallel, a dataset-size study measures how much training data each step needs, and a web interface compares the trained networks with LCMV on any scenario.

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

### Step 3: close jammers and a non-uniform array

The main lobe of the 8-element λ/2 array is about 13° wide. When a jammer is a few degrees from the user, LCMV must move the beam away from the user to null it, and the SINR drops. A longer array has a narrower beam, but equal gaps larger than λ/2 create grating lobes. Step 3 therefore uses 8 elements over 7λ with unequal gaps:

| Gap | 1–2 | 2–3 | 3–4 | 4–5 | 5–6 | 6–7 | 7–8 |
|---|---|---|---|---|---|---|---|
| λ | 0.50 | 1.16 | 0.56 | 1.71 | 1.19 | 1.11 | 0.77 |
| cm (3 GHz) | 5.0 | 11.6 | 5.6 | 17.1 | 11.9 | 11.1 | 7.7 |

The positions are optimized with the LCMV signal model: `fminsearch` from 8 starting arrays maximizes the mean SINR plus the mean of the worst 10 % over random scenarios with directions down to 4° apart. A robustness study checks the result against restarts, element position errors, other array lengths, 300 random arrays and a minimum-redundancy array. It is a good local optimum, not a proven global one.

With close jammers (a pair less than 8° apart), LCMV on the non-uniform array raises the median SINR from 4.95 to 7.49 dB and keeps the beam on the user in 83 % of the cases instead of 34 %. The cost on well-separated scenarios is 0.6 dB.

On this long, irregular array, the weights change quickly with the angles, and a network given only sin θ and cos θ learns them poorly. Giving it the steering-vector phases 2π·xₙ·sin θ of every element (94 inputs instead of 14) solves most of the problem. Median worst null of FCNN-PHYSICS on 12,000 test scenarios:

| Jammers K | sin/cos inputs (14) | Steering inputs (94) |
|---|---|---|
| 1 | −43.2 dB | **−51.1 dB** |
| 2 | −29.4 dB | **−41.0 dB** |
| 3 | −21.9 dB | **−31.7 dB** |
| 4 | −16.0 dB | **−24.1 dB** |

The network follows LCMV for one or two close jammers, but not yet for three or four. Details: [`STEP3_FCNN_LCMV_NON_UNIFORM/`](STEP3_FCNN_LCMV_NON_UNIFORM/).

### How much training data is needed?

Steps 1 and 2 include a study that retrains the same network on smaller subsets of the training set. Every network is evaluated on the same test set.

- **Step 1:** half of the training set (4,750 examples) gives the same accuracy as the full set: −55.1 dB against −55.4 dB.
- **Step 2:** the answer depends on K.
  - With one or two jammers, half the data costs less than 1 dB. With one jammer, a quarter of the data already matches the full set.
  - With three or four jammers, accuracy still improves with more data.

  The training set should therefore hold fewer one-jammer scenarios and more three- and four-jammer scenarios.

### Computation time

For 8 elements, the closed-form LCMV takes about 10 to 90 µs per scenario in MATLAB. The network is faster only in batch mode for some cases (for one jammer in step 1: 5 µs against 9 µs per scenario). The benefit of the learned approach is expected for problems without a closed-form solution, where the classical optimizer is iterative: phase-only or quantized weights, broadened nulls and planar arrays.

### Web interface

The interface lets the user choose the array (uniform λ/2 with the step 2 network, or non-uniform with the step 3 network), the number of jammers and every direction. It draws the element positions to scale, the patterns of the network and of LCMV, and their metrics. For the non-uniform array, a panel explains how the element distances were optimized and how good they are. Details: [`INTERFACE/`](INTERFACE/).

## Repository structure

| Folder | Content | Entry point |
|---|---|---|
| [`LCMV_REFERENCE/`](LCMV_REFERENCE/) | Reference LCMV beamformer for linear and planar arrays | `MAIN_LCMV_ARRAY.m` |
| [`STEP1_FCNN_LCMV/`](STEP1_FCNN_LCMV/) | Step 1: FCNN learning LCMV for one jammer | `MAIN_FCNN_LCMV.m` |
| [`STEP2_FCNN_LCMV_MULTI_JAMMER/`](STEP2_FCNN_LCMV_MULTI_JAMMER/) | Step 2: one FCNN for 1 to 4 jammers, MSE and physics-informed losses | `MAIN_FCNN_LCMV_MULTI_JAMMER.m` |
| [`TEST_ARRAY_GEOMETRY/`](TEST_ARRAY_GEOMETRY/) | LCMV study of close jammers for three array geometries (motivation of step 3) | `TEST_ARRAY_GEOMETRY.m` |
| [`STEP3_FCNN_LCMV_NON_UNIFORM/`](STEP3_FCNN_LCMV_NON_UNIFORM/) | Step 3: optimized non-uniform array, FCNN with steering-vector inputs | `MAIN_FCNN_LCMV_NON_UNIFORM.m` |
| [`INTERFACE/`](INTERFACE/) | Web interface: FastAPI backend and Next.js frontend | see its README |

Each step folder has its own README and also contains:
- `TEST_FCNN_ANGLES.m`: test any user and jammer directions in one cell;
- `PLOT_WEIGHT_EXAMPLES.m`: pictures of the predicted and LCMV weights;
- `EXPORT_FCNN_MODEL.m`: export of the trained network for the interface.

Steps 1 and 2 include `STUDY_DATASET_SIZE.m` (dataset-size study). Step 3 includes `OPTIMIZE_ELEMENT_POSITIONS.m`, `STUDY_POSITION_ROBUSTNESS.m` and `COMPARE_WITH_UNIFORM_ARRAY.m`.

## Getting started

**Requirements:** MATLAB (tested on R2024b). No toolbox is required. The web interface also needs Python 3.10+ and Node.js 18+.

```matlab
cd STEP1_FCNN_LCMV
MAIN_FCNN_LCMV                  % about 5 minutes

cd ../STEP2_FCNN_LCMV_MULTI_JAMMER
MAIN_FCNN_LCMV_MULTI_JAMMER     % about 50 minutes

cd ../STEP3_FCNN_LCMV_NON_UNIFORM
MAIN_FCNN_LCMV_NON_UNIFORM      % about 70 minutes
COMPARE_WITH_UNIFORM_ARRAY      % needs the step 2 results
```

Every folder is self-contained. Each `MAIN_*.m` script defines all its parameters at the top and regenerates its dataset, trained networks, figures and result files in `OUTPUT/`. The other scripts of a folder read these results, so run the MAIN script first.

To run the web interface, follow [`INTERFACE/README.md`](INTERFACE/README.md).

## Roadmap

- [x] Phased-array model and reference LCMV beamformer
- [x] FCNN learning LCMV weights (one user, one jammer)
- [x] One network for multiple jammers (1 to 4), physics-informed loss
- [x] Training-set size study
- [x] Web interface for live comparison with LCMV
- [x] Close jammers: optimized non-uniform array and steering-vector inputs
- [ ] Hardware constraints: phase-only and quantized excitations
- [ ] Moving threats and broadened nulls for uncertain directions
- [ ] Security metrics: secrecy rate against eavesdroppers
- [ ] Planar arrays

## Author

**Bilel Louati**, Master 2 ICS, Université de Rennes / IETR.

## Acknowledgements

Supervised by Prof. Nicola Anselmi (IETR, Université de Rennes), who provided the reference LCMV beamformer implementation.
