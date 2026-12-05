# Array Geometry and Close Jammers

When a jammer is only a few degrees from the user, it lies inside the main lobe of the 8-element λ/2 array. LCMV still nulls it, but it has to move the beam away from the user, and the SINR drops. This study, with LCMV only (no network), checks whether a longer array of the same 8 elements helps. It motivates step 3 ([`../STEP3_FCNN_LCMV_NON_UNIFORM/`](../STEP3_FCNN_LCMV_NON_UNIFORM/)).

```matlab
TEST_ARRAY_GEOMETRY             % a few minutes, base MATLAB only
```

## Geometries compared

| Array | Element positions [λ] | Length |
|---|---|---|
| Uniform λ/2 (steps 1 and 2) | 0, 0.5, 1, …, 3.5 | 3.5λ |
| Uniform λ | 0, 1, 2, …, 7 | 7λ |
| Non-uniform, hand-picked | 0, 0.6, 1.5, 2.4, 3.6, 4.8, 6, 7 | 7λ |

## Tests

- **Separation sweep.** One jammer at 2° to 20° from the user (300 random user directions per separation). For each array: median output SINR, and level of the pattern toward the user relative to its peak.
- **Random scenarios.** 1 to 4 jammers, all directions at least 3° apart, 500 scenarios per K.
- **Example pattern.** User at 10°, jammer at 15°.

The best possible SINR, without jammers, is 10 log₁₀(8) = 9.0 dB.

## Findings

- With the λ/2 array, a jammer 5° from the user leaves a median SINR of about 3.3 dB, and the beam peak moves away from the user.
- The uniform λ array has a beam twice as narrow, but it has grating lobes: copies of the main lobe where a jammer cannot be nulled without also losing the user.
- The non-uniform array of the same length keeps the narrow beam without grating lobes: about 8 dB median SINR at 5° of separation, and close to 9 dB from about 8°.

Step 3 replaces the hand-picked positions with optimized ones and trains the network on that array.

## Files

| File | Role |
|---|---|
| `TEST_ARRAY_GEOMETRY.m` | Both tests and the example pattern; figures written to `OUTPUT/` |
| `COMPUTE_LCMV_*.m` | LCMV beamformer and array model |
