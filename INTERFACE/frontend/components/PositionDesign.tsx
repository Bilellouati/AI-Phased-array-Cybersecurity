import { ModelInfo } from "./types";

/**
 * Explains how the element positions of the non-uniform array were obtained
 * (STEP3_FCNN_LCMV_NON_UNIFORM/OPTIMIZE_ELEMENT_POSITIONS.m) and how good they are
 * (STEP3_FCNN_LCMV_NON_UNIFORM/STUDY_POSITION_ROBUSTNESS.m). The positions and gaps come
 * from the exported model; the study figures are those of the step 3 runs.
 */
export default function PositionDesign({ model }: { model: ModelInfo }) {
  const pos = model.positions_wavelengths;
  const gaps = model.gaps_wavelengths;
  const wl = model.wavelength_cm;
  const minGap = 0.5;
  const spare = model.length_wavelengths - (pos.length - 1) * minGap;

  const steps = [
    ["Draw scenarios", "600 random scenarios: the user and 1 to 4 jammers, directions at least 4° apart."],
    ["Solve LCMV", "For the trial array, compute the LCMV weights and the output SINR of every scenario."],
    ["Score the array", "Mean SINR + mean of the worst 10 % of the scenarios (dB). Higher is better."],
    ["Move the gaps", "fminsearch changes the gaps to raise the score, and repeats until it stops improving."],
  ];

  const checks = [
    ["13.0 dB", "score of this array", "uniform λ/2 array: 6.3 dB"],
    ["99.7 %", "of 300 random arrays of the same length", "score lower than this array"],
    ["+0.25 dB", "best of 36 restarts", "this array is the median: a good local optimum"],
    ["−0.17 dB", "with 5 mm random build errors", "as robust as the uniform array"],
  ];

  return (
    <details className="design">
      <summary>How were these distances computed?</summary>

      <p className="design-intro">
        The positions are <b>optimized</b>, not random. The model is the classical one: the <b>LCMV beamformer</b> and the
        signal model (jammers 20 dB above noise). The neural network plays no part: the array is chosen first, then the
        network learns LCMV on it.
      </p>

      <div className="design-steps">
        {steps.map(([h, t], i) => (
          <div key={h} className="design-step">
            <span className="design-num">{i + 1}</span>
            <div><b>{h}</b><p>{t}</p></div>
          </div>
        ))}
      </div>
      <div className="hint" style={{ textAlign: "center", marginTop: 6 }}>
        Steps 2 to 4 repeat for every trial array. The search starts from 8 arrays (uniform, hand-picked, 6 random) and keeps the best.
      </div>

      <div className="design-cols">
        <div>
          <h3>From the gaps to the positions</h3>
          <p className="design-formula">
            gap<sub>n</sub> = {minGap}λ + {spare.toFixed(1)}λ · softmax(z)<sub>n</sub>,&nbsp; n = 1 … {gaps.length}
          </p>
          <p className="hint">
            Every gap stays at least {minGap}λ and the gaps always add up to {model.length_wavelengths.toFixed(0)}λ, so every trial is a valid array.
            The position of an element is the sum of the gaps before it; x<sub>n</sub> (used by the network) is that position
            minus the array center, {(pos.reduce((a, b) => a + b, 0) / pos.length).toFixed(2)}λ.
          </p>
          <table className="design-table">
            <thead>
              <tr><th>Element</th>{pos.map((_, i) => <th key={i}>{i + 1}</th>)}</tr>
            </thead>
            <tbody>
              <tr><td>Gap before [λ]</td><td>—</td>{gaps.map((g, i) => <td key={i}>{g.toFixed(2)}</td>)}</tr>
              <tr><td>Position [λ]</td>{pos.map((p, i) => <td key={i}><b>{p.toFixed(2)}</b></td>)}</tr>
              <tr><td>Position [cm]</td>{pos.map((p, i) => <td key={i}>{(p * wl).toFixed(1)}</td>)}</tr>
            </tbody>
          </table>
        </div>

        <div>
          <h3>Are these distances good?</h3>
          <div className="design-checks">
            {checks.map(([v, l, d]) => (
              <div key={l} className="design-check">
                <div className="design-val">{v}</div>
                <div className="design-lab">{l}</div>
                <div className="hint">{d}</div>
              </div>
            ))}
          </div>
          <p className="hint">
            Scores measured on 4,000 new scenarios. Optimized, but not proven globally optimal: the best array found by
            other restarts is only 0.25 dB better. With jammers close to the user (&lt; 8°), LCMV on this array keeps a
            median SINR of 7.5 dB instead of 5.0 dB, and the beam stays on the user in 83 % of the cases instead of 34 %.
          </p>
        </div>
      </div>
    </details>
  );
}
