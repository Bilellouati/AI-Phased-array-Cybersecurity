"use client";
import { useEffect, useMemo, useState } from "react";
import PatternChart from "@/components/PatternChart";
import PolarChart from "@/components/PolarChart";
import ArrayGeometry from "@/components/ArrayGeometry";
import PositionDesign from "@/components/PositionDesign";
import { COLORS, Config, ModelInfo, RunResponse } from "@/components/types";

const API = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";
const DEFAULT_JAMMERS = ["-40", "30", "-15", "50"];

const fmtDb = (v: number, d = 1) => (v < -200 ? "< −200 dB" : `${v.toFixed(d)} dB`);

export default function Home() {
  const [cfg, setCfg] = useState<Config | null>(null);
  const [online, setOnline] = useState<boolean | null>(null);
  const [k, setK] = useState(1);
  const [desired, setDesired] = useState("10");
  const [jam, setJam] = useState<string[]>(DEFAULT_JAMMERS);
  const [loading, setLoading] = useState(false);
  const [serverError, setServerError] = useState<string | null>(null);
  const [res, setRes] = useState<RunResponse | null>(null);
  const [view, setView] = useState<"cart" | "polar">("cart");
  const [modelKey, setModelKey] = useState<string | null>(null);

  useEffect(() => {
    fetch(`${API}/api/config`).then((r) => r.json())
      .then((c: Config) => { setCfg(c); setModelKey(c.default); setOnline(true); })
      .catch(() => setOnline(false));
  }, []);

  // the chosen network and the array it was trained on
  const model: ModelInfo | undefined = cfg?.models.find((m) => m.key === modelKey) ?? cfg?.models[0];
  const scaleLength = Math.max(...(cfg?.models.map((m) => m.length_wavelengths) ?? [7]));
  const lo = model?.theta_min ?? -60, hi = model?.theta_max ?? 60, minSep = model?.min_separation ?? 5;
  const kMax = model?.k_max ?? 1;

  // another array: the previous pattern no longer applies
  const chooseModel = (key: string) => { if (key !== modelKey) { setModelKey(key); setRes(null); setServerError(null); } };

  // never ask the network for more jammers than it was trained with
  useEffect(() => { if (k > kMax) setK(kMax); }, [k, kMax]);

  // client-side validation mirrors the server (same constraints the network was trained with)
  const { problem, bad } = useMemo(() => {
    const vals = [desired, ...jam.slice(0, k)];
    const nums = vals.map((s) => (s.trim() === "" ? NaN : Number(s)));
    const badIdx = new Set<number>();
    nums.forEach((n, i) => { if (!Number.isFinite(n) || n < lo || n > hi) badIdx.add(i); });
    if (badIdx.size) return { problem: `Every angle must be a number between ${lo}° and ${hi}°.`, bad: badIdx };
    const order = nums.map((n, i) => ({ n, i })).sort((a, b) => a.n - b.n);
    for (let i = 1; i < order.length; i++) {
      if (order[i].n - order[i - 1].n < minSep) {
        badIdx.add(order[i].i); badIdx.add(order[i - 1].i);
      }
    }
    if (badIdx.size) return { problem: `Any two directions (user included) must be at least ${minSep}° apart.`, bad: badIdx };
    return { problem: null, bad: badIdx };
  }, [desired, jam, k, lo, hi, minSep]);

  const run = async () => {
    setLoading(true); setServerError(null);
    try {
      const r = await fetch(`${API}/api/run`, {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ theta_desired: Number(desired), jammers: jam.slice(0, k).map(Number), model: model?.key }),
      });
      const body = await r.json();
      if (!r.ok) throw new Error(typeof body.detail === "string" ? body.detail : "Invalid request.");
      setRes(body); setOnline(true);
      console.log(`[ArrayShield] Neural network: ${body.fcnn.time_us.toFixed(1)} µs | LCMV: ${body.lcmv.time_us.toFixed(1)} µs | LCMV/NN = ${body.speedup.toFixed(2)}x`);
    } catch (e) {
      setServerError(e instanceof TypeError ? `Cannot reach the API at ${API}. Is the FastAPI server running?` : (e as Error).message);
      if (e instanceof TypeError) setOnline(false);
    } finally { setLoading(false); }
  };

    return (
    <main className="shell">
      <header className="header">
        <div className="brand">
          <div className="logo">
            <svg width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="#ffffff" strokeWidth="1.9" strokeLinecap="round">
              <path d="M12 3l8 3v6c0 4.5-3.2 8-8 9-4.8-1-8-4.5-8-9V6l8-3z" />
              <path d="M8 12h8M12 8v8" opacity=".6" />
            </svg>
          </div>
          <div>
            <h1>ArrayShield</h1>
            <p>Anti-jamming beamforming · neural network vs LCMV</p>
          </div>
        </div>
        <div className="chips">
          <span className="chip"><span className={`status-dot ${online ? "ok" : online === false ? "bad" : ""}`} />API <b>{online ? "online" : online === false ? "offline" : "…"}</b></span>
          <span className="chip"><b>{model?.num_elements ?? 8}</b> elements · <b>{model?.label.toLowerCase() ?? "uniform"}</b> · <b>{((model?.frequency_hz ?? 3e9) / 1e9).toFixed(0)} GHz</b></span>
          <span className="chip">Jammer power <b>{model ? 10 * Math.log10(model.jammer_power / model.noise_power) : 20} dB</b> above noise</span>
          {model?.model_name && (
            <span className="chip" title={`Layers ${model.layer_sizes.join(" → ")}, ${model.num_parameters} parameters`}>
              Network <b>{model.model_name}</b>
            </span>
          )}
        </div>
      </header>

      <section className="hero">
        <h2>Neutralise jammers with a neural-network beamformer</h2>
        <p>Choose how many jammers attack the array, give their directions, and compare the radiation pattern produced by the
          trained neural network with the classical LCMV solution.</p>
        <div className="steps"><span>1 · Antenna array</span><span>2 · Jammers and angles</span><span>3 · Run neural network</span></div>
      </section>

      {/* ------------------------------------------------ antenna array */}
      {cfg && model && (
        <section className="card array-card">
          <div className="array-side">
            <h2>Antenna array</h2>
            <div className="seg seg-2" style={{ gridTemplateColumns: `repeat(${cfg.models.length}, 1fr)` }}>
              {cfg.models.map((m) => (
                <button key={m.key} className={m.key === model.key ? "on" : ""} onClick={() => chooseModel(m.key)}>{m.label}</button>
              ))}
            </div>
            <div className="hint" style={{ marginTop: 10 }}>
              {model.geometry === "uniform"
                ? <>Equal gaps of {model.gaps_wavelengths[0].toFixed(2)}λ. Short array, wide beam: directions must be at least <b>{model.min_separation}°</b> apart.</>
                : <>Unequal gaps, <b>optimized</b> for jammers close to the user (not random). Twice as long, beam twice as narrow, no grating lobes: directions can be <b>{model.min_separation}°</b> apart.</>}
            </div>
          </div>
          <div className="array-draw">
            <ArrayGeometry model={model} scaleLength={scaleLength} />
            <div className="hint" style={{ textAlign: "center" }}>
              Element positions to scale (same scale for both arrays). Gaps in wavelengths (λ = {model.wavelength_cm.toFixed(0)} cm at {(model.frequency_hz / 1e9).toFixed(0)} GHz) and in centimetres.
            </div>
          </div>
          {model.geometry !== "uniform" && <PositionDesign model={model} />}
        </section>
      )}

      <div className="grid">
        {/* ------------------------------------------------ controls */}
        <section className="card">
          <h2>Scenario</h2>

          <div className="field">
            <label>Number of jammers</label>
            <div className="seg">
              {[1, 2, 3, 4].map((n) => (
                <button key={n} className={k === n ? "on" : ""} disabled={n > kMax}
                        title={n > kMax ? "Available with the multi-jammer network (step 2)" : undefined}
                        style={n > kMax ? { opacity: 0.35, cursor: "not-allowed" } : undefined}
                        onClick={() => setK(n)}>{n}</button>
              ))}
            </div>
            {kMax < 4 && <div className="hint">This network was trained with {kMax} jammer{kMax > 1 ? "s" : ""}.</div>}
          </div>

          <div className="field">
            <label>Directions of arrival</label>
            <div className="angle-row">
              <div className="tag"><span className="swatch" style={{ background: COLORS.user }} />Desired user</div>
              <div className="input-wrap">
                <input type="number" step="0.5" value={desired} className={bad.has(0) ? "invalid" : ""} onChange={(e) => setDesired(e.target.value)} />
                <span>°</span>
              </div>
            </div>
            {Array.from({ length: k }).map((_, i) => (
              <div className="angle-row" key={i}>
                <div className="tag"><span className="swatch" style={{ background: COLORS.jam }} />Jammer {i + 1}</div>
                <div className="input-wrap">
                  <input type="number" step="0.5" value={jam[i]} className={bad.has(i + 1) ? "invalid" : ""}
                         onChange={(e) => setJam((p) => p.map((v, j) => (j === i ? e.target.value : v)))} />
                  <span>°</span>
                </div>
              </div>
            ))}
            <div className="hint">Angles from broadside, between {lo}° and {hi}° (the range the network was trained on), at least {minSep}° apart.</div>
          </div>

          {problem && <div className="error">{problem}</div>}
          {serverError && <div className="error">{serverError}</div>}

          <button className="run" disabled={!!problem || loading} onClick={run}>
            {loading ? "Running both beamformers…" : "▶  Run neural network"}
          </button>
          <div className="hint" style={{ marginTop: 10 }}>
            The same scenario is also solved with LCMV so the two patterns can be compared. Run times are printed in the console.
          </div>
        </section>

        {/* ------------------------------------------------ results */}
        <section>
          <div className="card">
            <div className="plot-head">
              <h2>Radiation pattern</h2>
              <div className="toggle">
                <button className={view === "cart" ? "on" : ""} onClick={() => setView("cart")}>Cartesian</button>
                <button className={view === "polar" ? "on" : ""} onClick={() => setView("polar")}>Polar</button>
              </div>
            </div>

            <div className="slogan">
              <svg width="30" height="30" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round">
                <circle cx="12" cy="12" r="8.5" /><circle cx="12" cy="12" r="3.5" /><path d="M12 1.5v4M12 18.5v4M1.5 12h4M18.5 12h4" />
              </svg>
              <div>
                <b>Hey jammer, I know where you are.</b>
                <span>{res ? `${res.jammers.length} jammer${res.jammers.length > 1 ? "s" : ""} located — a null is steered toward each one.` : "Enter the angles and let the array find you."}</span>
              </div>
            </div>

            {loading && !res ? (
              <div className="empty"><div><div className="spinner" /><h3>Computing…</h3></div></div>
            ) : !res ? (
              <div className="empty">
                <div>
                  <svg width="54" height="54" viewBox="0 0 24 24" fill="none" stroke="#94a3b8" strokeWidth="1.4" strokeLinecap="round"><path d="M3 18c3-12 5-12 6 0s3 12 6 0 4-8 6-4" /></svg>
                  <h3>No pattern yet</h3>
                  <p>Choose the number of jammers, enter their angles and press <b>Run neural network</b>.</p>
                </div>
              </div>
            ) : (
              <>
                <div className="legend">
                  <span><i style={{ borderColor: COLORS.nn, borderTopWidth: 4 }} />Neural network</span>
                  <span><i style={{ borderColor: COLORS.lcmv }} />LCMV</span>
                  <span><i style={{ borderColor: COLORS.user, borderTopStyle: "dashed" }} />Desired user</span>
                  <span><i style={{ borderColor: COLORS.jam, borderTopStyle: "dashed" }} />Jammers</span>
                </div>
                <div style={{ opacity: loading ? 0.5 : 1, transition: "opacity .2s" }}>
                  {view === "cart" ? <PatternChart data={res} /> : <PolarChart data={res} />}
                </div>
              </>
            )}
          </div>

          {res && (
            <div className="card below">
              <h2>Performance</h2>
              <table>
                <thead>
                  <tr><th>Metric</th><th style={{ color: COLORS.nn }}>Neural network</th><th style={{ color: COLORS.lcmv }}>LCMV</th></tr>
                </thead>
                <tbody>
                  <tr><td>Gain toward user</td><td className="num">{res.fcnn.gain_desired_db.toFixed(2)} dB</td><td className="num">{res.lcmv.gain_desired_db.toFixed(2)} dB</td></tr>
                  {res.jammers.map((t, i) => (
                    <tr key={i}><td>Null depth, jammer at {t.toFixed(1)}°</td>
                      <td className="num">{fmtDb(res.fcnn.null_depths_db[i])}</td>
                      <td className="num">{fmtDb(res.lcmv.null_depths_db[i])}</td></tr>
                  ))}
                  <tr><td>Worst null</td><td className="num">{fmtDb(res.fcnn.worst_null_db)}</td><td className="num">{fmtDb(res.lcmv.worst_null_db)}</td></tr>
                  <tr><td>Output SINR</td><td className="num">{res.fcnn.sinr_db.toFixed(2)} dB</td><td className="num">{res.lcmv.sinr_db.toFixed(2)} dB</td></tr>
                  <tr><td>Beam maximum at</td><td className="num">{res.fcnn.peak_theta.toFixed(1)}°</td><td className="num">{res.lcmv.peak_theta.toFixed(1)}°</td></tr>
                  <tr><td>Level toward user vs. maximum</td><td className="num">{res.fcnn.user_vs_peak_db.toFixed(2)} dB</td><td className="num">{res.lcmv.user_vs_peak_db.toFixed(2)} dB</td></tr>
                </tbody>
              </table>
              <div className="note">
                Patterns are normalised to their own maximum.
                Null depths are the response toward each jammer with unit gain toward the user (0 dB).
                A level toward the user well below 0 dB means the beam maximum has moved away from the user to null a close jammer.
              </div>
            </div>
          )}
        </section>
      </div>
    </main>
  );
}
