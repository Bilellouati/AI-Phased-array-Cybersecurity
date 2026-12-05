"use client";
import { COLORS, RunResponse } from "./types";

const W = 760, H = 430, CX = W / 2, CY = H - 36, R = 340, FLOOR = -60;

export default function PolarChart({ data }: { data: RunResponse }) {
  const pt = (t: number, db: number): [number, number] => {
    const r = (Math.max(db, FLOOR) - FLOOR) / -FLOOR * R;
    const a = (t * Math.PI) / 180;
    return [CX + r * Math.sin(a), CY - r * Math.cos(a)];
  };
  const path = (arr: number[]) => arr.map((v, i) => { const [px, py] = pt(data.theta[i], v); return `${i ? "L" : "M"}${px.toFixed(1)},${py.toFixed(1)}`; }).join("");
  const rings = [0, -10, -20, -30, -40, -50, -60];
  const spokes = [-90, -60, -30, 0, 30, 60, 90];
  const ray = (t: number): [number, number] => pt(t, 0);

  return (
    <svg viewBox={`0 0 ${W} ${H}`} width="100%" style={{ display: "block", maxHeight: 460 }}>
      {rings.map((v) => {
        const r = (v - FLOOR) / -FLOOR * R;
        return (
          <g key={v}>
            <path d={`M${CX - r},${CY} A${r},${r} 0 0 1 ${CX + r},${CY}`} fill="none" stroke="#e4e9f2" />
            {v < 0 && v > FLOOR && <text x={CX + 6} y={CY - r + 13} fontSize={11} fill="#5d6b86">{v} dB</text>}
          </g>
        );
      })}
      {spokes.map((t) => {
        const [px, py] = ray(t);
        const [lx, ly] = pt(t, 3.5);
        return (
          <g key={t}>
            <line x1={CX} y1={CY} x2={px} y2={py} stroke="#e4e9f2" />
            <text x={lx} y={ly} fontSize={12} fill="#5d6b86" textAnchor="middle">{t}°</text>
          </g>
        );
      })}
      {data.jammers.map((t, i) => {
        const [px, py] = ray(t);
        return <line key={i} x1={CX} y1={CY} x2={px} y2={py} stroke={COLORS.jam} strokeWidth={1.8} strokeDasharray="5 4" />;
      })}
      {(() => { const [px, py] = ray(data.desired); return <line x1={CX} y1={CY} x2={px} y2={py} stroke={COLORS.user} strokeWidth={1.8} strokeDasharray="5 4" />; })()}
      <path key={`nn-${data.fcnn.time_us}`} className="draw" style={{ ["--len" as string]: 1 }} pathLength={1}
            d={path(data.fcnn.pattern_db)} fill="none" stroke={COLORS.nn} strokeWidth={4.5} opacity={0.9} strokeLinejoin="round" />
      <path key={`lc-${data.lcmv.time_us}`} className="draw" style={{ ["--len" as string]: 1 }} pathLength={1}
            d={path(data.lcmv.pattern_db)} fill="none" stroke={COLORS.lcmv} strokeWidth={1.8} strokeLinejoin="round" />
      <circle cx={CX} cy={CY} r={4} fill="#0f1b33" />
    </svg>
  );
}
