"use client";
import { useState } from "react";
import { COLORS, RunResponse } from "./types";

const W = 900, H = 440;
const M = { l: 58, r: 18, t: 16, b: 44 };
const YMIN = -70, YMAX = 0;

export default function PatternChart({ data }: { data: RunResponse }) {
  const [hover, setHover] = useState<number | null>(null);
  const iw = W - M.l - M.r, ih = H - M.t - M.b;
  const x = (t: number) => M.l + ((t + 90) / 180) * iw;
  const y = (v: number) => M.t + ((YMAX - Math.max(v, YMIN)) / (YMAX - YMIN)) * ih;
  const path = (arr: number[]) => arr.map((v, i) => `${i ? "L" : "M"}${x(data.theta[i]).toFixed(1)},${y(v).toFixed(1)}`).join("");

  const onMove = (e: React.MouseEvent<SVGSVGElement>) => {
    const r = e.currentTarget.getBoundingClientRect();
    const px = ((e.clientX - r.left) / r.width) * W;
    const t = ((px - M.l) / iw) * 180 - 90;
    if (t < -90 || t > 90) return setHover(null);
    setHover(Math.round(((t + 90) / 180) * (data.theta.length - 1)));
  };

  const yTicks = [0, -10, -20, -30, -40, -50, -60, -70];
  const xTicks = [-90, -60, -30, 0, 30, 60, 90];
  const hx = hover !== null ? x(data.theta[hover]) : 0;
  const tipRight = hover !== null && hx < W / 2;

  return (
    <svg viewBox={`0 0 ${W} ${H}`} width="100%" onMouseMove={onMove} onMouseLeave={() => setHover(null)} style={{ display: "block" }}>
      {/* training sector */}
      <rect x={x(-60)} y={M.t} width={x(60) - x(-60)} height={ih} fill="rgba(79,70,229,0.045)" />
      {yTicks.map((v) => (
        <g key={v}>
          <line x1={M.l} x2={W - M.r} y1={y(v)} y2={y(v)} stroke="#e4e9f2" strokeWidth={1} />
          <text x={M.l - 10} y={y(v) + 4} textAnchor="end" fontSize={12} fill="#5d6b86">{v}</text>
        </g>
      ))}
      {xTicks.map((v) => (
        <g key={v}>
          <line x1={x(v)} x2={x(v)} y1={M.t} y2={H - M.b} stroke="#e4e9f2" strokeWidth={1} />
          <text x={x(v)} y={H - M.b + 20} textAnchor="middle" fontSize={12} fill="#5d6b86">{v}°</text>
        </g>
      ))}
      <text x={M.l + iw / 2} y={H - 6} textAnchor="middle" fontSize={13} fill="#5d6b86">Angle θ (degrees)</text>
      <text transform={`translate(15 ${M.t + ih / 2}) rotate(-90)`} textAnchor="middle" fontSize={13} fill="#5d6b86">Normalised gain (dB)</text>

      {/* jammers + desired user */}
      {data.jammers.map((t, i) => (
        <g key={i}>
          <line x1={x(t)} x2={x(t)} y1={M.t} y2={H - M.b} stroke={COLORS.jam} strokeWidth={1.5} strokeDasharray="4 4" />
          <text x={x(t)} y={M.t + 12} textAnchor="middle" fontSize={11} fontWeight={600} fill={COLORS.jam}
                style={{ paintOrder: "stroke" }} stroke="#ffffff" strokeWidth={4}>Jammer {t.toFixed(1)}°</text>
        </g>
      ))}
      <line x1={x(data.desired)} x2={x(data.desired)} y1={M.t} y2={H - M.b} stroke={COLORS.user} strokeWidth={1.5} strokeDasharray="4 4" />
      <text x={x(data.desired)} y={H - M.b - 8} textAnchor="middle" fontSize={11} fontWeight={600} fill={COLORS.user}
            style={{ paintOrder: "stroke" }} stroke="#ffffff" strokeWidth={4}>USER {data.desired.toFixed(1)}°</text>

      {/* patterns: NN thick underneath, LCMV thin on top so overlap stays readable */}
      <path key={`nn-${data.fcnn.time_us}`} className="draw" style={{ ["--len" as string]: 1 }} pathLength={1}
            d={path(data.fcnn.pattern_db)} fill="none" stroke={COLORS.nn} strokeWidth={4.5} strokeLinejoin="round" opacity={0.9} />
      <path key={`lc-${data.lcmv.time_us}`} className="draw" style={{ ["--len" as string]: 1 }} pathLength={1}
            d={path(data.lcmv.pattern_db)} fill="none" stroke={COLORS.lcmv} strokeWidth={1.8} strokeLinejoin="round" />

      {hover !== null && (
        <g pointerEvents="none">
          <line x1={hx} x2={hx} y1={M.t} y2={H - M.b} stroke="#64748b" strokeWidth={1} opacity={0.5} />
          <circle cx={hx} cy={y(data.fcnn.pattern_db[hover])} r={5} fill={COLORS.nn} stroke="#fff" strokeWidth={1.5} />
          <circle cx={hx} cy={y(data.lcmv.pattern_db[hover])} r={3.5} fill={COLORS.lcmv} stroke="#fff" strokeWidth={1.5} />
          <g transform={`translate(${tipRight ? hx + 12 : hx - 172} ${M.t + 30})`}>
            <rect width={160} height={70} rx={8} fill="#ffffff" stroke="#cbd5e1" />
            <text x={10} y={20} fontSize={12} fill="#334155">θ = {data.theta[hover].toFixed(1)}°</text>
            <text x={10} y={41} fontSize={12} fill={COLORS.nn}>Neural net: {data.fcnn.pattern_db[hover].toFixed(1)} dB</text>
            <text x={10} y={60} fontSize={12} fill={COLORS.lcmv}>LCMV: {data.lcmv.pattern_db[hover].toFixed(1)} dB</text>
          </g>
        </g>
      )}
    </svg>
  );
}
