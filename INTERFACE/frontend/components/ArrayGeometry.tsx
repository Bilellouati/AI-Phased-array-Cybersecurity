import { ModelInfo } from "./types";

/**
 * Element positions of the array, drawn to scale. Every array of the page is drawn on the
 * same scale (scaleLength), so a longer array really looks longer. Each gap between
 * neighbours is written in wavelengths (above) and in centimetres (below).
 */
export default function ArrayGeometry({ model, scaleLength }: { model: ModelInfo; scaleLength: number }) {
  const W = 900, H = 150, X0 = 40, X1 = W - 40, Y = 72;
  const x = (p: number) => X0 + (p / scaleLength) * (X1 - X0);
  const pos = model.positions_wavelengths;
  const wl = model.wavelength_cm;
  const color = model.geometry === "uniform" ? "#4f46e5" : "#0891b2";

  return (
    <svg viewBox={`0 0 ${W} ${H}`} width="100%" role="img"
         aria-label={`${model.num_elements} elements, gaps ${model.gaps_wavelengths.map((g) => g.toFixed(2)).join(", ")} wavelengths`}>
      {/* array axis */}
      <line x1={X0 - 15} x2={X1 + 15} y1={Y} y2={Y} stroke="#cbd5e1" strokeWidth={2} />

      {/* gaps: wavelengths above, centimetres below */}
      {model.gaps_wavelengths.map((g, i) => {
        const xm = (x(pos[i]) + x(pos[i + 1])) / 2;
        return (
          <g key={`gap-${i}`}>
            <text x={xm} y={Y - 22} textAnchor="middle" fontSize={15} fontWeight={700} fill="#0f1b33">{g.toFixed(2)}λ</text>
            <text x={xm} y={Y + 34} textAnchor="middle" fontSize={13} fill="#5d6b86">{(g * wl).toFixed(1)} cm</text>
          </g>
        );
      })}

      {/* elements */}
      {pos.map((p, i) => (
        <g key={`el-${i}`}>
          <line x1={x(p)} x2={x(p)} y1={Y - 12} y2={Y + 12} stroke={color} strokeWidth={3} strokeLinecap="round" />
          <circle cx={x(p)} cy={Y} r={7} fill={color} stroke="#ffffff" strokeWidth={2} />
          <text x={x(p)} y={Y - 44} textAnchor="middle" fontSize={11} fill="#94a3b8">{i + 1}</text>
        </g>
      ))}

      {/* total length */}
      <line x1={x(0)} x2={x(model.length_wavelengths)} y1={Y + 55} y2={Y + 55} stroke="#94a3b8" strokeWidth={1.2}
            markerStart="url(#arrow)" markerEnd="url(#arrow)" />
      <text x={(x(0) + x(model.length_wavelengths)) / 2} y={Y + 72} textAnchor="middle" fontSize={13} fill="#0f1b33">
        Total length {model.length_wavelengths.toFixed(2)}λ = {(model.length_wavelengths * wl).toFixed(0)} cm
      </text>
      <defs>
        <marker id="arrow" viewBox="0 0 10 10" refX="5" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
          <path d="M 0 0 L 10 5 L 0 10 z" fill="#94a3b8" />
        </marker>
      </defs>
    </svg>
  );
}
