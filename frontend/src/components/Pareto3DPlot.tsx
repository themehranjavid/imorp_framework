import React, { useState } from 'react';
import type { ParetoSolution } from '../types';

interface Props {
  solutions: ParetoSolution[];
  selectedIndex: number;
  kneeIndex: number;
  onSelect: (idx: number) => void;
}

export const Pareto3DPlot: React.FC<Props> = ({ solutions, selectedIndex, kneeIndex, onSelect }) => {
  const [angle, setAngle] = useState<number>(35);
  const [elev, setElev] = useState<number>(25);

  const radA = (angle * Math.PI) / 180;
  const radE = (elev * Math.PI) / 180;

  const project = (x: number, y: number, z: number) => {
    // Normalize into [-0.5, 0.5] cube
    const cx = x - 0.5;
    const cy = y - 0.5;
    const cz = z - 0.5;
    const rx = cx * Math.cos(radA) - cy * Math.sin(radA);
    const ry = cx * Math.sin(radA) + cy * Math.cos(radA);
    const py = ry * Math.sin(radE) - cz * Math.cos(radE);
    const depth = ry * Math.cos(radE) + cz * Math.sin(radE);
    return {
      sx: 250 + rx * 260,
      sy: 190 + py * 240,
      depth,
    };
  };

  const origin = project(0, 0, 0);
  const axX = project(1, 0, 0);
  const axY = project(0, 1, 0);
  const axZ = project(0, 0, 1);

  const projected = solutions
    .map((s) => ({
      sol: s,
      ...project(s.objectives[0], s.objectives[1], s.objectives[2]),
    }))
    .sort((a, b) => a.depth - b.depth);

  return (
    <div className="bg-white border border-slate-200 rounded-xl p-4">
      <div className="flex flex-wrap items-center justify-between gap-3 mb-3">
        <h3 className="font-bold text-slate-800">نمای سه‌بعدی تعاملی جبهه پارتو (f1, f2, f3)</h3>
        <div className="flex items-center gap-4 text-xs text-slate-600">
          <label className="flex items-center gap-2">
            <span>چرخش افقی ({angle}°):</span>
            <input type="range" min={-180} max={180} value={angle} onChange={(e) => setAngle(Number(e.target.value))} />
          </label>
          <label className="flex items-center gap-2">
            <span>زاویه دید ({elev}°):</span>
            <input type="range" min={5} max={80} value={elev} onChange={(e) => setElev(Number(e.target.value))} />
          </label>
        </div>
      </div>

      <svg viewBox="0 0 500 370" className="w-full h-80 bg-slate-50 rounded-lg border border-slate-100">
        {/* Axes */}
        <line x1={origin.sx} y1={origin.sy} x2={axX.sx} y2={axX.sy} stroke="#64748b" strokeWidth={1.5} />
        <line x1={origin.sx} y1={origin.sy} x2={axY.sx} y2={axY.sy} stroke="#64748b" strokeWidth={1.5} />
        <line x1={origin.sx} y1={origin.sy} x2={axZ.sx} y2={axZ.sy} stroke="#64748b" strokeWidth={1.5} />
        <text x={axX.sx + 6} y={axX.sy} fontSize={11} fill="#334155">f1: اولویت</text>
        <text x={axY.sx + 6} y={axY.sy} fontSize={11} fill="#334155">f2: وابستگی نرم</text>
        <text x={axZ.sx + 6} y={axZ.sy - 6} fontSize={11} fill="#334155">f3: ترجیح انسان</text>

        {/* Pareto Points */}
        {projected.map(({ sol, sx, sy }) => {
          const isSel = sol.index === selectedIndex;
          const isKnee = sol.index === kneeIndex;
          return (
            <g key={sol.index} className="cursor-pointer" onClick={() => onSelect(sol.index)}>
              <circle
                cx={sx}
                cy={sy}
                r={isSel ? 8 : isKnee ? 7 : 5.5}
                fill={isSel ? '#dc2626' : isKnee ? '#16a34a' : '#2563eb'}
                fillOpacity={isSel ? 1 : 0.8}
                stroke="#ffffff"
                strokeWidth={isSel ? 2.5 : 1.2}
              >
                <title>{`راه‌حل #${sol.index + 1} | f1=${sol.objectives[0].toFixed(3)}, f2=${sol.objectives[1].toFixed(3)}, f3=${sol.objectives[2].toFixed(3)}`}</title>
              </circle>
            </g>
          );
        })}
      </svg>

      <div className="flex items-center gap-5 mt-2 text-xs text-slate-600">
        <span className="flex items-center gap-1.5"><span className="w-3 h-3 rounded-full bg-red-600 inline-block" /> راه‌حل انتخابی</span>
        <span className="flex items-center gap-1.5"><span className="w-3 h-3 rounded-full bg-green-600 inline-block" /> نقطه زانویی (پیشنهادی متوازن)</span>
        <span className="flex items-center gap-1.5"><span className="w-3 h-3 rounded-full bg-blue-600 inline-block" /> سایر راه‌حل‌های غیرمغلوب</span>
      </div>
    </div>
  );
};
