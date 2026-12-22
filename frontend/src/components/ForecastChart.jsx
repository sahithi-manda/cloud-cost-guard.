import React from "react";

export function ForecastChart({ history = [], forecast = [] }) {
  const histPoints = history.map((d) => ({
    date: d.date,
    val: Number(d.total_cost_usd || 0),
    kind: "actual",
  }));
  const predPoints = forecast.map((f) => ({
    date: f.date,
    val: Number(f.predicted_cost_usd || 0),
    low: f.lower_bound != null ? Number(f.lower_bound) : Number(f.predicted_cost_usd || 0),
    high: f.upper_bound != null ? Number(f.upper_bound) : Number(f.predicted_cost_usd || 0),
    kind: "forecast",
  }));

  const all = [...histPoints, ...predPoints];
  if (all.length === 0) {
    return (
      <div className="empty-state">
        Connect an AWS account and click <strong>Sync Usage</strong> to plot historical spend and forecasts.
      </div>
    );
  }

  const width = 760;
  const height = 250;
  const pad = { top: 20, right: 20, bottom: 32, left: 54 };
  const maxVal = Math.max(
    1,
    ...all.map((p) => (p.high != null ? p.high : p.val))
  ) * 1.15;

  const toX = (idx) => {
    if (all.length === 1) return pad.left + (width - pad.left - pad.right) / 2;
    return pad.left + (idx / (all.length - 1)) * (width - pad.left - pad.right);
  };
  const toY = (val) =>
    pad.top + (height - pad.top - pad.bottom) * (1 - val / maxVal);

  const histPath = histPoints
    .map((p, i) => `${i === 0 ? "M" : "L"} ${toX(i).toFixed(1)} ${toY(p.val).toFixed(1)}`)
    .join(" ");

  const offset = histPoints.length;
  const predStartIdx = Math.max(0, offset - 1);
  const predSeries =
    offset > 0 && predPoints.length > 0
      ? [{ ...histPoints[offset - 1], idx: offset - 1 }, ...predPoints.map((p, i) => ({ ...p, idx: offset + i }))]
      : predPoints.map((p, i) => ({ ...p, idx: offset + i }));

  const predPath = predSeries
    .map((p, i) => `${i === 0 ? "M" : "L"} ${toX(p.idx).toFixed(1)} ${toY(p.val).toFixed(1)}`)
    .join(" ");

  let bandPath = "";
  if (predPoints.length > 0) {
    const upperPts = predPoints
      .map((p, i) => `${toX(offset + i).toFixed(1)},${toY(p.high).toFixed(1)}`)
      .join(" L ");
    const lowerPts = [...predPoints]
      .reverse()
      .map((p, i) => `${toX(offset + predPoints.length - 1 - i).toFixed(1)},${toY(p.low).toFixed(1)}`)
      .join(" L ");
    bandPath = `M ${upperPts} L ${lowerPts} Z`;
  }

  return (
    <svg viewBox={`0 0 ${width} ${height}`} className="chart-svg" role="img" aria-label="Daily spend and forecast chart">
      {[0, 0.25, 0.5, 0.75, 1].map((t) => {
        const y = pad.top + (height - pad.top - pad.bottom) * (1 - t);
        return (
          <g key={t}>
            <line x1={pad.left} y1={y} x2={width - pad.right} y2={y} stroke="#263244" strokeDasharray="3 3" />
            <text x={pad.left - 8} y={y + 4} textAnchor="end" fill="#94a3b8" fontSize="11">
              ${(maxVal * t).toFixed(0)}
            </text>
          </g>
        );
      })}
      {bandPath && <path d={bandPath} fill="rgba(56, 189, 248, 0.16)" />}
      {histPath && <path d={histPath} fill="none" stroke="#38bdf8" strokeWidth="2.5" />}
      {predPath && (
        <path d={predPath} fill="none" stroke="#f59e0b" strokeWidth="2.5" strokeDasharray="6 4" />
      )}
      {all.map((p, idx) =>
        idx === 0 || idx === predStartIdx || idx === all.length - 1 ? (
          <text
            key={`${p.date}-${idx}`}
            x={toX(idx)}
            y={height - 10}
            textAnchor="middle"
            fill="#94a3b8"
            fontSize="11"
          >
            {p.date}
          </text>
        ) : null
      )}
    </svg>
  );
}
