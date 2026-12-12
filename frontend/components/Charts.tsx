"use client";

// Dependency-free SVG charts tuned for daily wearable data.

import { useEffect, useId, useRef, useState, type ReactNode } from "react";

type Num = number | null | undefined;

export type Line = { values: Num[]; className: string; dashed?: boolean; dots?: boolean };
export type Band = { lo: Num[]; hi: Num[]; className: string };

export function TimeChart({
  labels,
  lines = [],
  bands = [],
  bars,
  shade = [],
  refBand,
  refLines = [],
  yDomain,
  height = 220,
  yFormat = (v) => `${Math.round(v)}`,
  tooltip,
  yTicks = 4,
}: {
  labels: string[];
  lines?: Line[];
  bands?: Band[];
  bars?: { values: Num[]; className: string };
  shade?: { flags: boolean[]; className: string }[];
  refBand?: { lo: number; hi: number; label?: string; className?: string };
  refLines?: { y: number; label?: string; className?: string }[];
  yDomain?: [number, number];
  height?: number;
  yFormat?: (v: number) => string;
  tooltip?: (i: number) => ReactNode;
  yTicks?: number;
}) {
  const clip = useId().replace(/:/g, "");
  const [hover, setHover] = useState<number | null>(null);
  const box = useRef<HTMLDivElement>(null);
  const [W, setW] = useState(720);
  useEffect(() => {
    // Draw at the real pixel width so text and strokes stay the same size in any card.
    const el = box.current;
    if (!el) return;
    const ro = new ResizeObserver(([e]) => setW(Math.max(280, Math.round(e.contentRect.width))));
    ro.observe(el);
    return () => ro.disconnect();
  }, []);
  const H = height;
  const P = { l: 44, r: 12, t: 10, b: 26 };
  const n = labels.length;
  const all: number[] = [];
  for (const l of lines) for (const v of l.values) if (v != null && Number.isFinite(v)) all.push(v);
  for (const b of bands) for (const v of [...b.lo, ...b.hi]) if (v != null && Number.isFinite(v)) all.push(v);
  if (bars) for (const v of bars.values) if (v != null) all.push(v);
  if (refBand) all.push(refBand.lo, refBand.hi);
  for (const r of refLines) all.push(r.y);
  let [y0, y1] = yDomain ?? [Math.min(...all), Math.max(...all)];
  if (!yDomain) {
    const pad = (y1 - y0) * 0.08 || 1;
    y0 = bars ? 0 : y0 - pad;
    y1 += pad;
  }
  const step = (W - P.l - P.r) / Math.max(n, 1);
  const sx = (i: number) => P.l + step * (i + 0.5);
  const sy = (v: number) => P.t + (1 - (v - y0) / (y1 - y0 || 1)) * (H - P.t - P.b);
  const path = (vals: Num[]) => {
    let d = "";
    let pen = false;
    vals.forEach((v, i) => {
      if (v == null || !Number.isFinite(v)) {
        pen = false;
        return;
      }
      d += `${pen ? "L" : "M"}${sx(i).toFixed(1)},${sy(v).toFixed(1)}`;
      pen = true;
    });
    return d;
  };
  const area = (lo: Num[], hi: Num[]) => {
    const segs: string[] = [];
    let cur: number[] = [];
    const flush = () => {
      if (cur.length > 1) {
        const top = cur.map((i) => `${sx(i).toFixed(1)},${sy(hi[i] as number).toFixed(1)}`);
        const bot = [...cur].reverse().map((i) => `${sx(i).toFixed(1)},${sy(lo[i] as number).toFixed(1)}`);
        segs.push(`M${top.join("L")}L${bot.join("L")}Z`);
      }
      cur = [];
    };
    lo.forEach((v, i) => (v != null && hi[i] != null ? cur.push(i) : flush()));
    flush();
    return segs.join("");
  };
  const ticks = Array.from({ length: yTicks + 1 }, (_, i) => y0 + ((y1 - y0) * i) / yTicks);
  const xTickEvery = Math.max(1, Math.round(n / Math.max(2, Math.floor(W / 110))));
  return (
    <div className="tchart" ref={box} onMouseLeave={() => setHover(null)}>
      <svg
        viewBox={`0 0 ${W} ${H}`}
        className="chart"
        onMouseMove={(e) => {
          const r = (e.currentTarget as SVGSVGElement).getBoundingClientRect();
          const x = ((e.clientX - r.left) / r.width) * W;
          const i = Math.floor((x - P.l) / step);
          setHover(i >= 0 && i < n ? i : null);
        }}
      >
        <defs>
          <clipPath id={clip}>
            <rect x={P.l} y={P.t} width={W - P.l - P.r} height={H - P.t - P.b} />
          </clipPath>
        </defs>
        {ticks.map((v, i) => (
          <g key={i}>
            <line x1={P.l} x2={W - P.r} y1={sy(v)} y2={sy(v)} className="grid" />
            <text x={P.l - 6} y={sy(v) + 4} className="tick" textAnchor="end">
              {yFormat(v)}
            </text>
          </g>
        ))}
        {shade.map((s, k) =>
          s.flags.map((f, i) =>
            f ? <rect key={`${k}-${i}`} x={sx(i) - step / 2} width={step} y={P.t} height={H - P.t - P.b} className={s.className} /> : null,
          ),
        )}
        {refBand && (
          <g>
            <rect x={P.l} width={W - P.l - P.r} y={sy(refBand.hi)} height={sy(refBand.lo) - sy(refBand.hi)} className={refBand.className ?? "refband"} />
            {refBand.label && (
              <text x={W - P.r - 6} y={sy(refBand.hi) + 13} className="ref-label" textAnchor="end">
                {refBand.label}
              </text>
            )}
          </g>
        )}
        {bars &&
          bars.values.map((v, i) =>
            v ? <rect key={i} x={sx(i) - step * 0.36} width={step * 0.72} y={sy(v)} height={sy(y0) - sy(v)} rx={1.5} className={bars.className} /> : null,
          )}
        <g clipPath={`url(#${clip})`}>
          {bands.map((b, i) => (
            <path key={i} d={area(b.lo, b.hi)} className={`band ${b.className}`} />
          ))}
          {lines.map((l, i) => (
            <path key={i} d={path(l.values)} className={`line ${l.className}`} strokeDasharray={l.dashed ? "5 4" : undefined} />
          ))}
          {lines
            .filter((l) => l.dots)
            .map((l, k) =>
              l.values.map((v, i) => (v != null ? <circle key={`${k}-${i}`} cx={sx(i)} cy={sy(v)} r={2.2} className={`dot ${l.className}`} /> : null)),
            )}
        </g>
        {refLines.map((r, i) => (
          <g key={i}>
            <line x1={P.l} x2={W - P.r} y1={sy(r.y)} y2={sy(r.y)} className={`refline ${r.className ?? ""}`} />
            {r.label && (
              <text x={P.l + 6} y={sy(r.y) - 5} className="ref-label">
                {r.label}
              </text>
            )}
          </g>
        ))}
        {labels.map((l, i) =>
          i % xTickEvery === 0 ? (
            <text key={i} x={sx(i)} y={H - 7} className="tick" textAnchor="middle">
              {l}
            </text>
          ) : null,
        )}
        {hover != null && <line x1={sx(hover)} x2={sx(hover)} y1={P.t} y2={H - P.b} className="crosshair" />}
      </svg>
      {hover != null && tooltip && (
        <div className="tooltip" style={{ left: `${(sx(hover) / W) * 100}%` }}>
          {tooltip(hover)}
        </div>
      )}
    </div>
  );
}

const ZONE_COLOR = { ready: "var(--ready)", moderate: "var(--moderate)", recover: "var(--recover)" } as const;

export function Ring({ score, zone, size = 200 }: { score: number; zone: keyof typeof ZONE_COLOR; size?: number }) {
  const r = 80;
  const c = 2 * Math.PI * r;
  return (
    <svg viewBox="0 0 200 200" width={size} height={size} className="ring" role="img" aria-label={`Readiness ${score}`}>
      <circle cx={100} cy={100} r={r} className="ring-track" />
      <circle
        cx={100}
        cy={100}
        r={r}
        className="ring-value"
        stroke={ZONE_COLOR[zone]}
        strokeDasharray={`${(c * score) / 100} ${c}`}
        transform="rotate(-90 100 100)"
      />
      <text x={100} y={108} textAnchor="middle" className="ring-score">
        {score}
      </text>
      <text x={100} y={134} textAnchor="middle" className="ring-unit">
        readiness
      </text>
    </svg>
  );
}

export function AcwrGauge({ value }: { value: number | null }) {
  // 0 to 2.0 on a half circle; 0.8-1.3 is the commonly cited sweet spot.
  const max = 2;
  const ang = (v: number) => Math.PI * (1 - Math.min(Math.max(v, 0), max) / max);
  const pt = (v: number, r: number) => [100 + r * Math.cos(ang(v)), 100 - r * Math.sin(ang(v))];
  const arc = (a: number, b: number, r: number) => {
    const [x0, y0] = pt(a, r);
    const [x1, y1] = pt(b, r);
    return `M${x0},${y0} A${r},${r} 0 0 1 ${x1},${y1}`;
  };
  const v = value ?? 0;
  const [nx, ny] = pt(v, 58);
  return (
    <svg viewBox="0 0 200 136" className="gauge" role="img" aria-label={`Load ratio ${value}`}>
      <path d={arc(0, 0.8, 78)} className="g-low" />
      <path d={arc(0.8, 1.3, 78)} className="g-good" />
      <path d={arc(1.3, 1.5, 78)} className="g-warn" />
      <path d={arc(1.5, 2, 78)} className="g-high" />
      <line x1={100} y1={100} x2={nx} y2={ny} className="g-needle" />
      <circle cx={100} cy={100} r={5} className="g-hub" />
      <text x={100} y={132} textAnchor="middle" className="g-value">
        {value == null ? "–" : value.toFixed(2)}
      </text>
      <text x={22} y={116} className="tick" textAnchor="middle">0</text>
      <text x={178} y={116} className="tick" textAnchor="middle">2.0</text>
    </svg>
  );
}

export function RangeBar({ low, mid, high }: { low: number; mid: number; high: number }) {
  const zone = mid >= 67 ? "ready" : mid >= 34 ? "moderate" : "recover";
  return (
    <div className="rangebar" title={`Likely ${low}–${high}`}>
      <div className="rb-track">
        <span className="rb-zone z1" />
        <span className="rb-zone z2" />
        <span className="rb-zone z3" />
        <div className="rb-range" style={{ left: `${low}%`, width: `${Math.max(high - low, 1)}%` }} />
        <div className="rb-mid" style={{ left: `${mid}%`, background: ZONE_COLOR[zone] }} />
      </div>
    </div>
  );
}

export function Heatmap({ matrix, labels }: { matrix: number[][]; labels: string[] }) {
  return (
    <div className="heatmap" style={{ gridTemplateColumns: `130px repeat(${labels.length}, 1fr)` }}>
      <div />
      {labels.map((l) => (
        <div key={l} className="hm-col">
          {l}
        </div>
      ))}
      {matrix.map((row, i) => {
        const total = row.reduce((a, b) => a + b, 0) || 1;
        return [
          <div key={`l${i}`} className="hm-row">
            {labels[i]}
          </div>,
          ...row.map((v, j) => {
            const share = v / total;
            return (
              <div
                key={`${i}-${j}`}
                className={`hm-cell ${i === j ? "diag" : ""}`}
                style={{ background: i === j ? `rgba(61,220,151,${0.12 + share * 0.8})` : share > 0 ? `rgba(255,107,107,${0.1 + share * 2.5})` : undefined }}
                title={`${labels[i]} predicted as ${labels[j]}: ${v} windows (${(share * 100).toFixed(1)}%)`}
              >
                {share >= 0.005 ? `${(share * 100).toFixed(share >= 0.1 ? 0 : 1)}` : ""}
              </div>
            );
          }),
        ];
      })}
    </div>
  );
}
