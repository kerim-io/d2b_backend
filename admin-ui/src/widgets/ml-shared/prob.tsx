// Presentation primitives shared by the ML console widgets. Pure rendering —
// every number displayed is passed in from an /admin/api/ml/* response.

import type { ReactNode } from 'react';
import './ml-shared.css';

/** Probability formatter: `0.0005 → <0.1%`, else one decimal percent. */
export function fmtP(p: number): string {
  if (p < 0.0005) return '<0.1%';
  return (p * 100).toFixed(1) + '%';
}

/** Absolute local time for window captions / tooltips. */
export function fmtAbs(iso: string): string {
  const t = Date.parse(iso);
  if (Number.isNaN(t)) return iso;
  return new Date(t).toLocaleString(undefined, {
    month: 'short',
    day: 'numeric',
    hour: '2-digit',
    minute: '2-digit',
  });
}

function fmtHm(iso: string): string {
  const t = Date.parse(iso);
  if (Number.isNaN(t)) return '';
  return new Date(t).toLocaleTimeString(undefined, { hour: '2-digit', minute: '2-digit' });
}

/** Small warn badge for mostly-prior posteriors (server-side `uncertain`). */
export function UncertainBadge() {
  return (
    <span className="sc-badge tone-warn" title="posterior is mostly prior (sd above threshold)">
      ~prior
    </span>
  );
}

/** Inline probability bar + formatted value; raw value in the tooltip. */
export function ProbCell({
  p,
  uncertain,
  bold,
}: {
  p: number;
  uncertain?: boolean;
  bold?: boolean;
}) {
  return (
    <span className={`prob-cell${bold ? ' is-bold' : ''}`} title={p.toFixed(4)}>
      <span className="prob-track" aria-hidden>
        <span
          className={`prob-fill${uncertain ? ' is-uncertain' : ''}`}
          style={{ width: `${Math.max(0, Math.min(1, p)) * 100}%` }}
        />
      </span>
      <span className="prob-text">{fmtP(p)}</span>
      {uncertain && <UncertainBadge />}
    </span>
  );
}

/** Monospace posterior summary: `μ 1.42 · σ 0.63`. */
export function MuSd({ mu, sd }: { mu: number; sd: number }) {
  return (
    <span className="mu-sd" title={`mu=${mu} sd=${sd}`}>
      μ {mu.toFixed(2)} · σ {sd.toFixed(2)}
    </span>
  );
}

/** Horizontal diverging bar centered at 0 for prior-component contributions.
 *  Positive extends right (--live), negative left (--danger); neutral hairline
 *  midpoint. `max` is the shared scale across all rows of one story. */
export function SignedBar({
  label,
  value,
  max,
  hint,
}: {
  label: string;
  value: number;
  max: number;
  hint?: string;
}) {
  const scale = Math.max(max, 0.5);
  const half = Math.min(Math.abs(value) / scale, 1) * 50;
  return (
    <div className="signed-bar" title={hint ?? `${label}: ${value.toFixed(4)}`}>
      <span className="signed-bar-label">{label}</span>
      <span className="signed-bar-track" aria-hidden>
        <span className="signed-bar-zero" />
        <span
          className={`signed-bar-fill ${value < 0 ? 'is-neg' : 'is-pos'}`}
          style={
            value < 0
              ? { right: '50%', width: `${half}%` }
              : { left: '50%', width: `${half}%` }
          }
        />
      </span>
      <span className={`signed-bar-value ${value < 0 ? 'is-neg' : 'is-pos'}`}>
        {value >= 0 ? '+' : ''}
        {value.toFixed(2)}
      </span>
    </div>
  );
}

/** Cumulative step timeline (SVG): expected arrivals over the window with a
 *  vertical "now" marker. Points come straight from the forecast payload. */
export function Steps({
  points,
  nowIso,
  height = 96,
  ariaLabel,
}: {
  points: { t_iso: string; expected_cumulative: number }[];
  nowIso?: string;
  height?: number;
  ariaLabel: string;
}) {
  if (points.length === 0) return null;
  const width = 560; // viewBox units; scales to container via CSS
  const padX = 6;
  const padTop = 14;
  const padBottom = 18;
  const ts = points.map((pt) => Date.parse(pt.t_iso));
  const t0 = Math.min(...ts);
  const t1 = Math.max(...ts);
  const span = Math.max(t1 - t0, 1);
  const vmax = Math.max(...points.map((pt) => pt.expected_cumulative), 0.001);
  const x = (t: number) => padX + ((t - t0) / span) * (width - 2 * padX);
  const y = (v: number) => padTop + (1 - v / vmax) * (height - padTop - padBottom);

  // Step path: horizontal to the next timestamp, then vertical to its value.
  let d = '';
  points.forEach((pt, idx) => {
    const px = x(ts[idx]);
    const py = y(pt.expected_cumulative);
    if (idx === 0) {
      d += `M ${px.toFixed(1)} ${py.toFixed(1)}`;
    } else {
      d += ` H ${px.toFixed(1)} V ${py.toFixed(1)}`;
    }
  });

  const nowT = nowIso ? Date.parse(nowIso) : Date.now();
  const showNow = nowT >= t0 && nowT <= t1;
  const last = points[points.length - 1];
  const mid = points[Math.floor(points.length / 2)];
  const baseY = y(0);

  return (
    <div className="steps-wrap">
      <svg
        className="steps-svg"
        viewBox={`0 0 ${width} ${height}`}
        role="img"
        aria-label={ariaLabel}
        preserveAspectRatio="none"
      >
        <line className="steps-axis" x1={padX} y1={baseY} x2={width - padX} y2={baseY} />
        {showNow && (
          <line
            className="steps-now"
            x1={x(nowT)}
            y1={padTop - 4}
            x2={x(nowT)}
            y2={baseY}
          />
        )}
        <path className="steps-path" d={d} />
        <circle
          className="steps-end"
          cx={x(ts[ts.length - 1])}
          cy={y(last.expected_cumulative)}
          r={3.5}
        />
        <text
          className="steps-label steps-terminal"
          x={Math.min(x(ts[ts.length - 1]), width - padX) - 4}
          y={Math.max(y(last.expected_cumulative) - 6, 10)}
          textAnchor="end"
        >
          {last.expected_cumulative.toFixed(1)}
        </text>
      </svg>
      <div className="steps-ticks" aria-hidden>
        <span>{fmtHm(points[0].t_iso)}</span>
        <span>{mid ? fmtHm(mid.t_iso) : ''}</span>
        <span>{fmtHm(last.t_iso)}</span>
      </div>
    </div>
  );
}

/** Honest pick-something / nothing-here state (same look as the shell
 *  placeholder, without its "under construction" subtitle). */
export function Empty({ children }: { children: ReactNode }) {
  return (
    <div className="ml-empty">
      <span>{children}</span>
    </div>
  );
}

/** Dim reason chips (max n) coming from the model's `reasons[]`. */
export function ReasonChips({ reasons, max = 2 }: { reasons: string[]; max?: number }) {
  if (reasons.length === 0) return <span className="sc-dim">—</span>;
  return (
    <span className="reason-chips">
      {reasons.slice(0, max).map((r, i) => (
        <span key={i} className="reason-chip" title={r}>
          {r}
        </span>
      ))}
    </span>
  );
}
