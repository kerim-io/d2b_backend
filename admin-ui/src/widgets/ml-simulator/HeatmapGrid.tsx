// NxN pairwise probability matrix. Values come straight from the simulate
// response's 2D arrays (diagonal is null). Single-hue sequential fill on the
// accent; cell text flips to white once the fill is strong enough to carry it.

import { Fragment } from 'react';
import type { MlSimulateMatrix, UserSummary } from '../../api/types';
import { fmtP } from '../ml-shared/prob';

function label(u: UserSummary): string {
  return u.nickname || u.name || u.email || `#${u.id}`;
}

function Avatar({ user }: { user: UserSummary }) {
  const l = label(user);
  return user.profile_pic ? (
    <img className="sc-avatar" src={user.profile_pic} alt={l} title={l} loading="lazy" />
  ) : (
    <span className="sc-avatar sc-avatar-fallback" title={l}>
      {l.charAt(0).toUpperCase()}
    </span>
  );
}

export function HeatmapGrid({
  users,
  matrix,
  view,
  onPick,
}: {
  users: UserSummary[];
  matrix: MlSimulateMatrix;
  view: 'directed' | 'mutual';
  onPick: (i: number, j: number) => void;
}) {
  const n = users.length;
  const grid = view === 'directed' ? matrix.directed_p : matrix.mutual_p;

  const cellTitle = (i: number, j: number): string => {
    const out = matrix.directed_p[i]?.[j];
    const back = matrix.directed_p[j]?.[i];
    const mut = matrix.mutual_p[i]?.[j];
    const parts = [
      `${label(users[i])}→${label(users[j])} ${out != null ? fmtP(out) : '—'}`,
      `${label(users[j])}→${label(users[i])} ${back != null ? fmtP(back) : '—'}`,
      `mutual ${mut != null ? fmtP(mut) : '—'}`,
    ];
    if (matrix.already_follows[i]?.[j]) parts.push('already follows');
    if (matrix.uncertain[i]?.[j]) parts.push('mostly prior');
    return parts.join(' · ');
  };

  return (
    <div className="heatmap-scroll">
      <div
        className="heatmap"
        style={{ gridTemplateColumns: `minmax(80px, auto) repeat(${n}, minmax(58px, 1fr))` }}
        role="table"
        aria-label={`pairwise ${view} probabilities`}
      >
        <div className="heatmap-corner" aria-hidden />
        {users.map((u) => (
          <div key={`c-${u.id}`} className="heatmap-col-head">
            <Avatar user={u} />
          </div>
        ))}
        {users.map((row, i) => (
          <Fragment key={`r-${row.id}`}>
            <div className="heatmap-row-head" title={label(row)}>
              <Avatar user={row} />
              <span className="heatmap-row-name">{label(row)}</span>
            </div>
            {users.map((col, j) => {
              const p = grid[i]?.[j] ?? null;
              if (i === j || p === null) {
                return (
                  <div key={`d-${row.id}-${col.id}`} className="heatmap-cell is-diag" aria-hidden>
                    —
                  </div>
                );
              }
              const strong = p > 0.5;
              return (
                <button
                  type="button"
                  key={`x-${row.id}-${col.id}`}
                  className="heatmap-cell"
                  style={{
                    background: `color-mix(in srgb, var(--accent) ${(p * 100).toFixed(1)}%, transparent)`,
                    color: strong ? '#fff' : 'var(--text)',
                  }}
                  title={cellTitle(i, j)}
                  onClick={() => onPick(i, j)}
                >
                  {fmtP(p)}
                  {matrix.already_follows[i]?.[j] && (
                    <span className="heatmap-follow-mark" title="already follows">
                      ✓
                    </span>
                  )}
                </button>
              );
            })}
          </Fragment>
        ))}
      </div>
    </div>
  );
}
