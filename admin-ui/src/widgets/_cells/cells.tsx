// Shared table-cell primitives for the CRUD sections (follows, checkins,
// bounces, places, featured). Not a frozen contract — owned by fe-sections.
// Kept in its own namespace folder so the six section widgets share one
// UserCell / Badge / date formatter instead of duplicating them.

import type { ReactNode } from 'react';
import { useUiStore } from '../../stores/ui';
import type { UserSummary } from '../../api/types';
import './cells.css';

function initials(user: UserSummary): string {
  const src = user.nickname || user.name || user.email || '?';
  return src.trim().charAt(0).toUpperCase() || '?';
}

/** Avatar + nickname. Clicking selects the user and opens the inspector,
 *  the shared selection-as-broadcast channel used across every section. */
export function UserCell({ user }: { user: UserSummary }) {
  const label = user.nickname || user.name || user.email || `#${user.id}`;
  return (
    <button
      type="button"
      className="sc-user"
      title={label}
      onClick={(e) => {
        e.stopPropagation();
        useUiStore.getState().select(user.id, { inspect: true });
      }}
    >
      {user.profile_pic ? (
        <img className="sc-avatar" src={user.profile_pic} alt="" loading="lazy" />
      ) : (
        <span className="sc-avatar sc-avatar-fallback">{initials(user)}</span>
      )}
      <span className="sc-user-name">{label}</span>
    </button>
  );
}

export type BadgeTone = 'default' | 'live' | 'warn' | 'info' | 'danger' | 'muted';

export function Badge({ children, tone = 'default' }: { children: ReactNode; tone?: BadgeTone }) {
  return <span className={`sc-badge tone-${tone}`}>{children}</span>;
}

/** Monospace, truncated identifier (place_id etc.) with full value on hover. */
export function Mono({ value }: { value: string | null }) {
  if (!value) return <span className="sc-dim">—</span>;
  return (
    <span className="sc-mono" title={value}>
      {value}
    </span>
  );
}

export function fmtWhen(iso: string | null): string {
  if (!iso) return '—';
  const t = Date.parse(iso);
  if (Number.isNaN(t)) return '—';
  const d = new Date(t);
  const now = Date.now();
  const diff = now - t;
  const min = 60_000;
  const hour = 60 * min;
  const day = 24 * hour;
  if (diff >= 0 && diff < min) return 'just now';
  if (diff >= 0 && diff < hour) return `${Math.floor(diff / min)}m ago`;
  if (diff >= 0 && diff < day) return `${Math.floor(diff / hour)}h ago`;
  return d.toLocaleDateString(undefined, { month: 'short', day: 'numeric', year: 'numeric' });
}

/** Renders an ApiError-ish message inside a section body. */
export function ErrorNote({ error }: { error: unknown }) {
  const msg = error instanceof Error ? error.message : String(error);
  return (
    <div className="sc-error" role="alert">
      {msg}
    </div>
  );
}
