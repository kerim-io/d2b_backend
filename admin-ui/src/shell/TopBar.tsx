// Global chrome: debounced user search (selection-as-broadcast) on the left,
// a realtime WS connection badge on the right. The TopBar itself must NOT
// re-render on realtime ticks — only the leaf ConnectionBadge subscribes.

import { useEffect, useRef, useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import { api, qs } from '../api/client';
import { keys } from '../api/keys';
import type { UserSummary } from '../api/types';
import { useUiStore } from '../stores/ui';
import { useRealtime } from '../stores/realtime';

export default function TopBar() {
  return (
    <header className="top-bar">
      <UserSearch />
      <div className="top-bar-right">
        <ConnectionBadge />
      </div>
    </header>
  );
}

function UserSearch() {
  const [input, setInput] = useState('');
  const [q, setQ] = useState('');
  const [open, setOpen] = useState(false);
  const rootRef = useRef<HTMLDivElement>(null);

  // Debounce the input into the query term (250ms).
  useEffect(() => {
    const t = setTimeout(() => setQ(input.trim()), 250);
    return () => clearTimeout(t);
  }, [input]);

  const enabled = q.length >= 2;
  const { data, isFetching, isError } = useQuery({
    queryKey: keys.users.search(q),
    queryFn: () => api.get<UserSummary[]>('/admin/api/users/search' + qs({ q })),
    enabled,
    staleTime: 10_000,
  });

  // Close the dropdown on outside click.
  useEffect(() => {
    if (!open) return;
    const onDown = (e: PointerEvent) => {
      if (rootRef.current && !rootRef.current.contains(e.target as Node)) setOpen(false);
    };
    document.addEventListener('pointerdown', onDown);
    return () => document.removeEventListener('pointerdown', onDown);
  }, [open]);

  const results = isError ? [] : (data ?? []);
  const showDropdown = open && enabled;

  const pick = (id: number) => {
    useUiStore.getState().select(id, { inspect: true });
    setInput('');
    setQ('');
    setOpen(false);
  };

  return (
    <div className="user-search" ref={rootRef}>
      <input
        className="user-search-input"
        placeholder="Search users…"
        value={input}
        spellCheck={false}
        autoComplete="off"
        onChange={(e) => {
          setInput(e.target.value);
          setOpen(true);
        }}
        onFocus={() => setOpen(true)}
        onKeyDown={(e) => {
          if (e.key === 'Escape') {
            setOpen(false);
            (e.target as HTMLInputElement).blur();
          } else if (e.key === 'Enter' && results.length > 0) {
            pick(results[0].id);
          }
        }}
      />
      {showDropdown && (
        <div className="user-search-menu">
          {isFetching && results.length === 0 && (
            <div className="user-search-status">Searching…</div>
          )}
          {!isFetching && results.length === 0 && (
            <div className="user-search-status">No matches</div>
          )}
          {results.map((u) => (
            <button
              key={u.id}
              type="button"
              className="user-search-item"
              // mousedown fires before input blur so the click always lands.
              onMouseDown={(e) => {
                e.preventDefault();
                pick(u.id);
              }}
            >
              {u.profile_pic ? (
                <img className="user-search-avatar" src={u.profile_pic} alt="" />
              ) : (
                <span className="user-search-avatar is-empty" aria-hidden />
              )}
              <span className="user-search-name">
                {u.nickname || u.name || u.email || `User ${u.id}`}
              </span>
              {u.email && <span className="user-search-sub">{u.email}</span>}
            </button>
          ))}
        </div>
      )}
    </div>
  );
}

/** Leaf realtime subscriber: reflects the WS connection state. */
function ConnectionBadge() {
  const state = useRealtime((s) => s.getConnectionState());
  const view =
    state === 'open'
      ? { cls: 'live', label: 'live' }
      : state === 'closed'
        ? { cls: 'stale', label: 'offline' }
        : { cls: 'recent', label: 'connecting' };

  return (
    <span className="conn-badge" title={`realtime: ${state}`}>
      <span className={`presence-dot ${view.cls}`} />
      <span className="conn-badge-label">{view.label}</span>
    </span>
  );
}
