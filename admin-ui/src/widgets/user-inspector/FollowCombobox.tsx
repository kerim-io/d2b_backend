// Debounced user-search combobox used to add a follower/following edge.
// Excludes the current user and existing edges from results.

import { useEffect, useRef, useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import { keys } from '../../api/keys';
import { searchUsers } from '../../api/users';
import type { UserSummary } from '../../api/types';

export default function FollowCombobox({
  excludeIds,
  onPick,
}: {
  excludeIds: ReadonlySet<number>;
  onPick: (user: UserSummary) => void;
}) {
  const [input, setInput] = useState('');
  const [q, setQ] = useState('');
  const [open, setOpen] = useState(false);
  const rootRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const t = setTimeout(() => setQ(input.trim()), 250);
    return () => clearTimeout(t);
  }, [input]);

  const enabled = q.length >= 2;
  const { data, isFetching } = useQuery({
    queryKey: keys.users.search(q),
    queryFn: () => searchUsers(q),
    enabled,
    staleTime: 10_000,
  });

  useEffect(() => {
    if (!open) return;
    const onDown = (e: PointerEvent) => {
      if (rootRef.current && !rootRef.current.contains(e.target as Node)) setOpen(false);
    };
    document.addEventListener('pointerdown', onDown);
    return () => document.removeEventListener('pointerdown', onDown);
  }, [open]);

  const results = (data ?? []).filter((u) => !excludeIds.has(u.id));
  const showDropdown = open && enabled;

  const pick = (u: UserSummary) => {
    onPick(u);
    setInput('');
    setQ('');
    setOpen(false);
  };

  return (
    <div className="ui-combobox" ref={rootRef}>
      <input
        className="ui-combobox-input"
        placeholder="Add by nickname, name or email…"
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
            pick(results[0]);
          }
        }}
      />
      {showDropdown && (
        <div className="ui-combobox-menu">
          {isFetching && results.length === 0 && <div className="ui-combobox-status">Searching…</div>}
          {!isFetching && results.length === 0 && <div className="ui-combobox-status">No matches</div>}
          {results.map((u) => {
            const label = u.nickname || u.name || u.email || `User ${u.id}`;
            return (
              <button
                key={u.id}
                type="button"
                className="ui-combobox-item"
                onMouseDown={(e) => {
                  e.preventDefault();
                  pick(u);
                }}
              >
                {u.profile_pic ? (
                  <img className="ui-chip-avatar" src={u.profile_pic} alt="" />
                ) : (
                  <span className="ui-chip-avatar is-empty">{label.charAt(0).toUpperCase()}</span>
                )}
                <span className="ui-combobox-name">{label}</span>
                {u.email && <span className="ui-combobox-sub">{u.email}</span>}
              </button>
            );
          })}
        </div>
      )}
    </div>
  );
}
