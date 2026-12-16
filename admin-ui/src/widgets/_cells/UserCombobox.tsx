import { useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import { keys } from '../../api/keys';
import { searchUsers } from '../../api/follows';
import type { UserSummary } from '../../api/types';
import { useDebounced } from './hooks';
import './cells.css';

interface Props {
  placeholder: string;
  value: UserSummary | null;
  onChange: (user: UserSummary | null) => void;
}

/** Debounced user-search combobox (lifted from widgets/follows so the ML
 *  console can reuse it). Queries the shared users/search endpoint via
 *  api/follows (not api/users.ts). */
export function UserCombobox({ placeholder, value, onChange }: Props) {
  const [text, setText] = useState('');
  const [open, setOpen] = useState(false);
  const q = useDebounced(text.trim(), 250);

  const { data: results = [], isFetching } = useQuery({
    queryKey: keys.users.search(q),
    queryFn: () => searchUsers(q),
    enabled: open && q.length >= 2,
  });

  if (value) {
    const label = value.nickname || value.name || value.email || `#${value.id}`;
    return (
      <div className="cbx-chosen">
        <span className="cbx-chosen-name" title={label}>
          {label}
        </span>
        <button type="button" className="btn btn-ghost btn-sm" onClick={() => onChange(null)}>
          ×
        </button>
      </div>
    );
  }

  return (
    <div className="cbx">
      <input
        className="cbx-input"
        placeholder={placeholder}
        value={text}
        onChange={(e) => {
          setText(e.target.value);
          setOpen(true);
        }}
        onFocus={() => setOpen(true)}
        onBlur={() => setTimeout(() => setOpen(false), 150)}
      />
      {open && q.length >= 2 && (
        <div className="cbx-menu">
          {isFetching && <div className="cbx-note">searching…</div>}
          {!isFetching && results.length === 0 && <div className="cbx-note">no matches</div>}
          {results.map((u) => {
            const label = u.nickname || u.name || u.email || `#${u.id}`;
            return (
              <button
                type="button"
                key={u.id}
                className="cbx-option"
                onMouseDown={(e) => {
                  e.preventDefault();
                  onChange(u);
                  setText('');
                  setOpen(false);
                }}
              >
                {u.profile_pic ? (
                  <img className="sc-avatar" src={u.profile_pic} alt="" />
                ) : (
                  <span className="sc-avatar sc-avatar-fallback">
                    {label.charAt(0).toUpperCase()}
                  </span>
                )}
                <span className="cbx-option-name">{label}</span>
              </button>
            );
          })}
        </div>
      )}
    </div>
  );
}
