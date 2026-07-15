// Users section widget — the primary directory of app users.
// Selection-as-broadcast: row click selects + opens the inspector; "Show on
// map" selects with focus and navigates to the map section.

import { useEffect, useMemo, useState } from 'react';
import { keepPreviousData, useQuery } from '@tanstack/react-query';
import { useNavigate } from 'react-router-dom';
import { DataTable, PresenceDot, Toolbar, type Column } from '../../lib/ui';
import { keys } from '../../api/keys';
import { listUsers } from '../../api/users';
import type { AdminUserListItem } from '../../api/types';
import { useUiStore } from '../../stores/ui';
import './users-table.css';

const PER_PAGE = 50;

function formatDate(iso: string | null): string {
  if (!iso) return '—';
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return '—';
  return d.toLocaleDateString(undefined, { year: '2-digit', month: 'short', day: 'numeric' });
}

function nameOf(u: AdminUserListItem): string {
  return u.name?.trim() || '—';
}

export default function UsersTable() {
  const navigate = useNavigate();
  const [page, setPage] = useState(1);
  const [input, setInput] = useState('');
  const [q, setQ] = useState('');

  const selectedUserId = useUiStore((s) => s.selectedUserId);

  // Debounce the search box into the query term (250ms) and reset to page 1.
  useEffect(() => {
    const t = setTimeout(() => {
      setQ(input.trim());
      setPage(1);
    }, 250);
    return () => clearTimeout(t);
  }, [input]);

  const { data, isFetching } = useQuery({
    queryKey: keys.users.list({ page, perPage: PER_PAGE, q: q || undefined }),
    queryFn: () => listUsers({ page, perPage: PER_PAGE, q: q || undefined }),
    placeholderData: keepPreviousData,
  });

  const rows = data?.items ?? [];
  const total = data?.total ?? 0;

  const columns = useMemo<Column<AdminUserListItem>[]>(
    () => [
      {
        key: 'presence',
        header: '',
        width: '28px',
        align: 'center',
        render: (u) => <PresenceDot userId={u.id} />,
      },
      { key: 'id', header: 'ID', width: '56px', render: (u) => <span className="ut-mono">{u.id}</span> },
      {
        key: 'nickname',
        header: 'Nickname',
        render: (u) => u.nickname || <span className="ut-dim">—</span>,
      },
      { key: 'name', header: 'Name', render: (u) => <span className="ut-dim">{nameOf(u)}</span> },
      {
        key: 'email',
        header: 'Email',
        render: (u) => (u.email ? <span className="ut-mono ut-dim">{u.email}</span> : <span className="ut-dim">—</span>),
      },
      {
        key: 'ig',
        header: 'Instagram',
        render: (u) =>
          u.instagram_handle ? (
            <span className="ut-ig">
              @{u.instagram_handle}
              {u.instagram_verified && (
                <span className="ut-verified" title="Instagram verified">
                  ✓
                </span>
              )}
            </span>
          ) : (
            <span className="ut-dim">—</span>
          ),
      },
      {
        key: 'flags',
        header: 'Flags',
        render: (u) => (
          <span className="ut-flags">
            {u.is_admin && <span className="ut-badge is-admin" title="Administrator">admin</span>}
            {u.is_private && <span className="ut-badge is-private" title="Private profile">private</span>}
            {u.can_post && <span className="ut-badge is-post" title="Can post bounces">post</span>}
            {!u.is_active && <span className="ut-badge is-inactive" title="Deactivated">inactive</span>}
          </span>
        ),
      },
      {
        key: 'followers',
        header: 'Followers',
        align: 'right',
        render: (u) => <span className="ut-mono">{u.follower_count}</span>,
      },
      {
        key: 'following',
        header: 'Following',
        align: 'right',
        render: (u) => <span className="ut-mono">{u.following_count}</span>,
      },
      {
        key: 'created',
        header: 'Created',
        align: 'right',
        render: (u) => <span className="ut-dim">{formatDate(u.created_at)}</span>,
      },
    ],
    [],
  );

  const showOnMap = () => {
    if (selectedUserId === null) return;
    useUiStore.getState().select(selectedUserId, { focus: true });
    navigate('/map');
  };

  return (
    <div className="users-table-widget">
      <Toolbar>
        <input
          className="ut-search"
          placeholder="Search nickname, name, email, IG…"
          value={input}
          spellCheck={false}
          autoComplete="off"
          onChange={(e) => setInput(e.target.value)}
        />
        <span className="ut-total">{total.toLocaleString()} users</span>
        <div className="ut-toolbar-right">
          <button
            className="btn"
            disabled={selectedUserId === null}
            onClick={showOnMap}
            title={selectedUserId === null ? 'Select a user first' : 'Focus this user on the live map'}
          >
            Show on map
          </button>
          <button
            className="btn btn-primary"
            onClick={() => useUiStore.getState().openOverlay({ kind: 'user-create' })}
          >
            New user
          </button>
        </div>
      </Toolbar>

      <DataTable
        columns={columns}
        rows={rows}
        rowKey={(u) => u.id}
        onRowClick={(u) => useUiStore.getState().select(u.id, { inspect: true })}
        selectedKey={selectedUserId}
        loading={isFetching}
        emptyText={q ? `No users match “${q}”.` : 'No users yet.'}
        page={data?.page ?? page}
        pages={data?.pages ?? 1}
        total={total}
        onPageChange={setPage}
      />
    </div>
  );
}
