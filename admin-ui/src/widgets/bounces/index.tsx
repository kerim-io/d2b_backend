import { useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import { keys } from '../../api/keys';
import { listBounces } from '../../api/bounces';
import type { BounceRow } from '../../api/types';
import { DataTable, Toolbar, type Column } from '../../lib/ui';
import { useUiStore } from '../../stores/ui';
import { UserCell, Badge, fmtWhen, ErrorNote } from '../_cells/cells';
import './bounces.css';

type StatusFilter = 'all' | 'active' | 'archived';

export default function Widget() {
  const [page, setPage] = useState(1);
  const [filter, setFilter] = useState<StatusFilter>('all');

  const status = filter === 'all' ? undefined : filter;
  const { data, isLoading, error } = useQuery({
    queryKey: keys.bounces.list({ page, status: status ?? 'all' }),
    queryFn: () => listBounces(page, status),
  });

  const columns: Column<BounceRow>[] = [
    { key: 'id', header: 'ID', width: '56px', render: (r) => <span className="sc-dim">#{r.id}</span> },
    { key: 'creator', header: 'Creator', render: (r) => <UserCell user={r.creator} /> },
    { key: 'venue', header: 'Venue', render: (r) => r.venue_name },
    {
      key: 'status',
      header: 'Status',
      width: '90px',
      render: (r) =>
        r.status === 'active' ? <Badge tone="live">active</Badge> : <Badge tone="muted">{r.status}</Badge>,
    },
    {
      key: 'flags',
      header: 'Flags',
      width: '120px',
      render: (r) => (
        <span className="bounce-flags">
          {r.is_public ? <Badge tone="info">public</Badge> : <Badge tone="muted">private</Badge>}
          {r.is_now && <Badge tone="warn">now</Badge>}
        </span>
      ),
    },
    { key: 'invites', header: 'Invites', width: '72px', align: 'right', render: (r) => r.invite_count },
    { key: 'when', header: 'Bounce time', width: '120px', render: (r) => fmtWhen(r.bounce_time) },
    { key: 'created', header: 'Created', width: '120px', render: (r) => fmtWhen(r.created_at) },
  ];

  return (
    <div className="section">
      <Toolbar>
        <div className="bounce-filter">
          {(['all', 'active', 'archived'] as StatusFilter[]).map((f) => (
            <button
              key={f}
              className={`btn btn-sm ${filter === f ? 'btn-primary' : 'btn-ghost'}`}
              onClick={() => {
                setFilter(f);
                setPage(1);
              }}
            >
              {f}
            </button>
          ))}
        </div>
      </Toolbar>

      {error ? (
        <ErrorNote error={error} />
      ) : (
        <div className="section-body">
          <DataTable
            columns={columns}
            rows={data?.items ?? []}
            rowKey={(r) => r.id}
            loading={isLoading}
            emptyText="No bounces."
            onRowClick={(r) =>
              useUiStore.getState().openOverlay({ kind: 'bounce-editor', bounceId: r.id })
            }
            page={data?.page}
            pages={data?.pages}
            total={data?.total}
            onPageChange={setPage}
          />
        </div>
      )}
    </div>
  );
}
