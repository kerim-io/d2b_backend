import { useState } from 'react';
import { useQuery, useMutation, useQueryClient } from '@tanstack/react-query';
import { keys } from '../../api/keys';
import { listCheckins, deleteCheckin } from '../../api/checkins';
import type { CheckinRow } from '../../api/types';
import { DataTable, ConfirmButton, Toolbar, type Column } from '../../lib/ui';
import { UserCell, Badge, Mono, fmtWhen, ErrorNote } from '../_cells/cells';
import './checkins.css';

export default function Widget() {
  const qc = useQueryClient();
  const [page, setPage] = useState(1);
  const [activeOnly, setActiveOnly] = useState(false);

  const { data, isLoading, error } = useQuery({
    queryKey: keys.checkins.list({ page, activeOnly }),
    queryFn: () => listCheckins(page, activeOnly),
  });

  const remove = useMutation({
    mutationFn: (id: number) => deleteCheckin(id),
    onSettled: () => qc.invalidateQueries({ queryKey: keys.checkins.lists() }),
  });

  const columns: Column<CheckinRow>[] = [
    { key: 'user', header: 'User', render: (r) => <UserCell user={r.user} /> },
    { key: 'venue', header: 'Venue', render: (r) => r.venue_name || <span className="sc-dim">—</span> },
    { key: 'place', header: 'Place ID', width: '180px', render: (r) => <Mono value={r.place_id} /> },
    {
      key: 'active',
      header: 'Status',
      width: '90px',
      render: (r) => (r.is_active ? <Badge tone="live">active</Badge> : <Badge tone="muted">ended</Badge>),
    },
    { key: 'created', header: 'Created', width: '120px', render: (r) => fmtWhen(r.created_at) },
    { key: 'seen', header: 'Last seen', width: '120px', render: (r) => fmtWhen(r.last_seen_at) },
    {
      key: 'actions',
      header: '',
      width: '90px',
      align: 'right',
      render: (r) => (
        <ConfirmButton
          label="Delete"
          className="btn btn-danger btn-sm"
          disabled={remove.isPending}
          onConfirm={() => remove.mutate(r.id)}
        />
      ),
    },
  ];

  return (
    <div className="section">
      <Toolbar>
        <label className="checkins-toggle">
          <input
            type="checkbox"
            checked={activeOnly}
            onChange={(e) => {
              setActiveOnly(e.target.checked);
              setPage(1);
            }}
          />
          Active only
        </label>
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
            emptyText="No check-ins."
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
