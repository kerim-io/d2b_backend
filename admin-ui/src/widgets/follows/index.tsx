import { useState } from 'react';
import { useQuery, useMutation, useQueryClient } from '@tanstack/react-query';
import { keys } from '../../api/keys';
import { listFollows, createFollow, deleteFollow } from '../../api/follows';
import type { FollowRow, UserSummary } from '../../api/types';
import { DataTable, ConfirmButton, Toolbar, type Column } from '../../lib/ui';
import { UserCell, Badge, fmtWhen, ErrorNote } from '../_cells/cells';
import { UserCombobox } from '../_cells/UserCombobox';
import './follows.css';

export default function Widget() {
  const qc = useQueryClient();
  const [page, setPage] = useState(1);
  const [follower, setFollower] = useState<UserSummary | null>(null);
  const [following, setFollowing] = useState<UserSummary | null>(null);

  const { data, isLoading, error } = useQuery({
    queryKey: keys.follows.list({ page }),
    queryFn: () => listFollows(page),
  });

  const invalidate = () => qc.invalidateQueries({ queryKey: keys.follows.lists() });

  const create = useMutation({
    mutationFn: () =>
      createFollow({ follower_id: follower!.id, following_id: following!.id }),
    onSettled: invalidate,
    onSuccess: () => {
      setFollower(null);
      setFollowing(null);
    },
  });

  const remove = useMutation({
    mutationFn: (id: number) => deleteFollow(id),
    onSettled: invalidate,
  });

  const columns: Column<FollowRow>[] = [
    {
      key: 'edge',
      header: 'Follower → Following',
      render: (r) => (
        <span className="follow-edge">
          <UserCell user={r.follower} />
          <span className="sc-arrow">→</span>
          <UserCell user={r.following} />
        </span>
      ),
    },
    {
      key: 'close',
      header: 'Close friend',
      render: (r) =>
        r.close_friend_status === 'accepted' ? (
          <Badge tone="info">close friend</Badge>
        ) : r.close_friend_status === 'pending' ? (
          <Badge tone="warn">pending</Badge>
        ) : (
          <span className="sc-dim">—</span>
        ),
    },
    {
      key: 'sharing',
      header: 'Location',
      render: (r) =>
        r.is_sharing_location ? <Badge tone="live">sharing</Badge> : <span className="sc-dim">—</span>,
    },
    { key: 'created', header: 'Created', width: '120px', render: (r) => fmtWhen(r.created_at) },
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

  const canAdd = follower !== null && following !== null && !create.isPending;

  return (
    <div className="section">
      <Toolbar>
        <span className="follows-form-label">Add follow</span>
        <UserCombobox placeholder="Follower…" value={follower} onChange={setFollower} />
        <span className="sc-arrow">→</span>
        <UserCombobox placeholder="Following…" value={following} onChange={setFollowing} />
        <button
          className="btn btn-primary btn-sm"
          disabled={!canAdd}
          onClick={() => create.mutate()}
        >
          {create.isPending ? 'Adding…' : 'Add'}
        </button>
      </Toolbar>

      {create.error && <ErrorNote error={create.error} />}
      {error ? (
        <ErrorNote error={error} />
      ) : (
        <div className="section-body">
          <DataTable
            columns={columns}
            rows={data?.items ?? []}
            rowKey={(r) => r.id}
            loading={isLoading}
            emptyText="No follows."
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
