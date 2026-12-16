// ml.connections — ranked list over OTHER users: who the model thinks the
// selected user will follow / be followed by / match with, with posterior
// probabilities. Row click prefills the pair inspector (side slot).

import { useState } from 'react';
import { useQuery, keepPreviousData } from '@tanstack/react-query';
import { keys } from '../../api/keys';
import { getConnections, getMlStatus } from '../../api/ml';
import type { MlConnectionItem, MlConnectionsSort, UserSummary } from '../../api/types';
import { DataTable, Toolbar, type Column } from '../../lib/ui';
import { Badge, ErrorNote, UserCell } from '../_cells/cells';
import { UserCombobox } from '../_cells/UserCombobox';
import { Empty, MuSd, ProbCell, ReasonChips } from '../ml-shared/prob';
import { useMlStore } from '../ml-shared/store';
import { UserInsightPanel } from './UserInsightPanel';
import '../ml-shared/ml-shared.css';
import './ml-connections.css';

const LIMITS = [25, 50, 100] as const;
const SORTS: { value: MlConnectionsSort; label: string }[] = [
  { value: 'mutual', label: 'mutual' },
  { value: 'outgoing', label: 'outgoing' },
  { value: 'incoming', label: 'incoming' },
  { value: 'connect', label: 'connect' },
];

export default function Widget() {
  const [user, setUser] = useState<UserSummary | null>(null);
  const [limit, setLimit] = useState<number>(50);
  const [sort, setSort] = useState<MlConnectionsSort>('mutual');
  const [includeFollowed, setIncludeFollowed] = useState(true);
  const [page, setPage] = useState(1);

  const offset = (page - 1) * limit;
  const { data, isLoading, error, isFetching } = useQuery({
    queryKey: user
      ? keys.ml.connections(user.id, { limit, offset, sort, excludeFollowed: !includeFollowed })
      : ['ml', 'connections', 'none'],
    queryFn: () =>
      getConnections(user!.id, { limit, offset, sort, excludeFollowed: !includeFollowed }),
    enabled: user !== null,
    placeholderData: keepPreviousData,
  });

  // Encounter horizon for honest column tooltips; cached status query — no
  // number is invented client-side (same pattern as ml-venue).
  const { data: status } = useQuery({
    queryKey: keys.ml.status(),
    queryFn: getMlStatus,
    staleTime: 30_000,
  });
  const horizonDays = status?.encounter.horizon_days;

  const viewerLabel = user ? user.nickname || user.name || user.email || `#${user.id}` : '';

  // Honest-empty cell for p_meet / p_connect (both null together: model
  // unfitted, or this pair is off-candidate).
  const encounterActive = data?.encounter_model_active ?? true;
  const nullEstimate = (
    <span
      className="sc-dim"
      title={
        encounterActive
          ? 'off-candidate pair: no shared venue mass, tie, or co-presence'
          : 'encounter model not fitted'
      }
    >
      —
    </span>
  );

  const columns: Column<MlConnectionItem>[] = [
    {
      key: 'rank',
      header: '#',
      width: '44px',
      render: (r) => (
        // data.offset (server-echoed for the rows actually displayed), not the
        // local offset — keepPreviousData shows stale rows during transitions.
        <span className="sc-dim">{(data?.offset ?? 0) + (data?.items.indexOf(r) ?? 0) + 1}</span>
      ),
    },
    { key: 'user', header: 'User', render: (r) => <UserCell user={r.user} /> },
    {
      key: 'p_out',
      header: `P(${viewerLabel || 'i'}→j)`,
      render: (r) => <ProbCell p={r.p_out} uncertain={r.uncertain} />,
    },
    { key: 'p_in', header: 'P(j→i)', render: (r) => <ProbCell p={r.p_in} /> },
    {
      key: 'p_mutual',
      header: 'Mutual',
      render: (r) => <ProbCell p={r.p_mutual} bold />,
    },
    {
      key: 'p_meet',
      header: (
        <span
          title={
            horizonDays !== undefined
              ? `P(cross paths within the ${horizonDays}d encounter horizon)`
              : 'P(cross paths within the encounter horizon)'
          }
        >
          P(meet)
        </span>
      ),
      render: (r) => (r.p_meet === null ? nullEstimate : <ProbCell p={r.p_meet} />),
    },
    {
      key: 'p_connect',
      header: (
        <span title={`composed meet x follow / remote channel, directed ${viewerLabel || 'i'}→j`}>
          P(connect)
        </span>
      ),
      render: (r) =>
        r.p_connect === null ? nullEstimate : <ProbCell p={r.p_connect} bold={sort === 'connect'} />,
    },
    {
      key: 'musd',
      header: 'μ ± σ (out)',
      render: (r) => <MuSd mu={r.mu_out} sd={r.sd_out} />,
    },
    {
      key: 'follow',
      header: 'Follow',
      render: (r) =>
        r.already_follows && r.follows_back ? (
          <Badge tone="live">mutual</Badge>
        ) : r.already_follows ? (
          <Badge tone="info">{viewerLabel} follows</Badge>
        ) : r.follows_back ? (
          <Badge tone="info">follows {viewerLabel}</Badge>
        ) : (
          <span className="sc-dim">—</span>
        ),
    },
    {
      key: 'reasons',
      header: 'Reasons',
      render: (r) => <ReasonChips reasons={r.reasons} />,
    },
  ];

  const pages = data && data.total > 0 ? Math.max(1, Math.ceil(data.total / limit)) : undefined;

  return (
    <div className="section ml-connections">
      <Toolbar>
        <span className="ml-caption">Rank connections for</span>
        <UserCombobox
          placeholder="Pick a user…"
          value={user}
          onChange={(u) => {
            setUser(u);
            setPage(1);
          }}
        />
        <select
          value={limit}
          onChange={(e) => {
            setLimit(Number(e.target.value));
            setPage(1);
          }}
          title="rows per page"
        >
          {LIMITS.map((l) => (
            <option key={l} value={l}>
              {l}
            </option>
          ))}
        </select>
        <select
          value={sort}
          onChange={(e) => {
            setSort(e.target.value as MlConnectionsSort);
            setPage(1);
          }}
          title="sort by"
        >
          {SORTS.map((s) => (
            <option
              key={s.value}
              value={s.value}
              disabled={s.value === 'connect' && data !== undefined && !data.encounter_model_active}
              title={
                s.value === 'connect' && data !== undefined && !data.encounter_model_active
                  ? 'encounter model not fitted'
                  : undefined
              }
            >
              by {s.label}
            </option>
          ))}
        </select>
        <label className="ml-check">
          <input
            type="checkbox"
            checked={includeFollowed}
            onChange={(e) => {
              setIncludeFollowed(e.target.checked);
              setPage(1);
            }}
          />
          include already-followed
        </label>
        <span className="spacer" />
        {data && (
          <span className="ml-caption">
            {data.candidates_considered.toLocaleString()} of{' '}
            {data.candidates_total.toLocaleString()} candidates scored
            {data.truncated ? ' (truncated)' : ''}
            {isFetching ? ' · refreshing…' : ''}
          </span>
        )}
      </Toolbar>

      {data && !data.encounter_model_active && (
        <div className="ml-caption connections-note" role="note">
          {data.sort_note ??
            'encounter model not fitted (thin co-presence data) — P(meet) / P(connect) unavailable, "by connect" sort disabled'}
        </div>
      )}

      {user && <UserInsightPanel user={user} />}

      {!user ? (
        <Empty>Pick a user to see who the model thinks they&rsquo;ll connect with.</Empty>
      ) : error ? (
        <ErrorNote error={error} />
      ) : (
        <div className="section-body">
          <DataTable
            columns={columns}
            rows={data?.items ?? []}
            rowKey={(r) => r.user.id}
            loading={isLoading}
            emptyText={`The model cannot score any other user for ${viewerLabel}.`}
            page={data ? Math.floor(data.offset / data.limit) + 1 : undefined}
            pages={pages}
            total={data?.total}
            onPageChange={setPage}
            onRowClick={(r) => useMlStore.getState().setPair(user, r.user)}
          />
        </div>
      )}
    </div>
  );
}
