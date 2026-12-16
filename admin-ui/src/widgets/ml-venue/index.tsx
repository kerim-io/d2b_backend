// ml.venue — venue forecast: Poisson-binomial expectation over bounce
// commitments plus the per-person arrival probabilities behind it. Window is
// sent as absolute ISO bounds; the response echoes the window actually used.

import { useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import { keys } from '../../api/keys';
import { getMlStatus, getVenueForecast } from '../../api/ml';
import type { MlForecastPerson, MlPredictedRegular, MlVenueSearchResult } from '../../api/types';
import { DataTable, StatTile, Toolbar, type Column } from '../../lib/ui';
import { Badge, ErrorNote, UserCell, fmtWhen } from '../_cells/cells';
import { VenueCombobox } from '../ml-shared/VenueCombobox';
import { Empty, ProbCell, Steps, fmtAbs } from '../ml-shared/prob';
import '../ml-shared/ml-shared.css';
import './ml-venue.css';

const BACK_OPTIONS = [0, 3, 6, 12] as const;
const AHEAD_OPTIONS = [6, 12, 24, 48] as const;

function roleBadge(p: MlForecastPerson) {
  const tone =
    p.status === 'arrived' || p.role === 'accepted'
      ? 'live'
      : p.role === 'creator'
        ? 'info'
        : p.role === 'declined'
          ? 'danger'
          : 'warn';
  return <Badge tone={tone}>{p.role}</Badge>;
}

export default function Widget() {
  const [venue, setVenue] = useState<MlVenueSearchResult | null>(null);
  const [hoursBack, setHoursBack] = useState<number>(3);
  const [hoursAhead, setHoursAhead] = useState<number>(24);

  const { data, isLoading, error, dataUpdatedAt } = useQuery({
    queryKey: venue
      ? keys.ml.venueForecast(venue.place_id, { hoursBack, hoursAhead })
      : ['ml', 'venue-forecast', 'none'],
    // Window recomputed per fetch so the 60s refetch slides it with "now".
    queryFn: () =>
      getVenueForecast(
        venue!.place_id,
        new Date(Date.now() - hoursBack * 3_600_000).toISOString(),
        new Date(Date.now() + hoursAhead * 3_600_000).toISOString(),
      ),
    enabled: venue !== null,
    refetchInterval: 60_000, // arrivals land live
  });

  // Forecast constants (Beta prior, late decay) for honest tooltips; cached
  // status query — no extra number is invented client-side.
  const { data: status } = useQuery({
    queryKey: keys.ml.status(),
    queryFn: getMlStatus,
    staleTime: 30_000,
  });
  const fc = status?.forecast_constants;

  const columns: Column<MlForecastPerson>[] = [
    { key: 'user', header: 'User', render: (r) => <UserCell user={r.user} /> },
    { key: 'p', header: 'P(show)', render: (r) => <ProbCell p={r.p} /> },
    { key: 'role', header: 'Role', render: (r) => roleBadge(r) },
    {
      key: 'arrived',
      header: 'Arrived',
      render: (r) =>
        r.status === 'arrived' ? (
          <span className="venue-arrived">
            <Badge tone="live">arrived</Badge>
            {r.arrived_at && <span className="ml-caption"> {fmtWhen(r.arrived_at)}</span>}
          </span>
        ) : (
          <span className="sc-dim">—</span>
        ),
    },
    {
      key: 'ft',
      header: 'Follow-through',
      render: (r) => (
        <span
          title={
            fc
              ? `Beta(${fc.beta_prior_a}+${r.n_shown_up}, ${fc.beta_prior_b}+${
                  r.n_committed - r.n_shown_up
                }) over ${r.n_committed} settled commitments`
              : `posterior over ${r.n_committed} settled commitments (${r.n_shown_up} shown up)`
          }
        >
          {r.follow_through_posterior.toFixed(2)}
          {r.n_committed === 0 && <span className="sc-dim"> (prior only)</span>}
        </span>
      ),
    },
    {
      key: 'late',
      header: 'Late',
      render: (r) =>
        r.minutes_late !== null && r.minutes_late > 0 ? (
          <span
            title={
              fc
                ? `p decayed by exp(−m/${fc.late_decay_minutes})`
                : 'arrival probability decays with lateness'
            }
          >
            {Math.round(r.minutes_late)}m
          </span>
        ) : (
          <span className="sc-dim">—</span>
        ),
    },
  ];

  // Habitual visitors from the visit-propensity model — a different model and
  // population than the bounce-commitment people above (the lists never overlap).
  const regularsColumns: Column<MlPredictedRegular>[] = [
    { key: 'user', header: 'User', render: (r) => <UserCell user={r.user} /> },
    {
      key: 'p_visit',
      header: (
        <span title="habitual-visit propensity from this user's check-in history at this venue over the shown window — not a bounce commitment">
          P(visit)
        </span>
      ),
      render: (r) => <ProbCell p={r.p_visit} />,
    },
  ];

  const f = data?.forecast ?? null;

  return (
    <div className="section ml-venue">
      <Toolbar>
        <VenueCombobox placeholder="Search a venue…" value={venue} onChange={setVenue} />
        <label className="ml-caption venue-window-label">
          back
          <select value={hoursBack} onChange={(e) => setHoursBack(Number(e.target.value))}>
            {BACK_OPTIONS.map((h) => (
              <option key={h} value={h}>
                {h}h
              </option>
            ))}
          </select>
        </label>
        <label className="ml-caption venue-window-label">
          ahead
          <select value={hoursAhead} onChange={(e) => setHoursAhead(Number(e.target.value))}>
            {AHEAD_OPTIONS.map((h) => (
              <option key={h} value={h}>
                {h}h
              </option>
            ))}
          </select>
        </label>
        <span className="spacer" />
        {data && (
          <span className="ml-caption" title={`${data.window.start} → ${data.window.end}`}>
            window {fmtAbs(data.window.start)} → {fmtAbs(data.window.end)}
            {data.window.default ? ' (default)' : ''}
          </span>
        )}
      </Toolbar>

      {!venue ? (
        <Empty>Search a venue known to the app.</Empty>
      ) : error ? (
        <ErrorNote error={error} />
      ) : isLoading || !data ? (
        <div className="ml-loading">
          <span className="spinner" /> forecasting…
        </div>
      ) : (
        <div className="section-body venue-body">
          {f === null ? (
            <Empty>
              No active bounces at {data.venue.name || data.venue.place_id} in this window — the
              forecast model observes bounce commitments, so there is nothing to forecast.
            </Empty>
          ) : (
            <>
              <div className="venue-stats">
                <StatTile
                  label="Expected"
                  value={f.expected.toFixed(1)}
                  hint="Poisson-binomial mean"
                />
                <StatTile
                  label="~90% interval"
                  value={`${f.low.toFixed(0)}–${f.high.toFixed(0)}`}
                  hint="over arrival outcomes"
                />
                <StatTile
                  label="Arrived"
                  value={f.arrived_count}
                  tone={f.arrived_count > 0 ? 'live' : 'default'}
                  hint="checked in so far"
                />
                <StatTile
                  label="People considered"
                  value={f.invited_count}
                  hint="commitments seen"
                />
              </div>

              {f.timeline.length > 0 && (
                <Steps
                  points={f.timeline}
                  nowIso={new Date(dataUpdatedAt || Date.now()).toISOString()}
                  ariaLabel={`Cumulative expected arrivals at ${data.venue.name ?? 'venue'}`}
                />
              )}

              {f.bounces.length > 0 && (
                <div className="ml-table-scroll">
                  <table className="ml-table">
                    <thead>
                      <tr>
                        <th>bounce</th>
                        <th>time</th>
                        <th>expected</th>
                        <th>arrived / invited</th>
                      </tr>
                    </thead>
                    <tbody>
                      {f.bounces.map((b) => (
                        <tr key={b.bounce_id}>
                          <td>{b.title || `#${b.bounce_id}`}</td>
                          <td title={b.bounce_time}>{fmtWhen(b.bounce_time)}</td>
                          <td>{b.expected.toFixed(1)}</td>
                          <td>
                            {b.arrived} / {b.invited}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}

              <h4 className="venue-people-title">Who the model believes will be there</h4>
              <DataTable
                columns={columns}
                rows={data.people}
                rowKey={(r) => r.user.id}
                emptyText="No commitments in this window."
              />
            </>
          )}

          <div className="venue-regulars-head">
            <h4 className="venue-people-title">Predicted regulars</h4>
            {!data.propensity_model_active && <Badge tone="warn">model not fitted</Badge>}
          </div>
          <div className="ml-caption">
            Habitual-visit propensity from real check-in history at this venue over the same
            window — not bounce invitees; the two lists never overlap.
          </div>
          {data.predicted_regulars.length > 0 ? (
            <DataTable
              columns={regularsColumns}
              rows={data.predicted_regulars}
              rowKey={(r) => r.user.id}
            />
          ) : (
            <Empty>
              No predicted regulars
              {data.predicted_regulars_reason ? ` — ${data.predicted_regulars_reason}` : '.'}
            </Empty>
          )}
        </div>
      )}
    </div>
  );
}
