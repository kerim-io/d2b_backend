// ml.simulator — "put" a selection of users in a room (optionally a venue) and
// see the model's pairwise interaction probabilities plus each user's affinity
// to the venue. Pairwise Ps are venue-independent under the current model —
// the venue only adds per-person context (stated in the UI).

import { useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import { keys } from '../../api/keys';
import { simulate } from '../../api/ml';
import type { MlVenueSearchResult, UserSummary } from '../../api/types';
import { StatTile, Toolbar } from '../../lib/ui';
import { ErrorNote } from '../_cells/cells';
import { UserCombobox } from '../_cells/UserCombobox';
import { VenueCombobox } from '../ml-shared/VenueCombobox';
import { Empty, UncertainBadge } from '../ml-shared/prob';
import { useMlStore } from '../ml-shared/store';
import { HeatmapGrid } from './HeatmapGrid';
import '../ml-shared/ml-shared.css';
import './ml-simulator.css';

const MAX_USERS = 12;

function label(u: UserSummary): string {
  return u.nickname || u.name || u.email || `#${u.id}`;
}

export default function Widget() {
  const [users, setUsers] = useState<UserSummary[]>([]);
  const [venue, setVenue] = useState<MlVenueSearchResult | null>(null);
  const [view, setView] = useState<'directed' | 'mutual'>('mutual');

  const ids = users.map((u) => u.id);
  const enabled = users.length >= 2;

  const { data, isLoading, error, isFetching } = useQuery({
    queryKey: enabled
      ? keys.ml.simulate(ids, venue?.place_id ?? null)
      : ['ml', 'simulate', 'none'],
    queryFn: () => simulate({ user_ids: ids, place_id: venue?.place_id ?? null }),
    enabled,
    retry: 1,
    staleTime: 60_000,
  });

  const addUser = (u: UserSummary | null) => {
    if (!u) return;
    setUsers((prev) =>
      prev.some((x) => x.id === u.id) || prev.length >= MAX_USERS ? prev : [...prev, u],
    );
  };

  const removeUser = (id: number) => setUsers((prev) => prev.filter((u) => u.id !== id));

  return (
    <div className="section ml-simulator">
      <Toolbar>
        <span className="ml-caption">Put</span>
        <UserCombobox placeholder="Add user…" value={null} onChange={addUser} />
        <span className="ml-caption">in</span>
        <VenueCombobox placeholder="(optional) venue…" value={venue} onChange={setVenue} />
        <span className="spacer" />
        <div className="sim-view-toggle" role="group" aria-label="matrix view">
          <button
            type="button"
            className={`btn btn-sm${view === 'mutual' ? ' is-on' : ''}`}
            onClick={() => setView('mutual')}
          >
            mutual
          </button>
          <button
            type="button"
            className={`btn btn-sm${view === 'directed' ? ' is-on' : ''}`}
            onClick={() => setView('directed')}
          >
            directed
          </button>
        </div>
      </Toolbar>

      {users.length > 0 && (
        <div className="sim-chips">
          {users.map((u) => (
            <span key={u.id} className="sim-chip" title={label(u)}>
              {u.profile_pic ? (
                <img className="sc-avatar" src={u.profile_pic} alt="" />
              ) : (
                <span className="sc-avatar sc-avatar-fallback">
                  {label(u).charAt(0).toUpperCase()}
                </span>
              )}
              <span className="sim-chip-name">{label(u)}</span>
              <button
                type="button"
                className="sim-chip-x"
                onClick={() => removeUser(u.id)}
                aria-label={`remove ${label(u)}`}
              >
                ×
              </button>
            </span>
          ))}
          {users.length >= MAX_USERS && (
            <span className="ml-caption">cap of {MAX_USERS} users reached</span>
          )}
        </div>
      )}

      {venue && (
        <div className="ml-caption sim-venue-caveat">
          pairwise Ps are venue-independent under the current model — the venue adds per-person
          context
        </div>
      )}

      {!enabled ? (
        <Empty>Add at least two users to simulate a room.</Empty>
      ) : error ? (
        <ErrorNote error={error} />
      ) : isLoading || !data ? (
        <div className="ml-loading">
          <span className="spinner" /> scoring {users.length} users…
        </div>
      ) : (
        <div className="section-body sim-body">
          <div className="sim-stats">
            <StatTile
              label="Expected new mutual matches"
              value={data.expected_new_mutual_matches.toFixed(2)}
              hint={`Σ p_mutual over ${data.pairs.filter((p) => !p.already_mutual).length} not-already-mutual pairs`}
            />
            <StatTile
              label="Expected new follows"
              value={data.expected_new_follows.toFixed(2)}
              hint="Σ directed p over missing edges"
            />
            <StatTile
              label="Existing edges"
              value={data.existing_edges}
              hint={isFetching ? 'refreshing…' : 'follow edges already present'}
            />
          </div>

          <HeatmapGrid
            users={data.users}
            matrix={data.matrix}
            view={view}
            onPick={(i, j) => {
              const a = data.users[i];
              const b = data.users[j];
              if (a && b) useMlStore.getState().setPair(a, b);
            }}
          />

          {venue &&
            (data.venue ? (
              <div className="sim-venue-block">
                <h4 className="sim-venue-title">
                  Affinity to {data.venue.name || data.venue.place_id}
                  {!data.venue.in_recsys_model && (
                    <span className="sc-badge tone-muted"> venue not in recsys model</span>
                  )}
                </h4>
                <div className="sim-venue-cards">
                  {data.venue.per_user.map((pu) => {
                    const u = data.users.find((x) => x.id === pu.user_id);
                    return (
                      <div key={pu.user_id} className="sim-venue-card">
                        <div className="sim-venue-card-head">
                          <span className="sim-venue-card-name">
                            {u ? label(u) : `#${pu.user_id}`}
                          </span>
                          {!pu.in_model && (
                            <span
                              className="sc-badge tone-muted"
                              title="user not in the fitted recsys model — cold-start score from popularity, social ties, distance"
                            >
                              cold start
                            </span>
                          )}
                          {pu.uncertain === true && <UncertainBadge />}
                        </div>
                        {pu.score !== null ? (
                          <div className="sim-venue-score" title={String(pu.score)}>
                            score {pu.score.toFixed(3)}
                            {' ± '}
                            {pu.score_std !== null ? (
                              pu.score_std.toFixed(3)
                            ) : (
                              <span className="sc-dim" title="Laplace covariance unavailable">
                                —
                              </span>
                            )}
                          </div>
                        ) : (
                          <div className="ml-caption">
                            recsys could not score this venue for this user
                          </div>
                        )}
                        {pu.distance_from_centroid_m !== null && (
                          <div className="ml-caption">
                            {(pu.distance_from_centroid_m / 1000).toFixed(1)} km from centroid
                          </div>
                        )}
                        {pu.reasons.length > 0 && (
                          <div className="ml-caption sim-venue-reasons">
                            {pu.reasons.join(' · ')}
                          </div>
                        )}
                      </div>
                    );
                  })}
                </div>
              </div>
            ) : (
              <div className="ml-caption">recsys could not score this venue for these users.</div>
            ))}
        </div>
      )}
    </div>
  );
}
