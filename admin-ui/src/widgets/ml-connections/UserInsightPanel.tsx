// Collapsible "Model's view of {user}" panel: magnetism posterior, LLM traits,
// idea pairs, location modes (GMM), and top recsys suggestions with Laplace
// score_std. All values verbatim from /admin/api/ml/users/{id}/insights.

import { useQuery } from '@tanstack/react-query';
import { keys } from '../../api/keys';
import { getUserInsights } from '../../api/ml';
import type { UserSummary } from '../../api/types';
import { Badge, ErrorNote, Mono, UserCell } from '../_cells/cells';
import { UncertainBadge } from '../ml-shared/prob';
import '../ml-shared/ml-shared.css';
import './ml-connections.css';

function label(u: UserSummary): string {
  return u.nickname || u.name || u.email || `#${u.id}`;
}

const NUMERIC_TRAITS = ['nocturnality', 'exploration', 'initiator'] as const;

export function UserInsightPanel({ user }: { user: UserSummary }) {
  const { data, isLoading, error } = useQuery({
    queryKey: keys.ml.insights(user.id),
    queryFn: () => getUserInsights(user.id),
    staleTime: 60_000,
  });

  return (
    <details className="ml-card ml-insight">
      <summary>Model&rsquo;s view of {label(user)}</summary>

      {isLoading && (
        <div className="ml-loading">
          <span className="spinner" /> loading insights…
        </div>
      )}
      {error != null && <ErrorNote error={error} />}

      {data && (
        <div className="ml-insight-body">
          <div className="ml-insight-block">
            <h4>Matching model</h4>
            {!data.matching.in_model && (
              <p className="ml-caption">not in the fitted matching model</p>
            )}
            <div className="ml-kv">
              <span>
                magnetism{' '}
                {data.matching.magnetism ? (
                  <b title={`variance ${data.matching.magnetism.variance}`}>
                    z {data.matching.magnetism.z.toFixed(2)} ±{' '}
                    {Math.sqrt(data.matching.magnetism.variance).toFixed(2)}
                  </b>
                ) : (
                  <b>no co-presence exposures — unknown</b>
                )}
              </span>
              <span>
                following <b>{data.matching.following_count}</b> · followers{' '}
                <b>{data.matching.followers_count}</b>
              </span>
              <span>
                evidence pairs <b>{data.matching.evidence_pairs}</b>
              </span>
              <span>
                co-presence partners <b>{data.matching.copresence_partners}</b>
              </span>
            </div>

            {data.matching.traits ? (
              <div className="ml-kv">
                {Array.isArray(data.matching.traits.scene_tags) &&
                  (data.matching.traits.scene_tags as unknown[]).map((t, i) => (
                    <span key={i} className="reason-chip">
                      {String(t)}
                    </span>
                  ))}
                {NUMERIC_TRAITS.map((k) => {
                  const v = data.matching.traits?.[k];
                  return typeof v === 'number' ? (
                    <span key={k}>
                      {k} <b>{v.toFixed(2)}</b>
                    </span>
                  ) : null;
                })}
              </div>
            ) : (
              <p className="ml-caption">no agent profile — κ traits unavailable</p>
            )}

            {data.matching.follow_ideas.length > 0 && (
              <div className="ml-insight-ideas">
                {data.matching.follow_ideas.map((idea, i) => (
                  <div key={i} className="ml-insight-idea">
                    <Badge tone="info">follow idea</Badge>{' '}
                    {idea.user ? <UserCell user={idea.user} /> : <Mono value={`#${idea.user_id}`} />}{' '}
                    <span className="ml-caption">{idea.reason}</span>
                  </div>
                ))}
              </div>
            )}
            {data.matching.venue_ideas.length > 0 && (
              <div className="ml-insight-ideas">
                {data.matching.venue_ideas.map((idea, i) => (
                  <div key={i} className="ml-insight-idea">
                    <Badge tone="info">venue idea</Badge> {idea.name || <Mono value={idea.place_id} />}{' '}
                    <span className="ml-caption">{idea.reason}</span>
                  </div>
                ))}
              </div>
            )}
          </div>

          <div className="ml-insight-block">
            <h4>Location model</h4>
            {data.recsys.location_modes.length > 0 ? (
              <div className="ml-table-scroll">
                <table className="ml-table">
                  <thead>
                    <tr>
                      <th>mode</th>
                      <th>lat</th>
                      <th>lng</th>
                      <th>share</th>
                      <th>σ (m)</th>
                    </tr>
                  </thead>
                  <tbody>
                    {data.recsys.location_modes.map((mode, i) => (
                      <tr key={i}>
                        <td>{i + 1}</td>
                        <td>{mode.lat.toFixed(5)}</td>
                        <td>{mode.lng.toFixed(5)}</td>
                        <td>{(mode.share * 100).toFixed(0)}%</td>
                        <td>{Math.round(mode.sigma_m)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            ) : (
              <p className="ml-caption">
                no fitted GMM — falls back to weighted-mean centroid
                {data.recsys.centroid
                  ? ` (${data.recsys.centroid.lat.toFixed(5)}, ${data.recsys.centroid.lng.toFixed(5)})`
                  : ' (no centroid either)'}
              </p>
            )}
            <div className="ml-kv">
              <span>
                venues interacted <b>{data.recsys.venues_interacted}</b>
              </span>
              <span>
                ties <b>{data.recsys.tie_count}</b>
              </span>
              {!data.recsys.in_model && <span>not in the fitted recsys model</span>}
            </div>
          </div>

          <div className="ml-insight-block">
            <h4>Top venue suggestions (recsys)</h4>
            {data.recsys.suggestions.length > 0 ? (
              <div className="ml-table-scroll">
                <table className="ml-table">
                  <thead>
                    <tr>
                      <th>venue</th>
                      <th>distance</th>
                      <th>score ± σ</th>
                      <th />
                      <th>reasons</th>
                    </tr>
                  </thead>
                  <tbody>
                    {data.recsys.suggestions.map((s) => (
                      <tr key={s.place_id}>
                        <td title={s.address ?? s.place_id}>{s.name || s.place_id}</td>
                        <td>
                          {s.distance_m !== null ? (
                            `${(s.distance_m / 1000).toFixed(1)} km`
                          ) : (
                            <span className="sc-dim">—</span>
                          )}
                        </td>
                        <td title={String(s.score)}>
                          {s.score.toFixed(3)}
                          {' ± '}
                          {s.score_std !== null ? (
                            s.score_std.toFixed(3)
                          ) : (
                            <span className="sc-dim" title="Laplace covariance unavailable">
                              —
                            </span>
                          )}
                        </td>
                        <td>{s.uncertain && <UncertainBadge />}</td>
                        <td>
                          <span className="ml-caption">{s.reasons.join(' · ')}</span>
                          {s.friend_count > 0 && (
                            <span className="ml-caption"> · {s.friend_count} friends</span>
                          )}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            ) : (
              <p className="ml-caption">recsys has no candidates for this user</p>
            )}
          </div>
        </div>
      )}
    </details>
  );
}
