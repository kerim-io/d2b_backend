// ml.status — everything the fitted models currently know about themselves:
// matching prior/calibration state, EM evidence table, recsys ranker weights,
// eval metrics, forecast constants. All values verbatim from /admin/api/ml/status.

import { useQuery } from '@tanstack/react-query';
import { keys } from '../../api/keys';
import { getMlStatus } from '../../api/ml';
import type { MlWeightSet } from '../../api/types';
import { StatTile } from '../../lib/ui';
import { Badge, ErrorNote, Mono, fmtWhen } from '../_cells/cells';
import '../ml-shared/ml-shared.css';
import './ml-status.css';

function weightTuple(w: MlWeightSet): string {
  return `(${w.taste.toFixed(2)}, ${w.graph.toFixed(2)}, ${w.kappa.toFixed(2)}, ${w.magnetism.toFixed(2)})`;
}

/** Base rates (ρ, ρ_remote) can be tiny — switch to exponent below 0.001. */
function fmtRate(v: number): string {
  if (v === 0) return '0';
  return v >= 0.001 ? v.toFixed(3) : v.toExponential(1);
}

export default function Widget() {
  const { data, isLoading, error } = useQuery({
    queryKey: keys.ml.status(),
    queryFn: getMlStatus,
    staleTime: 30_000,
    refetchInterval: 60_000, // models rebuild on a TTL; ages must tick
  });

  if (error) return <ErrorNote error={error} />;

  const m = data?.matching;
  const r = data?.recsys;
  const fc = data?.forecast_constants;
  const enc = data?.encounter;
  const prop = data?.propensity;
  const dash = '—';

  return (
    <div className="ml-status">
      <div className="ml-status-grid">
        <StatTile
          label="Matching model"
          value={isLoading || !m ? dash : m.counts.evidenced_pairs.toLocaleString()}
          hint={
            m
              ? `evidenced pairs · built ${fmtWhen(m.built_at)} · TTL ${m.ttl_seconds}s`
              : 'loading'
          }
        />
        <StatTile
          label="EM calibration"
          value={isLoading || !m ? dash : m.calibration.active ? 'active' : 'fallback'}
          tone={m ? (m.calibration.active ? 'live' : 'warn') : 'default'}
          hint={
            m
              ? `b ${m.intercept.default.toFixed(3)}${
                  m.intercept.learned !== null ? ` → ${m.intercept.learned.toFixed(3)}` : ''
                } (${m.intercept.active})`
              : undefined
          }
        />
        <StatTile
          label="Prior weights"
          value={isLoading || !m ? dash : m.weights.active}
          tone={m ? (m.weights.active === 'learned' ? 'live' : 'warn') : 'default'}
          hint={
            m
              ? `${m.weights.active === 'learned' && m.weights.learned ? weightTuple(m.weights.learned) : weightTuple(m.weights.default)} (w_t, w_g, w_κ, w_m)`
              : undefined
          }
        />
        <StatTile
          label="Recsys"
          value={isLoading || !r ? dash : `${r.counts.users}×${r.counts.venues}`}
          hint={
            r
              ? `${r.counts.interactions.toLocaleString()} interactions · built ${fmtWhen(r.built_at)}`
              : undefined
          }
        />
        <StatTile
          label="Ranker"
          value={
            isLoading || !r
              ? dash
              : r.ranker.learned
                ? r.ranker.moe
                  ? `MoE ×${r.ranker.moe.experts}`
                  : 'logistic'
                : 'defaults'
          }
          tone={r ? (r.ranker.learned ? 'default' : 'warn') : 'default'}
          hint={
            r
              ? `Laplace ${(r.ranker.moe ? r.ranker.moe.laplace : r.ranker.laplace) ? 'on' : 'off'} · MF ${r.mf.factors}f · graph ${r.graph.ppr_nodes ?? '—'} nodes`
              : undefined
          }
        />
        <StatTile
          label="Recsys eval"
          value={isLoading || !r ? dash : r.metrics ? r.metrics.recall_at_10.toFixed(3) : dash}
          hint={
            r
              ? r.metrics
                ? `recall@10 · baseline ${r.metrics.popularity_baseline_recall_at_10.toFixed(3)} · MRR ${r.metrics.mrr_at_50.toFixed(3)} · n=${r.metrics.test_cases}`
                : 'insufficient held-out data'
              : undefined
          }
        />
        <StatTile
          label="Forecast prior"
          value={isLoading || !fc ? dash : `Beta(${fc.beta_prior_a}, ${fc.beta_prior_b})`}
          hint={
            fc
              ? `declined ${fc.p_declined} · pending ×${fc.pending_shrink} · late decay ${fc.late_decay_minutes}m`
              : undefined
          }
        />
        <StatTile
          label="Encounter model"
          value={
            isLoading || !enc
              ? dash
              : enc.active && enc.auc_train !== null
                ? `AUC ${enc.auc_train.toFixed(3)}`
                : 'not fitted'
          }
          tone={enc ? (enc.active ? 'live' : 'warn') : 'default'}
          hint={
            enc
              ? `${
                  enc.active && enc.n_pos !== null && enc.n !== null
                    ? `${enc.n_pos.toLocaleString()}/${enc.n.toLocaleString()} positive pairs (train) · `
                    : ''
                }horizon ${enc.horizon_days}d · ρ ${fmtRate(enc.rho)} · ρ_remote ${fmtRate(enc.rho_remote)}`
              : undefined
          }
        />
        <StatTile
          label="Visit propensity"
          value={
            isLoading || !prop
              ? dash
              : prop.active && prop.global_prior
                ? `Γ(${prop.global_prior.alpha.toFixed(2)}, ${prop.global_prior.beta.toFixed(2)})`
                : 'not fitted'
          }
          tone={prop ? (prop.active ? 'live' : 'warn') : 'default'}
          hint={
            prop
              ? prop.active &&
                prop.global_prior &&
                prop.n_pairs !== null &&
                prop.n_venues_own_prior !== null &&
                prop.window_weeks !== null
                ? `prior mean α/β ${(prop.global_prior.alpha / prop.global_prior.beta).toFixed(2)} visits/wk · ${prop.n_pairs.toLocaleString()} (user,venue) pairs · ${prop.n_venues_own_prior.toLocaleString()} venues with own prior · ${prop.window_weeks}w window`
                : 'model not fitted — diagnostics unavailable'
              : undefined
          }
        />
      </div>

      {m && (
        <details className="ml-card">
          <summary>Evidence table (calibration state)</summary>
          <div className="ml-table-scroll">
            <table className="ml-table">
              <thead>
                <tr>
                  <th>event type</th>
                  <th>y₀ / σ₀ (hand-set)</th>
                  <th>y / σ (calibrated)</th>
                  <th>Δy</th>
                  <th>events</th>
                </tr>
              </thead>
              <tbody>
                {m.evidence_table.map((row) => (
                  <tr key={row.event_type}>
                    <td>
                      <Mono value={row.event_type} />
                    </td>
                    <td>
                      {row.default_y.toFixed(2)} / {row.default_sigma.toFixed(2)}
                    </td>
                    <td>
                      {m.calibration.active &&
                      row.learned_y !== null &&
                      row.learned_sigma !== null ? (
                        `${row.learned_y.toFixed(2)} / ${row.learned_sigma.toFixed(2)}`
                      ) : (
                        <span className="sc-dim">—</span>
                      )}
                    </td>
                    <td>
                      {m.calibration.active && row.learned_y !== null ? (
                        <span className={row.learned_y - row.default_y < 0 ? 'ml-neg' : 'ml-pos'}>
                          {row.learned_y - row.default_y >= 0 ? '+' : ''}
                          {(row.learned_y - row.default_y).toFixed(2)}
                        </span>
                      ) : (
                        <span className="sc-dim">—</span>
                      )}
                    </td>
                    <td>{row.event_count.toLocaleString()}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <div className="ml-kv">
            <span>
              weights default <b>{weightTuple(m.weights.default)}</b> · learned{' '}
              <b>{m.weights.learned ? weightTuple(m.weights.learned) : '—'}</b> (w_t, w_g, w_κ,
              w_m)
            </span>
            <span>
              τ = <b>{m.prior_constants.tau}</b>
            </span>
            <span>
              prior var = <b>{m.prior_constants.prior_var}</b>
            </span>
            <span>
              mag var scale = <b>{m.prior_constants.mag_var_scale}</b>
            </span>
            <span>
              decay <b>{m.prior_constants.decay_days}d</b>
            </span>
            <span>
              idea boost <b>{m.prior_constants.idea_boost}</b>
            </span>
            <span>
              uncertain σ &gt; <b>{m.prior_constants.uncertain_sd}</b>
            </span>
          </div>
          <div className="ml-kv">
            <span>
              users following <b>{m.counts.users_following.toLocaleString()}</b>
            </span>
            <span>
              follow edges <b>{m.counts.follow_edges.toLocaleString()}</b>
            </span>
            <span>
              users with traits <b>{m.counts.users_with_traits.toLocaleString()}</b>
            </span>
            <span>
              idea pairs <b>{m.counts.idea_pairs.toLocaleString()}</b>
            </span>
            <span>
              venue ideas <b>{m.counts.venue_ideas.toLocaleString()}</b>
            </span>
            <span>
              users with magnetism <b>{m.counts.users_with_magnetism.toLocaleString()}</b>
            </span>
            <span>
              co-presence users <b>{m.counts.copresence_users.toLocaleString()}</b>
            </span>
          </div>
        </details>
      )}

      {r && (
        <details className="ml-card">
          <summary>Recsys internals (ranker + signal weights)</summary>
          <div className="ml-table-scroll">
            <table className="ml-table">
              <thead>
                <tr>
                  <th>ranker feature</th>
                  <th>weight in force</th>
                  <th>source</th>
                </tr>
              </thead>
              <tbody>
                {r.ranker.feature_names.map((name) => {
                  const w = r.ranker.weights[name] as number | undefined;
                  return (
                    <tr key={name}>
                      <td>
                        <Mono value={name} />
                      </td>
                      <td>{w !== undefined ? w.toFixed(3) : <span className="sc-dim">—</span>}</td>
                      <td>
                        {r.ranker.learned ? (
                          <Badge tone="live">learned</Badge>
                        ) : (
                          <Badge tone="warn">default</Badge>
                        )}
                      </td>
                    </tr>
                  );
                })}
                <tr>
                  <td>
                    <Mono value="bias" />
                  </td>
                  <td>{r.ranker.bias.toFixed(3)}</td>
                  <td />
                </tr>
              </tbody>
            </table>
          </div>
          {r.ranker.moe && (
            <div className="ml-kv">
              <span>
                MoE experts <b>{r.ranker.moe.experts}</b>
              </span>
              <span>
                π <b>[{r.ranker.moe.pi.map((v) => v.toFixed(2)).join(', ')}]</b>
              </span>
              <span>
                Laplace <b>{r.ranker.moe.laplace ? 'on' : 'off'}</b>
              </span>
            </div>
          )}
          <div className="ml-kv">
            {r.signal_weights ? (
              <>
                <span>
                  signal weights{' '}
                  {r.signal_weights.learned ? (
                    <Badge tone="live">learned</Badge>
                  ) : (
                    <Badge tone="warn">default</Badge>
                  )}
                </span>
                {Object.entries(r.signal_weights.weights).map(([k, v]) => (
                  <span key={k}>
                    {k} <b>{v.toFixed(2)}</b>
                  </span>
                ))}
              </>
            ) : (
              <span>signal weights — not available on this model</span>
            )}
          </div>
          <div className="ml-kv">
            <span>
              location GMM fitted for{' '}
              <b>{r.counts.users_with_location_modes.toLocaleString()}</b> users
            </span>
            <span>
              centroid known for <b>{r.counts.users_with_centroid.toLocaleString()}</b>
            </span>
            <span>
              ties users <b>{r.counts.ties_users.toLocaleString()}</b>
            </span>
            <span>
              MF {r.mf.user_rows}×{r.mf.venue_rows} · <b>{r.mf.factors}</b> factors
            </span>
            <span>
              graph dim <b>{r.graph.dim}</b>
            </span>
            {r.metrics && r.metrics.mean_score_std !== null && (
              <span>
                mean score σ <b>{r.metrics.mean_score_std.toFixed(3)}</b>
              </span>
            )}
          </div>
        </details>
      )}
    </div>
  );
}
