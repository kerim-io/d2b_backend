// One direction of the pair posterior: where the prior mean comes from
// (component contributions), how behavioral evidence moved it, and the
// resulting P(A > tau). Every number verbatim from GET /admin/api/ml/pair.

import type { MlDirectedStory } from '../../api/types';
import { Badge, Mono, fmtWhen } from '../_cells/cells';
import { MuSd, ProbCell, SignedBar, UncertainBadge, fmtP } from '../ml-shared/prob';

const COMPONENT_LABELS: Record<string, string> = {
  taste: 'taste w·x',
  graph: 'graph',
  kappa: 'κ traits',
  magnetism: 'magnetism',
  idea: 'idea boost',
};

export function PosteriorDetail({
  title,
  story,
  tau,
  scaleMax,
  encounterActive,
  encounterCaveat,
}: {
  title: string;
  story: MlDirectedStory;
  tau: number;
  scaleMax: number;
  encounterActive: boolean;
  encounterCaveat: string;
}) {
  const { prior, evidence, connect } = story;

  return (
    <div className="pair-direction">
      <h4 className="pair-direction-title">{title}</h4>

      <div className="pair-posterior-line">
        <MuSd mu={story.mu} sd={story.sd} />
        <span className="pair-p" title={story.p.toFixed(4)}>
          P(A &gt; τ={tau}) = <b>{fmtP(story.p)}</b>
        </span>
        {story.uncertain && <UncertainBadge />}
      </div>

      <div className="pair-prior">
        <div className="ml-caption">where μ₀ = {prior.mu0.toFixed(2)} comes from</div>
        <SignedBar
          label="intercept b"
          value={prior.intercept_b}
          max={scaleMax}
          hint={`intercept in force: ${prior.intercept_b.toFixed(4)}`}
        />
        {prior.components.map((c) =>
          c.name === 'idea' && c.value === 0 ? null : (
            <SignedBar
              key={c.name}
              label={COMPONENT_LABELS[c.name] ?? c.name}
              value={c.contribution}
              max={scaleMax}
              hint={
                c.name === 'idea' && story.idea_reason
                  ? story.idea_reason
                  : `w=${c.weight.toFixed(3)} × x=${c.value.toFixed(3)}`
              }
            />
          ),
        )}
        <div className="ml-caption pair-prior-footer">
          var₀ = {prior.var0.toFixed(2)} (σ₀ {prior.sd0.toFixed(2)}) · magnetism widening +
          {prior.magnetism_variance_widening.toFixed(2)}
        </div>
        {story.idea_reason && (
          <div className="ml-caption pair-idea-reason" title={story.idea_reason}>
            idea: {story.idea_reason}
          </div>
        )}
      </div>

      <div className="pair-evidence">
        {evidence.n_events === 0 ? (
          <div className="ml-caption pair-evidence-empty">
            No behavioral evidence in this direction — the posterior equals the prior.
          </div>
        ) : (
          <>
            <div className="ml-caption">
              {evidence.n_events} event{evidence.n_events === 1 ? '' : 's'} · precision{' '}
              {evidence.prior_precision.toFixed(2)} → {evidence.posterior_precision.toFixed(2)}
            </div>
            <div className="ml-table-scroll">
              <table className="ml-table">
                <thead>
                  <tr>
                    <th>type</th>
                    <th>n</th>
                    <th>y ± σ</th>
                    <th>Σd</th>
                    <th title="d·y/σ² summed — pull on the posterior mean numerator">shift</th>
                    <th title="d/σ² summed — precision added">prec</th>
                  </tr>
                </thead>
                <tbody>
                  {evidence.by_type.map((t) => (
                    <tr key={t.event_type}>
                      <td>
                        <Badge tone={t.y < 0 ? 'danger' : 'info'}>{t.event_type}</Badge>
                      </td>
                      <td>{t.count}</td>
                      <td>
                        {t.y.toFixed(2)} ± {t.sigma.toFixed(2)}
                      </td>
                      <td>{t.total_decay.toFixed(2)}</td>
                      <td className={t.mean_shift < 0 ? 'pair-neg' : 'pair-pos'}>
                        {t.mean_shift >= 0 ? '+' : ''}
                        {t.mean_shift.toFixed(2)}
                      </td>
                      <td>{t.precision_added.toFixed(2)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            {evidence.events.length > 0 && (
              <details className="pair-events">
                <summary className="ml-caption">
                  per-event rows ({evidence.events.length}
                  {evidence.events_truncated ? ', truncated' : ''})
                </summary>
                <ul className="pair-event-list">
                  {evidence.events.map((e, i) => (
                    <li key={i} title={e.ts}>
                      <Mono value={e.event_type} /> {fmtWhen(e.ts)} · d={e.decay.toFixed(2)} (
                      {e.age_days.toFixed(0)}d) · y {e.y.toFixed(2)} ± {e.sigma.toFixed(2)}
                    </li>
                  ))}
                </ul>
              </details>
            )}
          </>
        )}
      </div>

      <div className="pair-connect">
        <div className="ml-caption pair-connect-title">connect decomposition (encounter model)</div>
        {connect === null ? (
          <div className="ml-caption pair-connect-empty">
            {encounterActive
              ? 'off-candidate pair (no shared venue mass, tie, or co-presence) — no connect estimate.'
              : 'encounter model not fitted — no connect estimate.'}
          </div>
        ) : (
          <>
            <div className="pair-connect-row">
              <span className="pair-headline-label" title={encounterCaveat}>
                P(meet)
              </span>
              <ProbCell p={connect.p_meet} />
            </div>
            <div className="pair-connect-row">
              <span className="pair-headline-label">P(follow | meet)</span>
              <ProbCell p={connect.p_follow_given_meet} />
            </div>
            <div className="pair-connect-row">
              <span className="pair-headline-label">P(remote follow)</span>
              <ProbCell p={connect.p_remote} />
            </div>
            <div className="pair-connect-row">
              <span className="pair-headline-label">P(connect, directed)</span>
              <ProbCell p={connect.p_connect_directed} bold />
            </div>
            <div className="ml-caption">
              meet channel {fmtP(connect.p_meet)} × {fmtP(connect.p_follow_given_meet)} ∪ remote{' '}
              {fmtP(connect.p_remote)} · mutual ≥ {fmtP(connect.p_connect_mutual_lower_bound)}
            </div>
            {connect.already_connected && (
              <div>
                <Badge tone="live">already connected</Badge>
              </div>
            )}
            <div className="ml-caption pair-connect-caveat" title={encounterCaveat}>
              {encounterCaveat}
            </div>
          </>
        )}
      </div>
    </div>
  );
}
