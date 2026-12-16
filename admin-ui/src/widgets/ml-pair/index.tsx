// ml.pair — full posterior story for ANY two users: both directed
// probabilities, the mutual product, prior component breakdown and evidence
// pulls. Prefilled by connections rows / simulator cells via useMlStore.

import { useQuery } from '@tanstack/react-query';
import { keys } from '../../api/keys';
import { getPair } from '../../api/ml';
import type { UserSummary } from '../../api/types';
import { Badge, ErrorNote } from '../_cells/cells';
import { UserCombobox } from '../_cells/UserCombobox';
import { Empty, ProbCell, fmtP } from '../ml-shared/prob';
import { useMlStore } from '../ml-shared/store';
import { PosteriorDetail } from './PosteriorDetail';
import '../ml-shared/ml-shared.css';
import './ml-pair.css';

function label(u: UserSummary | null): string {
  if (!u) return '?';
  return u.nickname || u.name || u.email || `#${u.id}`;
}

export default function Widget() {
  const pairI = useMlStore((s) => s.pairI);
  const pairJ = useMlStore((s) => s.pairJ);
  const setPairI = useMlStore((s) => s.setPairI);
  const setPairJ = useMlStore((s) => s.setPairJ);
  const swap = useMlStore((s) => s.swap);

  const enabled = pairI !== null && pairJ !== null && pairI.id !== pairJ.id;

  const { data, isLoading, error } = useQuery({
    queryKey: enabled ? keys.ml.pair(pairI!.id, pairJ!.id) : ['ml', 'pair', 'none'],
    queryFn: () => getPair(pairI!.id, pairJ!.id),
    enabled,
  });

  // Shared scale for the SignedBars across both directions.
  const scaleMax = data
    ? Math.max(
        0.5,
        Math.abs(data.a_to_b.prior.intercept_b),
        Math.abs(data.b_to_a.prior.intercept_b),
        ...data.a_to_b.prior.components.map((c) => Math.abs(c.contribution)),
        ...data.b_to_a.prior.components.map((c) => Math.abs(c.contribution)),
      )
    : 0.5;

  const aName = data ? label(data.user_a) : label(pairI);
  const bName = data ? label(data.user_b) : label(pairJ);

  return (
    <div className="ml-pair">
      <div className="ml-pair-header">
        <UserCombobox placeholder="User A…" value={pairI} onChange={setPairI} />
        <button
          type="button"
          className="btn btn-ghost btn-sm"
          onClick={swap}
          title="swap directions"
          aria-label="swap directions"
        >
          ⇄
        </button>
        <UserCombobox placeholder="User B…" value={pairJ} onChange={setPairJ} />
      </div>

      {!pairI || !pairJ ? (
        <Empty>
          Pick two users — or click a row in Likely Connections / a cell in the Simulator.
        </Empty>
      ) : pairI.id === pairJ.id ? (
        <div className="ml-caption pair-same-note">pick two different users</div>
      ) : error ? (
        <ErrorNote error={error} />
      ) : isLoading || !data ? (
        <div className="ml-loading">
          <span className="spinner" /> scoring pair…
        </div>
      ) : (
        <div className="ml-pair-body">
          <div className="pair-headline">
            <div className="pair-headline-row">
              <span className="pair-headline-label">
                P({aName}→{bName})
              </span>
              <ProbCell p={data.a_to_b.p} uncertain={data.a_to_b.uncertain} />
            </div>
            <div className="pair-headline-row">
              <span className="pair-headline-label">
                P({bName}→{aName})
              </span>
              <ProbCell p={data.b_to_a.p} uncertain={data.b_to_a.uncertain} />
            </div>
            <div className="pair-headline-row">
              <span className="pair-headline-label">P(mutual)</span>
              <ProbCell p={data.p_mutual} bold />
            </div>
            <div className="ml-caption">
              = {fmtP(data.a_to_b.p)} × {fmtP(data.b_to_a.p)}, independence approx.
            </div>
            <div className="pair-badges">
              {data.a_follows_b && data.b_follows_a ? (
                <Badge tone="live">already mutual</Badge>
              ) : data.a_follows_b ? (
                <Badge tone="info">{aName} follows</Badge>
              ) : data.b_follows_a ? (
                <Badge tone="info">{bName} follows</Badge>
              ) : null}
              <Badge tone={data.calibrated ? 'live' : 'warn'}>
                {data.calibrated ? 'EM calibrated' : 'default evidence table'}
              </Badge>
              <span className="ml-caption">crossed paths {data.copresence_count}×</span>
            </div>
            {data.reasons.length > 0 && (
              <div className="pair-reasons">
                {data.reasons.map((r, i) => (
                  <span key={i} className="reason-chip" title={r}>
                    {r}
                  </span>
                ))}
              </div>
            )}
          </div>

          <PosteriorDetail
            title={`A(${aName} → ${bName})`}
            story={data.a_to_b}
            tau={data.tau}
            scaleMax={scaleMax}
            encounterActive={data.encounter_model_active}
            encounterCaveat={data.encounter_caveat}
          />
          <PosteriorDetail
            title={`A(${bName} → ${aName})`}
            story={data.b_to_a}
            tau={data.tau}
            scaleMax={scaleMax}
            encounterActive={data.encounter_model_active}
            encounterCaveat={data.encounter_caveat}
          />
        </div>
      )}
    </div>
  );
}
