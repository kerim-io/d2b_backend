import { useQuery } from '@tanstack/react-query';
import { keys } from '../../api/keys';
import { getStats } from '../../api/dashboard';
import { StatTile } from '../../lib/ui';
import { useRealtime } from '../../stores/realtime';
import { ErrorNote } from '../_cells/cells';
import './dashboard-stats.css';

/** Leaf realtime subscriber: counts presences currently `live`. Isolated so
 *  only this tile re-renders on stream ticks, never the whole grid. */
function OnlineNowTile() {
  const count = useRealtime((s) => {
    let n = 0;
    for (const p of s.getPresence().values()) if (p.status === 'live') n++;
    return n;
  });
  return <StatTile label="Online now" value={count} tone="live" hint="live locations" />;
}

export default function Widget() {
  const { data, isLoading, error } = useQuery({
    queryKey: keys.dashboard.stats(),
    queryFn: getStats,
  });

  if (error) return <ErrorNote error={error} />;

  const n = (v: number | undefined) => (isLoading || v === undefined ? '—' : v.toLocaleString());

  return (
    <div className="dashboard-stats-grid">
      <StatTile label="Users" value={n(data?.users)} hint={`+${data?.recent_users ?? 0} this week`} />
      <StatTile label="Follows" value={n(data?.follows)} />
      <StatTile
        label="Bounces"
        value={n(data?.bounces)}
        hint={`${data?.active_bounces ?? 0} active`}
      />
      <StatTile
        label="Check-ins"
        value={n(data?.checkins)}
        hint={`${data?.active_checkins ?? 0} active`}
      />
      <StatTile label="Places" value={n(data?.places)} />
      <OnlineNowTile />
    </div>
  );
}
