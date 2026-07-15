import { useState } from 'react';
import { useMutation, useQueryClient } from '@tanstack/react-query';
import { keys } from '../../api/keys';
import { updateFeatured, deleteFeatured } from '../../api/featured';
import type { FeaturedRow } from '../../api/types';
import { ConfirmButton } from '../../lib/ui';
import { Mono, ErrorNote } from '../_cells/cells';

export function FeaturedList({ rows, loading }: { rows: FeaturedRow[]; loading: boolean }) {
  if (loading && rows.length === 0) return <div className="sc-dim">Loading…</div>;
  if (rows.length === 0) return <div className="sc-dim">No featured venues yet.</div>;

  const byCity = new Map<string, FeaturedRow[]>();
  for (const row of rows) {
    const list = byCity.get(row.city) ?? [];
    list.push(row);
    byCity.set(row.city, list);
  }
  const cities = [...byCity.keys()].sort((a, b) => a.localeCompare(b));

  return (
    <div className="featured-cities">
      {cities.map((city) => {
        const cityRows = byCity.get(city)!.slice().sort((a, b) => a.rank - b.rank);
        return (
          <div key={city} className="featured-city">
            <div className="featured-city-name">{city}</div>
            <div className="featured-rows">
              {cityRows.map((row) => (
                <FeaturedItem key={`${row.id}:${row.rank}:${row.is_active}`} row={row} />
              ))}
            </div>
          </div>
        );
      })}
    </div>
  );
}

function FeaturedItem({ row }: { row: FeaturedRow }) {
  const qc = useQueryClient();
  const [rank, setRank] = useState(row.rank);

  const invalidate = () => qc.invalidateQueries({ queryKey: keys.featured.lists() });

  const patch = useMutation({
    mutationFn: (body: { rank?: number; is_active?: boolean }) => updateFeatured(row.id, body),
    onSettled: invalidate,
  });

  const remove = useMutation({
    mutationFn: () => deleteFeatured(row.id),
    onSettled: invalidate,
  });

  return (
    <div className="featured-item">
      <input
        className="featured-rank"
        type="number"
        value={rank}
        onChange={(e) => setRank(Number(e.target.value))}
        onBlur={() => {
          if (rank !== row.rank && !Number.isNaN(rank)) patch.mutate({ rank });
        }}
        aria-label="rank"
      />
      <div className="featured-item-main">
        <div className="featured-item-name">{row.place.name}</div>
        <Mono value={row.place.place_id} />
      </div>
      <label className="featured-active">
        <input
          type="checkbox"
          checked={row.is_active}
          disabled={patch.isPending}
          onChange={(e) => patch.mutate({ is_active: e.target.checked })}
        />
        active
      </label>
      <ConfirmButton
        label="Remove"
        className="btn btn-danger btn-sm"
        disabled={remove.isPending}
        onConfirm={() => remove.mutate()}
      />
      {(patch.error || remove.error) && <ErrorNote error={patch.error ?? remove.error} />}
    </div>
  );
}
