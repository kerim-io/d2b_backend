import { useState } from 'react';
import { useQuery, useMutation, useQueryClient } from '@tanstack/react-query';
import { keys } from '../../api/keys';
import { googleSearch, createFeatured } from '../../api/featured';
import type { GooglePlaceResult } from '../../api/types';
import { useDebounced } from '../_cells/hooks';
import { ErrorNote } from '../_cells/cells';

export function AddVenuePanel({ existingPlaceIds }: { existingPlaceIds: Set<string> }) {
  const [text, setText] = useState('');
  const q = useDebounced(text.trim(), 300);

  const { data: results = [], isFetching, error } = useQuery({
    queryKey: keys.featured.placeSearch(q),
    queryFn: () => googleSearch(q),
    enabled: q.length >= 3,
  });

  return (
    <div className="add-venue">
      <input
        className="add-venue-search"
        placeholder="Search Google Places…"
        value={text}
        onChange={(e) => setText(e.target.value)}
      />

      {error && <ErrorNote error={error} />}
      {isFetching && <div className="sc-dim">Searching…</div>}
      {!isFetching && q.length >= 3 && results.length === 0 && (
        <div className="sc-dim">No results.</div>
      )}

      <div className="add-venue-results">
        {results.map((r) => (
          <AddVenueRow key={r.place_id} result={r} disabled={existingPlaceIds.has(r.place_id)} />
        ))}
      </div>
    </div>
  );
}

function AddVenueRow({ result, disabled }: { result: GooglePlaceResult; disabled: boolean }) {
  const qc = useQueryClient();
  const [city, setCity] = useState('');
  const [rank, setRank] = useState(0);

  const add = useMutation({
    mutationFn: () =>
      createFeatured({
        place_id: result.place_id,
        name: result.name,
        address: result.address,
        latitude: result.latitude,
        longitude: result.longitude,
        city: city.trim(),
        rank,
      }),
    onSettled: () => qc.invalidateQueries({ queryKey: keys.featured.lists() }),
    onSuccess: () => {
      setCity('');
      setRank(0);
    },
  });

  return (
    <div className="add-venue-row" data-disabled={disabled ? '1' : undefined}>
      <div className="add-venue-info">
        <div className="add-venue-name">{result.name}</div>
        <div className="add-venue-address">{result.address}</div>
      </div>
      {disabled ? (
        <span className="sc-badge tone-muted">featured</span>
      ) : (
        <div className="add-venue-controls">
          <input
            className="add-venue-city"
            placeholder="City"
            value={city}
            onChange={(e) => setCity(e.target.value)}
          />
          <input
            className="featured-rank"
            type="number"
            value={rank}
            onChange={(e) => setRank(Number(e.target.value))}
            aria-label="rank"
          />
          <button
            className="btn btn-primary btn-sm"
            disabled={!city.trim() || add.isPending}
            onClick={() => add.mutate()}
          >
            {add.isPending ? 'Adding…' : 'Add'}
          </button>
        </div>
      )}
      {add.error && <ErrorNote error={add.error} />}
    </div>
  );
}
