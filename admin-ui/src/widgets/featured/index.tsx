import { useQuery } from '@tanstack/react-query';
import { keys } from '../../api/keys';
import { listFeatured } from '../../api/featured';
import type { FeaturedRow } from '../../api/types';
import { ErrorNote } from '../_cells/cells';
import { FeaturedList } from './FeaturedList';
import { AddVenuePanel } from './AddVenuePanel';
import './featured.css';

export default function Widget() {
  const { data, isLoading, error } = useQuery({
    queryKey: keys.featured.list(),
    queryFn: listFeatured,
  });

  const rows: FeaturedRow[] = data ?? [];
  const existingPlaceIds = new Set(rows.map((r) => r.place.place_id));

  return (
    <div className="featured-grid">
      <section className="featured-panel">
        <h3 className="featured-panel-title">Current featured</h3>
        {error ? (
          <ErrorNote error={error} />
        ) : (
          <FeaturedList rows={rows} loading={isLoading} />
        )}
      </section>

      <section className="featured-panel">
        <h3 className="featured-panel-title">Add venue</h3>
        <AddVenuePanel existingPlaceIds={existingPlaceIds} />
      </section>
    </div>
  );
}
