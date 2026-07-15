import { useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import { keys } from '../../api/keys';
import { listPlaces } from '../../api/places';
import type { PlaceRow } from '../../api/types';
import { DataTable, Toolbar, type Column } from '../../lib/ui';
import { Mono, fmtWhen, ErrorNote } from '../_cells/cells';
import { useDebounced } from '../_cells/hooks';

export default function Widget() {
  const [page, setPage] = useState(1);
  const [searchText, setSearchText] = useState('');
  const search = useDebounced(searchText.trim(), 300);

  const { data, isLoading, error } = useQuery({
    queryKey: keys.places.list({ page, search: search || undefined }),
    queryFn: () => listPlaces(page, search || undefined),
  });

  const columns: Column<PlaceRow>[] = [
    { key: 'name', header: 'Name', render: (r) => r.name },
    { key: 'address', header: 'Address', render: (r) => r.address || <span className="sc-dim">—</span> },
    { key: 'place', header: 'Place ID', width: '180px', render: (r) => <Mono value={r.place_id} /> },
    { key: 'bounces', header: 'Bounces', width: '80px', align: 'right', render: (r) => r.bounce_count },
    { key: 'created', header: 'Created', width: '120px', render: (r) => fmtWhen(r.created_at) },
  ];

  return (
    <div className="section">
      <Toolbar>
        <input
          placeholder="Search places…"
          value={searchText}
          onChange={(e) => {
            setSearchText(e.target.value);
            setPage(1);
          }}
          style={{ width: 240 }}
        />
      </Toolbar>

      {error ? (
        <ErrorNote error={error} />
      ) : (
        <div className="section-body">
          <DataTable
            columns={columns}
            rows={data?.items ?? []}
            rowKey={(r) => r.id}
            loading={isLoading}
            emptyText="No places."
            page={data?.page}
            pages={data?.pages}
            total={data?.total}
            onPageChange={setPage}
          />
        </div>
      )}
    </div>
  );
}
