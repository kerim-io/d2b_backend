// Venue picker over GET /admin/api/ml/venues/search — the honest universe:
// only venues the local Place table (and hence the models) know about.
// Mirrors the UserCombobox UX and reuses its .cbx* styles from _cells.

import { useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import { keys } from '../../api/keys';
import { searchMlVenues } from '../../api/ml';
import type { MlVenueSearchResult } from '../../api/types';
import { useDebounced } from '../_cells/hooks';
import '../_cells/cells.css';
import './ml-shared.css';

interface Props {
  placeholder: string;
  value: MlVenueSearchResult | null;
  onChange: (venue: MlVenueSearchResult | null) => void;
}

export function VenueCombobox({ placeholder, value, onChange }: Props) {
  const [text, setText] = useState('');
  const [open, setOpen] = useState(false);
  const q = useDebounced(text.trim(), 250);

  const { data: results = [], isFetching } = useQuery({
    queryKey: keys.ml.venueSearch(q),
    queryFn: () => searchMlVenues(q),
    enabled: open && q.length >= 2,
  });

  if (value) {
    const label = value.name || value.place_id;
    return (
      <div className="cbx-chosen cbx-venue" title={value.place_id}>
        <span className="cbx-chosen-name">{label}</span>
        <button type="button" className="btn btn-ghost btn-sm" onClick={() => onChange(null)}>
          ×
        </button>
      </div>
    );
  }

  return (
    <div className="cbx cbx-venue">
      <input
        className="cbx-input"
        placeholder={placeholder}
        value={text}
        onChange={(e) => {
          setText(e.target.value);
          setOpen(true);
        }}
        onFocus={() => setOpen(true)}
        onBlur={() => setTimeout(() => setOpen(false), 150)}
      />
      {open && q.length >= 2 && (
        <div className="cbx-menu">
          {isFetching && <div className="cbx-note">searching…</div>}
          {!isFetching && results.length === 0 && <div className="cbx-note">no venues match</div>}
          {results.map((v) => (
            <button
              type="button"
              key={v.place_id}
              className="cbx-option"
              title={v.place_id}
              onMouseDown={(e) => {
                e.preventDefault();
                onChange(v);
                setText('');
                setOpen(false);
              }}
            >
              <span className="cbx-option-name">
                {v.name || v.place_id}
                {v.address && <span className="cbx-option-sub"> {v.address}</span>}
              </span>
              {v.upcoming_bounce_count > 0 && (
                <span className="sc-badge tone-live">{v.upcoming_bounce_count} upcoming</span>
              )}
              {!v.in_recsys_model && (
                <span className="sc-badge tone-muted" title="venue not in the fitted recsys model">
                  unmodeled
                </span>
              )}
            </button>
          ))}
        </div>
      )}
    </div>
  );
}
