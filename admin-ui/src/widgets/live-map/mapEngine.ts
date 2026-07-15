// ============================================================================
// Canvas engine (doctrine principle 2). A framework-free class that owns the
// Google Map imperatively. React never touches markers — it hands presence in
// via applyUsers() and reads nothing back. Marker DOM is built once per user
// (markerDom) and mutated in place on every subsequent update; pins are never
// rebuilt. All realtime churn happens here, outside the React reconciler.
// ============================================================================

import type { PresenceStatus } from '../../api/types';
import type { UserPresence } from '../../stores/realtime';
import { buildMarker, updateMarker, type MarkerEls } from './markerDom';

// Google's public demo map id — enables vector rendering + AdvancedMarkers
// without a cloud-configured style. Swap for a real mapId once one exists.
const MAP_ID = 'DEMO_MAP_ID';

// Default view (Miami Beach / Art Basel area) until the first data fit.
const DEFAULT_CENTER = { lat: 25.79, lng: -80.13 };
const DEFAULT_ZOOM = 12;
const FOCUS_ZOOM = 15;

const ALL_STATUSES: PresenceStatus[] = ['live', 'recent', 'stale'];

const Z_SELECTED = 1000;
const Z_BY_STATUS: Record<PresenceStatus, number> = { live: 30, recent: 20, stale: 10 };

function zIndexFor(status: PresenceStatus, selected: boolean): number {
  return selected ? Z_SELECTED : Z_BY_STATUS[status];
}

interface Entry {
  marker: google.maps.marker.AdvancedMarkerElement;
  els: MarkerEls;
  status: PresenceStatus;
}

export interface MapEngineOptions {
  onSelect: (id: number | null) => void;
}

export class MapEngine {
  private readonly map: google.maps.Map;
  private readonly maps: typeof google.maps;
  private readonly onSelect: (id: number | null) => void;
  private readonly entries = new Map<number, Entry>();
  private readonly mapListeners: google.maps.MapsEventListener[] = [];

  private statusFilter = new Set<PresenceStatus>(ALL_STATUSES);
  private selectedId: number | null = null;
  private fitDone = false;

  constructor(container: HTMLElement, maps: typeof google.maps, opts: MapEngineOptions) {
    this.maps = maps;
    this.onSelect = opts.onSelect;

    const mapOptions = {
      center: DEFAULT_CENTER,
      zoom: DEFAULT_ZOOM,
      mapId: MAP_ID,
      colorScheme: 'DARK', // Google-provided dark theme (works with AdvancedMarkers)
      disableDefaultUI: true,
      zoomControl: true,
      gestureHandling: 'greedy',
      clickableIcons: false,
      keyboardShortcuts: false,
    } as google.maps.MapOptions;

    this.map = new maps.Map(container, mapOptions);

    // Click on empty map clears selection (pin clicks stopPropagation).
    this.mapListeners.push(
      this.map.addListener('click', () => this.onSelect(null)),
    );
  }

  applyUsers(all: ReadonlyMap<number, UserPresence>, dirty: ReadonlySet<number> | null): void {
    if (dirty === null) {
      // Full reconcile — remove markers no longer present, upsert the rest.
      for (const id of [...this.entries.keys()]) {
        if (!all.has(id)) this.removeMarker(id);
      }
      for (const [id, p] of all) this.upsertMarker(id, p);
      this.maybeFit(all);
    } else {
      for (const id of dirty) {
        const p = all.get(id);
        if (!p) this.removeMarker(id);
        else this.upsertMarker(id, p);
      }
    }
  }

  private maybeFit(all: ReadonlyMap<number, UserPresence>): void {
    if (this.fitDone || all.size === 0) return;
    this.fitDone = true;
    if (all.size === 1) {
      const [only] = all.values();
      this.map.setCenter({ lat: only.lat, lng: only.lng });
      this.map.setZoom(FOCUS_ZOOM);
      return;
    }
    const bounds = new this.maps.LatLngBounds();
    for (const p of all.values()) bounds.extend({ lat: p.lat, lng: p.lng });
    this.map.fitBounds(bounds, 48);
  }

  private upsertMarker(id: number, p: UserPresence): void {
    const selected = id === this.selectedId;
    const visible = this.statusFilter.has(p.status);
    let entry = this.entries.get(id);

    if (entry) {
      entry.marker.position = { lat: p.lat, lng: p.lng };
      updateMarker(entry.els, p);
      entry.status = p.status;
    } else {
      const els = buildMarker(p);
      els.root.addEventListener('click', (e) => {
        e.stopPropagation();
        this.onSelect(id);
      });
      const marker = new this.maps.marker.AdvancedMarkerElement({
        map: visible ? this.map : null,
        position: { lat: p.lat, lng: p.lng },
        content: els.root,
      });
      entry = { marker, els, status: p.status };
      this.entries.set(id, entry);
    }

    entry.els.root.classList.toggle('is-selected', selected);
    entry.marker.zIndex = zIndexFor(p.status, selected);
    entry.marker.map = visible ? this.map : null;
  }

  private removeMarker(id: number): void {
    const entry = this.entries.get(id);
    if (!entry) return;
    entry.marker.map = null;
    this.entries.delete(id);
  }

  setSelected(id: number | null): void {
    if (this.selectedId === id) return;
    const prev = this.selectedId;
    this.selectedId = id;

    if (prev !== null) {
      const e = this.entries.get(prev);
      if (e) {
        e.els.root.classList.remove('is-selected');
        e.marker.zIndex = zIndexFor(e.status, false);
      }
    }
    if (id !== null) {
      const e = this.entries.get(id);
      if (e) {
        e.els.root.classList.add('is-selected');
        e.marker.zIndex = zIndexFor(e.status, true);
      }
    }
  }

  focusUser(id: number): void {
    const entry = this.entries.get(id);
    if (!entry) return;
    const pos = entry.marker.position;
    if (pos) this.map.panTo(pos);
    if ((this.map.getZoom() ?? 0) < FOCUS_ZOOM) this.map.setZoom(FOCUS_ZOOM);
  }

  setStatusFilter(statuses: Set<PresenceStatus>): void {
    this.statusFilter = new Set(statuses);
    for (const entry of this.entries.values()) {
      entry.marker.map = this.statusFilter.has(entry.status) ? this.map : null;
    }
  }

  resize(): void {
    // Vector maps auto-resize with their container; re-assert center so the
    // focal point does not drift when the panel width changes.
    const c = this.map.getCenter();
    if (c) this.map.setCenter(c);
  }

  dispose(): void {
    for (const entry of this.entries.values()) entry.marker.map = null;
    this.entries.clear();
    for (const l of this.mapListeners) l.remove();
    this.mapListeners.length = 0;
  }
}
