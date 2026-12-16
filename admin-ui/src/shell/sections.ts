// ============================================================================
// FROZEN CONTRACT — section → layout-slot composition (doctrine principle 1).
// Routes exist only at section granularity; overlays are never routes.
// ============================================================================

import type { WidgetType } from './registry';

export type SlotArea = 'full' | 'main' | 'side' | 'tiles';

export interface Slot {
  area: SlotArea;
  widget: WidgetType;
}

export interface Section {
  path: string; // relative to router basename /admin
  label: string;
  slots: Slot[];
}

export const sections: Record<string, Section> = {
  dashboard: { path: '/', label: 'Dashboard', slots: [{ area: 'tiles', widget: 'dashboard.stats' }] },
  users: { path: '/users', label: 'Users', slots: [{ area: 'full', widget: 'users.table' }] },
  map: { path: '/map', label: 'Live Map', slots: [{ area: 'full', widget: 'map.live' }] },
  follows: { path: '/follows', label: 'Follows', slots: [{ area: 'full', widget: 'follows.table' }] },
  checkins: { path: '/checkins', label: 'Check-ins', slots: [{ area: 'full', widget: 'checkins.table' }] },
  bounces: { path: '/bounces', label: 'Bounces', slots: [{ area: 'full', widget: 'bounces.table' }] },
  places: { path: '/places', label: 'Places', slots: [{ area: 'full', widget: 'places.table' }] },
  featured: { path: '/featured', label: 'Featured', slots: [{ area: 'full', widget: 'featured.manager' }] },
  ml: {
    path: '/ml',
    label: 'ML Console',
    slots: [
      // ml.status leads the main column rather than the 'tiles' area: a single
      // widget in .section-tiles collapses to one ~200px auto-fill track.
      { area: 'main', widget: 'ml.status' },
      { area: 'main', widget: 'ml.connections' },
      { area: 'main', widget: 'ml.venue' },
      { area: 'main', widget: 'ml.simulator' },
      { area: 'side', widget: 'ml.pair' },
    ],
  },
};
