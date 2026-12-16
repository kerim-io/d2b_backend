// ============================================================================
// FROZEN CONTRACT — widget registry (doctrine principle 1).
// One lazy-loaded entry per widget; each widget folder default-exports its
// component from index.tsx. Workstreams only touch their own import line.
// ============================================================================

import type { ComponentType, LazyExoticComponent } from 'react';
import { lazy } from 'react';

export type WidgetType =
  | 'dashboard.stats'
  | 'users.table'
  | 'map.live'
  | 'follows.table'
  | 'checkins.table'
  | 'bounces.table'
  | 'places.table'
  | 'featured.manager'
  | 'ml.status'
  | 'ml.connections'
  | 'ml.pair'
  | 'ml.venue'
  | 'ml.simulator';

export interface WidgetDef {
  title: string;
  component: LazyExoticComponent<ComponentType>;
  dataRequirements: {
    /** Top-level query-key roots this widget reads (informational/prefetch). */
    queries: string[];
    /** Whether the widget subscribes to the realtime store. */
    realtime: boolean;
  };
}

export const registry: Record<WidgetType, WidgetDef> = {
  'dashboard.stats': {
    title: 'Overview',
    component: lazy(() => import('../widgets/dashboard-stats')),
    dataRequirements: { queries: ['dashboard'], realtime: true },
  },
  'users.table': {
    title: 'Users',
    component: lazy(() => import('../widgets/users-table')),
    dataRequirements: { queries: ['users'], realtime: true },
  },
  'map.live': {
    title: 'Live Map',
    component: lazy(() => import('../widgets/live-map')),
    dataRequirements: { queries: ['config', 'users'], realtime: true },
  },
  'follows.table': {
    title: 'Follows',
    component: lazy(() => import('../widgets/follows')),
    dataRequirements: { queries: ['follows'], realtime: false },
  },
  'checkins.table': {
    title: 'Check-ins',
    component: lazy(() => import('../widgets/checkins')),
    dataRequirements: { queries: ['checkins'], realtime: false },
  },
  'bounces.table': {
    title: 'Bounces',
    component: lazy(() => import('../widgets/bounces')),
    dataRequirements: { queries: ['bounces'], realtime: false },
  },
  'places.table': {
    title: 'Places',
    component: lazy(() => import('../widgets/places')),
    dataRequirements: { queries: ['places'], realtime: false },
  },
  'featured.manager': {
    title: 'Featured',
    component: lazy(() => import('../widgets/featured')),
    dataRequirements: { queries: ['featured'], realtime: false },
  },
  'ml.status': {
    title: 'Model Status',
    component: lazy(() => import('../widgets/ml-status')),
    dataRequirements: { queries: ['ml'], realtime: false },
  },
  'ml.connections': {
    title: 'Likely Connections',
    component: lazy(() => import('../widgets/ml-connections')),
    dataRequirements: { queries: ['ml', 'users'], realtime: false },
  },
  'ml.pair': {
    title: 'Pair Inspector',
    component: lazy(() => import('../widgets/ml-pair')),
    dataRequirements: { queries: ['ml', 'users'], realtime: false },
  },
  'ml.venue': {
    title: 'Venue Forecast',
    component: lazy(() => import('../widgets/ml-venue')),
    dataRequirements: { queries: ['ml'], realtime: false },
  },
  'ml.simulator': {
    title: 'Venue Simulator',
    component: lazy(() => import('../widgets/ml-simulator')),
    dataRequirements: { queries: ['ml', 'users'], realtime: false },
  },
};
