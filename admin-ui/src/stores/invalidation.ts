// ============================================================================
// Invalidation bridge (doctrine principle 4 — separated state domains).
//
// Subscribes to the realtime store's RAW event feed and maps each event to a
// set of TARGETED TanStack Query invalidations (never a keyless global
// invalidate). Invalidations are debounced per top-level key group (500ms) so a
// burst of events collapses into one refetch per affected list/detail.
//
// `location` events drive the realtime store ONLY — they never touch the query
// cache. main.tsx wires this up: `startInvalidationBridge(queryClient)` after
// the client is created (fe-shell owns main.tsx).
// ============================================================================

import type { QueryClient, QueryKey } from '@tanstack/react-query';
import { realtime } from './realtime';
import { keys } from '../api/keys';
import type { AdminWsEvent } from '../api/types';

const DEBOUNCE_MS = 500;

export function startInvalidationBridge(queryClient: QueryClient): () => void {
  // One pending timer per top-level key group (e.g. "users", "dashboard").
  const timers = new Map<string, ReturnType<typeof setTimeout>>();
  // Accumulated keys to invalidate per group, deduped by serialized key.
  const pending = new Map<string, Map<string, QueryKey>>();

  function schedule(key: QueryKey) {
    const group = String(key[0]);
    let groupKeys = pending.get(group);
    if (!groupKeys) {
      groupKeys = new Map();
      pending.set(group, groupKeys);
    }
    groupKeys.set(JSON.stringify(key), key);

    if (timers.has(group)) return;
    timers.set(
      group,
      setTimeout(() => {
        timers.delete(group);
        const flushKeys = pending.get(group);
        pending.delete(group);
        if (!flushKeys) return;
        for (const k of flushKeys.values()) {
          void queryClient.invalidateQueries({ queryKey: k });
        }
      }, DEBOUNCE_MS),
    );
  }

  function onEvent(ev: AdminWsEvent) {
    switch (ev.type) {
      case 'location':
        // Realtime store only — never invalidate the query cache.
        return;

      case 'checkin':
        schedule(keys.checkins.lists());
        schedule(keys.dashboard.stats());
        schedule(keys.users.detail(ev.data.user_id));
        return;

      case 'entity': {
        const { entity, id, user_ids } = ev.data;
        switch (entity) {
          case 'user':
            schedule(keys.users.lists());
            schedule(keys.users.detail(id));
            schedule(keys.dashboard.stats());
            return;
          case 'follow':
            schedule(keys.follows.lists());
            schedule(keys.dashboard.stats());
            for (const uid of user_ids ?? []) schedule(keys.users.detail(uid));
            return;
          case 'bounce':
            schedule(keys.bounces.lists());
            schedule(keys.bounces.detail(id));
            schedule(keys.dashboard.stats());
            return;
          case 'checkin':
            schedule(keys.checkins.lists());
            schedule(keys.dashboard.stats());
            return;
          case 'featured':
            schedule(keys.featured.lists());
            return;
        }
      }
    }
  }

  const unsubscribe = realtime.onRawEvent(onEvent);

  return () => {
    unsubscribe();
    for (const t of timers.values()) clearTimeout(t);
    timers.clear();
    pending.clear();
  };
}
