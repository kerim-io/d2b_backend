// ============================================================================
// FROZEN CONTRACT — the external streaming store (doctrine principle 3).
//
// The PUBLIC API below (RealtimeStore, UserPresence, realtime, useRealtime,
// FAKE_MODE) is frozen; widgets build against it. The current implementation
// is a FAKE that seeds from GET /admin/api/users/locations and emits synthetic
// movement — the fe-map workstream replaces the internals with the real
// /ws/admin WebSocket client (rAF batching, backoff, aging sweep) behind the
// same API, then flips FAKE_MODE to false.
// ============================================================================

import { useSyncExternalStore, useRef } from 'react';
import type { PresenceStatus, UserLocationRow } from '../api/types';

export const FAKE_MODE = true;

export interface UserPresence {
  id: number;
  nickname: string | null;
  profilePic: string | null;
  lat: number;
  lng: number;
  status: PresenceStatus;
  lastSeen: number; // epoch ms
  venueName: string | null;
  placeId: string | null;
  source: 'location' | 'checkin';
}

export type ConnectionState = 'connecting' | 'open' | 'reconnecting' | 'closed';

/** dirty = ids changed this flush; null = full reset (re-read everything). */
export type RealtimeListener = (dirty: ReadonlySet<number> | null) => void;

export interface RealtimeStore {
  start(): void;
  stop(): void;
  subscribe(cb: RealtimeListener): () => void;
  /** Monotonic version counter — cheap, referentially stable snapshot key. */
  getSnapshot(): number;
  getPresence(): ReadonlyMap<number, UserPresence>;
  getUser(id: number): UserPresence | undefined;
  getConnectionState(): ConnectionState;
  /** Raw, unbatched event feed for stores/invalidation.ts. No-op in fake mode. */
  onRawEvent(cb: (e: import('../api/types').AdminWsEvent) => void): () => void;
}

export function presenceFromRow(row: UserLocationRow): UserPresence {
  return {
    id: row.id,
    nickname: row.nickname,
    profilePic: row.profile_pic,
    lat: row.latitude,
    lng: row.longitude,
    status: row.status,
    lastSeen: row.last_seen ? Date.parse(row.last_seen) : 0,
    venueName: row.venue_name,
    placeId: row.place_id,
    source: row.source,
  };
}

// ----------------------------------------------------------------------------
// Fake implementation (replaced by fe-map behind the same interface)
// ----------------------------------------------------------------------------

function createFakeStore(): RealtimeStore {
  const presence = new Map<number, UserPresence>();
  const listeners = new Set<RealtimeListener>();
  let version = 0;
  let connection: ConnectionState = 'closed';
  let timer: ReturnType<typeof setInterval> | null = null;
  let started = false;

  const notify = (dirty: ReadonlySet<number> | null) => {
    version++;
    listeners.forEach((cb) => cb(dirty));
  };

  async function seed() {
    connection = 'connecting';
    try {
      const res = await fetch('/admin/api/users/locations', { credentials: 'same-origin' });
      if (!res.ok) throw new Error(String(res.status));
      const rows: UserLocationRow[] = await res.json();
      presence.clear();
      for (const row of rows) presence.set(row.id, presenceFromRow(row));
      connection = 'open';
      notify(null);
    } catch {
      connection = 'reconnecting';
      notify(null);
      setTimeout(seed, 5000);
    }
  }

  function jitter() {
    const dirty = new Set<number>();
    for (const [id, p] of presence) {
      if (p.status !== 'live') continue;
      if (Math.abs(Math.sin(id * 7 + version)) < 0.5) continue; // deterministic-ish subset
      presence.set(id, {
        ...p,
        lat: p.lat + (Math.sin(version + id) * 0.0004),
        lng: p.lng + (Math.cos(version + id) * 0.0004),
        lastSeen: Date.now(),
      });
      dirty.add(id);
    }
    if (dirty.size) notify(dirty);
  }

  return {
    start() {
      if (started) return;
      started = true;
      void seed();
      timer = setInterval(jitter, 2000);
    },
    stop() {
      started = false;
      if (timer) clearInterval(timer);
      timer = null;
      connection = 'closed';
    },
    subscribe(cb) {
      listeners.add(cb);
      return () => listeners.delete(cb);
    },
    getSnapshot: () => version,
    getPresence: () => presence,
    getUser: (id) => presence.get(id),
    getConnectionState: () => connection,
    onRawEvent() {
      return () => {};
    },
  };
}

export const realtime: RealtimeStore = createFakeStore();

/** React helper: subscribe a LEAF component to a realtime selector.
 *  Uses version-keyed memoization so selector results are referentially
 *  stable between flushes. Only use in small leaves (PresenceDot, stat
 *  tiles) — tables/pages must never subscribe wholesale. */
export function useRealtime<T>(selector: (s: RealtimeStore) => T): T {
  const cache = useRef<{ version: number; value: T } | null>(null);
  return useSyncExternalStore(
    (cb) => realtime.subscribe(() => cb()),
    () => {
      const v = realtime.getSnapshot();
      if (!cache.current || cache.current.version !== v) {
        cache.current = { version: v, value: selector(realtime) };
      }
      return cache.current.value;
    },
  );
}
