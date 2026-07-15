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
import type { AdminWsEvent, PresenceStatus, UserLocationRow } from '../api/types';
import { api } from '../api/client';

export const FAKE_MODE = false;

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

// ----------------------------------------------------------------------------
// Real implementation — /ws/admin client with rAF-batched flush, exponential
// backoff, 60s reconciliation poll, and a 30s local aging sweep that mirrors
// the backend's status_for downgrade rules.
// ----------------------------------------------------------------------------

const AGING_LIVE_TO_RECENT_MS = 90_000;
const AGING_RECENT_TO_STALE_MS = 3_600_000;
const RECONCILE_MS = 60_000;
const AGING_MS = 30_000;
const HIDDEN_FLUSH_MS = 250;
const BACKOFF_CAP_MS = 30_000;

function createRealStore(): RealtimeStore {
  const presence = new Map<number, UserPresence>();
  const listeners = new Set<RealtimeListener>();
  const rawListeners = new Set<(e: AdminWsEvent) => void>();
  let version = 0;
  let connection: ConnectionState = 'closed';
  let started = false;

  let ws: WebSocket | null = null;
  let reconnectAttempts = 0;
  let reconnectTimer: ReturnType<typeof setTimeout> | null = null;
  let reconcileTimer: ReturnType<typeof setInterval> | null = null;
  let agingTimer: ReturnType<typeof setInterval> | null = null;

  let queue: AdminWsEvent[] = [];
  let flushScheduled = false;
  let rafHandle: number | null = null;
  let hiddenTimer: ReturnType<typeof setTimeout> | null = null;

  const notify = (dirty: ReadonlySet<number> | null) => {
    version++;
    listeners.forEach((cb) => cb(dirty));
  };

  // Connection-state changes bump the version (so the badge leaf re-reads) but
  // carry an EMPTY dirty set so the map engine touches no markers.
  const setConnection = (next: ConnectionState) => {
    if (connection === next) return;
    connection = next;
    notify(EMPTY_DIRTY);
  };

  function blank(id: number): UserPresence {
    return {
      id,
      nickname: null,
      profilePic: null,
      lat: 0,
      lng: 0,
      status: 'live',
      lastSeen: 0,
      venueName: null,
      placeId: null,
      source: 'location',
    };
  }

  async function loadSnapshot(): Promise<boolean> {
    try {
      const rows = await api.get<UserLocationRow[]>('/admin/api/users/locations');
      presence.clear();
      for (const row of rows) presence.set(row.id, presenceFromRow(row));
      return true;
    } catch {
      return false;
    }
  }

  function applyEvent(ev: AdminWsEvent, dirty: Set<number>) {
    if (ev.type === 'location') {
      const d = ev.data;
      const prev = presence.get(d.user_id) ?? blank(d.user_id);
      presence.set(d.user_id, {
        ...prev,
        lat: d.latitude,
        lng: d.longitude,
        status: 'live',
        lastSeen: d.last_seen ? Date.parse(d.last_seen) : Date.now(),
        source: 'location',
      });
      dirty.add(d.user_id);
    } else if (ev.type === 'checkin') {
      const d = ev.data;
      const prev = presence.get(d.user_id) ?? blank(d.user_id);
      const next: UserPresence = { ...prev };
      if (d.active) {
        next.venueName = d.venue_name;
        next.placeId = d.place_id;
      } else {
        next.venueName = null;
        next.placeId = null;
      }
      if (typeof d.latitude === 'number' && typeof d.longitude === 'number') {
        next.lat = d.latitude;
        next.lng = d.longitude;
      }
      presence.set(d.user_id, next);
      dirty.add(d.user_id);
    } else if (ev.type === 'entity' && ev.data.entity === 'user' && ev.data.op === 'delete') {
      if (presence.delete(ev.data.id)) dirty.add(ev.data.id);
    }
  }

  function flush() {
    flushScheduled = false;
    rafHandle = null;
    hiddenTimer = null;
    if (!queue.length) return;
    const events = queue;
    queue = [];
    const dirty = new Set<number>();
    for (const ev of events) applyEvent(ev, dirty);
    if (dirty.size) notify(dirty);
  }

  function scheduleFlush() {
    if (flushScheduled) return;
    flushScheduled = true;
    if (typeof document !== 'undefined' && document.hidden) {
      hiddenTimer = setTimeout(flush, HIDDEN_FLUSH_MS);
    } else {
      rafHandle = requestAnimationFrame(flush);
    }
  }

  function affectsPresence(ev: AdminWsEvent): boolean {
    if (ev.type === 'location' || ev.type === 'checkin') return true;
    return ev.type === 'entity' && ev.data.entity === 'user' && ev.data.op === 'delete';
  }

  function handleMessage(raw: string) {
    let ev: AdminWsEvent;
    try {
      ev = JSON.parse(raw) as AdminWsEvent;
    } catch {
      return;
    }
    // Synchronous, unbatched fanout — the invalidation bridge listens here.
    rawListeners.forEach((cb) => cb(ev));
    // Batched presence apply for the map.
    if (affectsPresence(ev)) {
      queue.push(ev);
      scheduleFlush();
    }
  }

  function scheduleReconnect() {
    setConnection('reconnecting');
    const base = Math.min(1000 * 2 ** reconnectAttempts, BACKOFF_CAP_MS);
    const delay = base * (0.8 + Math.random() * 0.4); // ±20% jitter
    reconnectAttempts++;
    if (reconnectTimer) clearTimeout(reconnectTimer);
    reconnectTimer = setTimeout(openSocket, delay);
  }

  function openSocket() {
    if (!started) return;
    setConnection(reconnectAttempts === 0 ? 'connecting' : 'reconnecting');
    const proto = location.protocol === 'https:' ? 'wss://' : 'ws://';
    const sock = new WebSocket(`${proto}${location.host}/ws/admin`);
    ws = sock;

    sock.onopen = async () => {
      const wasReconnect = reconnectAttempts > 0;
      reconnectAttempts = 0;
      setConnection('open');
      // Events were missed while the socket was down — re-seed the snapshot.
      if (wasReconnect) {
        await loadSnapshot();
        notify(null);
      }
    };
    sock.onmessage = (ev) => handleMessage(typeof ev.data === 'string' ? ev.data : String(ev.data));
    sock.onclose = () => {
      if (ws === sock) ws = null;
      if (!started) return;
      scheduleReconnect();
    };
    // onerror is followed by onclose; reconnect is driven from there.
    sock.onerror = () => {};
  }

  function agingSweep() {
    const now = Date.now();
    const dirty = new Set<number>();
    for (const [id, p] of presence) {
      let status: PresenceStatus = p.status;
      if (status === 'live' && now - p.lastSeen > AGING_LIVE_TO_RECENT_MS) status = 'recent';
      if (status === 'recent' && now - p.lastSeen > AGING_RECENT_TO_STALE_MS) status = 'stale';
      if (status !== p.status) {
        presence.set(id, { ...p, status });
        dirty.add(id);
      }
    }
    if (dirty.size) notify(dirty);
  }

  async function reconcilePoll() {
    if (typeof document !== 'undefined' && document.hidden) return;
    if (await loadSnapshot()) notify(null);
  }

  return {
    start() {
      if (started) return;
      started = true;
      reconnectAttempts = 0;
      void (async () => {
        await loadSnapshot();
        notify(null);
        openSocket();
      })();
      reconcileTimer = setInterval(() => void reconcilePoll(), RECONCILE_MS);
      agingTimer = setInterval(agingSweep, AGING_MS);
    },
    stop() {
      started = false;
      if (ws) {
        ws.onclose = null;
        ws.onerror = null;
        ws.onmessage = null;
        ws.onopen = null;
        ws.close();
        ws = null;
      }
      if (reconnectTimer) clearTimeout(reconnectTimer);
      if (reconcileTimer) clearInterval(reconcileTimer);
      if (agingTimer) clearInterval(agingTimer);
      if (rafHandle !== null) cancelAnimationFrame(rafHandle);
      if (hiddenTimer) clearTimeout(hiddenTimer);
      reconnectTimer = reconcileTimer = agingTimer = hiddenTimer = null;
      rafHandle = null;
      flushScheduled = false;
      queue = [];
      setConnection('closed');
    },
    subscribe(cb) {
      listeners.add(cb);
      return () => listeners.delete(cb);
    },
    getSnapshot: () => version,
    getPresence: () => presence,
    getUser: (id) => presence.get(id),
    getConnectionState: () => connection,
    onRawEvent(cb) {
      rawListeners.add(cb);
      return () => rawListeners.delete(cb);
    },
  };
}

const EMPTY_DIRTY: ReadonlySet<number> = new Set<number>();

export const realtime: RealtimeStore = FAKE_MODE ? createFakeStore() : createRealStore();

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
