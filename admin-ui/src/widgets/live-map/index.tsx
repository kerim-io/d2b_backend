// ============================================================================
// LiveMapWidget — thin React shim over the imperative MapEngine (doctrine
// principles 2 & 6). The widget component itself NEVER re-renders on realtime
// ticks: all presence churn is fed to the engine through imperative store
// subscriptions. React renders only static chrome — the map container, the
// status-filter toolbar, and the connection badge — and the only tick-driven
// re-renders live in the <MapToolbar> and <ConnectionBadge> LEAVES.
// ============================================================================

import { useEffect, useRef, useState } from 'react';
import type { PresenceStatus } from '../../api/types';
import { realtime, useRealtime } from '../../stores/realtime';
import { useUiStore } from '../../stores/ui';
import { loadGoogleMaps } from '../../lib/googleMaps';
import { MapEngine } from './mapEngine';
import './live-map.css';

const ALL_STATUSES: PresenceStatus[] = ['live', 'recent', 'stale'];

export default function LiveMapWidget() {
  const canvasRef = useRef<HTMLDivElement>(null);
  const engineRef = useRef<MapEngine | null>(null);
  // Enabled statuses. Toggling is a user action (not a tick) — re-rendering the
  // widget here is fine; ticks never touch this state.
  const [filter, setFilter] = useState<Set<PresenceStatus>>(() => new Set(ALL_STATUSES));

  // Single mount effect: build the engine, wire imperative subscriptions.
  useEffect(() => {
    // Idempotent — safe whether or not main.tsx already started the store.
    realtime.start();

    let disposed = false;
    let engine: MapEngine | null = null;
    let ro: ResizeObserver | null = null;
    const cleanups: Array<() => void> = [];

    void (async () => {
      let maps: typeof google.maps;
      try {
        maps = await loadGoogleMaps();
      } catch (err) {
        console.error('Live map: Google Maps failed to load', err);
        return;
      }
      if (disposed || !canvasRef.current) return;

      engine = new MapEngine(canvasRef.current, maps, {
        onSelect: (id) => {
          const ui = useUiStore.getState();
          if (id === null) ui.select(null);
          else ui.select(id, { inspect: true });
        },
      });
      engineRef.current = engine;

      // Initial paint from the current snapshot (full reconcile).
      engine.applyUsers(realtime.getPresence(), null);
      engine.setSelected(useUiStore.getState().selectedUserId);

      // Realtime deltas → diff markers (dirty set) or full reconcile (null).
      cleanups.push(
        realtime.subscribe((dirty) => engine!.applyUsers(realtime.getPresence(), dirty)),
      );

      // Selection broadcast → ring highlight (no pan).
      cleanups.push(
        useUiStore.subscribe(
          (s) => s.selectedUserId,
          (id) => engine!.setSelected(id),
        ),
      );

      // focusNonce (not selection) drives an explicit pan/zoom — avoids the
      // map-click → select → pan feedback loop.
      cleanups.push(
        useUiStore.subscribe(
          (s) => s.focusNonce,
          () => {
            const id = useUiStore.getState().selectedUserId;
            if (id !== null) engine!.focusUser(id);
          },
        ),
      );

      ro = new ResizeObserver(() => engine!.resize());
      ro.observe(canvasRef.current);
    })();

    return () => {
      disposed = true;
      if (ro) ro.disconnect();
      cleanups.forEach((c) => c());
      if (engine) engine.dispose();
      engineRef.current = null;
      // NB: realtime store is app-global (PresenceDots depend on it) — do NOT
      // stop() it here.
    };
  }, []);

  // Push filter changes to the engine (runs on toggle and once on ready).
  useEffect(() => {
    engineRef.current?.setStatusFilter(filter);
  }, [filter]);

  const toggle = (status: PresenceStatus) =>
    setFilter((prev) => {
      const next = new Set(prev);
      if (next.has(status)) next.delete(status);
      else next.add(status);
      return next;
    });

  return (
    <div className="live-map">
      <div className="live-map-canvas" ref={canvasRef} />
      <MapToolbar filter={filter} onToggle={toggle} />
      <ConnectionBadge />
    </div>
  );
}

// ---- Leaves (the only tick-driven re-renders) ----------------------------

const STATUS_LABEL: Record<PresenceStatus, string> = {
  live: 'Live',
  recent: 'Recent',
  stale: 'Stale',
};

function MapToolbar({
  filter,
  onToggle,
}: {
  filter: Set<PresenceStatus>;
  onToggle: (s: PresenceStatus) => void;
}) {
  const counts = useRealtime((s) => {
    const c: Record<PresenceStatus, number> = { live: 0, recent: 0, stale: 0 };
    for (const p of s.getPresence().values()) c[p.status]++;
    return c;
  });

  return (
    <div className="live-map-toolbar">
      {ALL_STATUSES.map((status) => (
        <button
          key={status}
          className={`map-chip chip-${status}${filter.has(status) ? '' : ' is-off'}`}
          onClick={() => onToggle(status)}
          aria-pressed={filter.has(status)}
        >
          <span className="chip-dot" />
          {STATUS_LABEL[status]}
          <span className="chip-count">{counts[status]}</span>
        </button>
      ))}
    </div>
  );
}

const CONN_LABEL: Record<string, string> = {
  connecting: 'Connecting…',
  open: 'Live',
  reconnecting: 'Reconnecting…',
  closed: 'Offline',
};

function ConnectionBadge() {
  const state = useRealtime((s) => s.getConnectionState());
  return (
    <div className={`map-conn-badge conn-${state}`}>
      <span className="conn-dot" />
      {CONN_LABEL[state] ?? state}
    </div>
  );
}
