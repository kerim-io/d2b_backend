// ============================================================================
// FROZEN CONTRACT — UI/interaction state (doctrine principles 4 & 6).
// Selection is the broadcast channel: map, table, inspector, top-bar search all
// write/read here independently. This file is complete — do not grow it into a
// general store; server data belongs in the query cache, live data in realtime.ts.
// ============================================================================

import { create } from 'zustand';
import { subscribeWithSelector } from 'zustand/middleware';

export type Overlay =
  | { kind: 'user-inspector' } // reads selectedUserId itself
  | { kind: 'user-create' }
  | { kind: 'bounce-editor'; bounceId: number };

export interface UiState {
  selectedUserId: number | null;
  /** Incremented to request an explicit map pan/zoom to the selection.
   *  Separate from selectedUserId so a map click (which selects) never
   *  triggers a pan feedback loop. */
  focusNonce: number;
  overlay: Overlay | null;

  select(id: number | null, opts?: { focus?: boolean; inspect?: boolean }): void;
  openOverlay(o: Overlay): void;
  closeOverlay(): void;
}

export const useUiStore = create<UiState>()(
  subscribeWithSelector((set) => ({
    selectedUserId: null,
    focusNonce: 0,
    overlay: null,

    select: (id, opts) =>
      set((s) => ({
        selectedUserId: id,
        focusNonce: opts?.focus && id !== null ? s.focusNonce + 1 : s.focusNonce,
        overlay:
          opts?.inspect && id !== null
            ? { kind: 'user-inspector' }
            : s.overlay?.kind === 'user-inspector' && id === null
              ? null
              : s.overlay,
      })),

    openOverlay: (o) => set({ overlay: o }),
    closeOverlay: () => set({ overlay: null }),
  })),
);
