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
  /** Set by overlay content with unsaved state. requestCloseOverlay() consults
   *  it: return true to allow closing, false to veto (the guard itself shows
   *  its discard UI). Cleared on every overlay close/open. */
  closeGuard: (() => boolean) | null;

  select(id: number | null, opts?: { focus?: boolean; inspect?: boolean }): void;
  openOverlay(o: Overlay): void;
  closeOverlay(): void;
  setCloseGuard(guard: (() => boolean) | null): void;
  /** Close via the guard — Esc/outside-click/× must use this, not closeOverlay. */
  requestCloseOverlay(): void;
}

export const useUiStore = create<UiState>()(
  subscribeWithSelector((set, get) => ({
    selectedUserId: null,
    focusNonce: 0,
    overlay: null,
    closeGuard: null,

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

    openOverlay: (o) => set({ overlay: o, closeGuard: null }),
    closeOverlay: () => set({ overlay: null, closeGuard: null }),
    setCloseGuard: (guard) => set({ closeGuard: guard }),
    requestCloseOverlay: () => {
      const { closeGuard } = get();
      if (closeGuard && !closeGuard()) return;
      set({ overlay: null, closeGuard: null });
    },
  })),
);
