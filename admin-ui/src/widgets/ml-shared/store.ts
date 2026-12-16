// Cross-widget broadcast for the ML console: connections rows, simulator
// cells and venue attendees all prefill the pair inspector living in a
// different layout slot. Server data stays in react-query — ONLY the pair
// selection lives here.

import { create } from 'zustand';
import type { UserSummary } from '../../api/types';

interface MlPairState {
  pairI: UserSummary | null;
  pairJ: UserSummary | null;
  setPair(i: UserSummary | null, j: UserSummary | null): void;
  setPairI(u: UserSummary | null): void;
  setPairJ(u: UserSummary | null): void;
  swap(): void;
}

export const useMlStore = create<MlPairState>((set) => ({
  pairI: null,
  pairJ: null,
  setPair: (i, j) => set({ pairI: i, pairJ: j }),
  setPairI: (u) => set({ pairI: u }),
  setPairJ: (u) => set({ pairJ: u }),
  swap: () => set((s) => ({ pairI: s.pairJ, pairJ: s.pairI })),
}));
