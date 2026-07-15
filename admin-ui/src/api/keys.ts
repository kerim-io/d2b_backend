// ============================================================================
// FROZEN CONTRACT — query-key factory. The single source of truth for cache
// keys; stores/invalidation.ts and every widget import from here only.
// ============================================================================

export interface UserListParams {
  page: number;
  perPage?: number;
  q?: string;
}

export interface PageParams {
  page: number;
  [k: string]: unknown;
}

export const keys = {
  config: ['config'] as const,
  me: ['me'] as const,

  dashboard: {
    stats: () => ['dashboard', 'stats'] as const,
  },

  users: {
    all: ['users'] as const,
    lists: () => ['users', 'list'] as const,
    list: (params: UserListParams) => ['users', 'list', params] as const,
    details: () => ['users', 'detail'] as const,
    detail: (id: number) => ['users', 'detail', id] as const,
    search: (q: string) => ['users', 'search', q] as const,
    locations: () => ['users', 'locations'] as const,
  },

  follows: {
    lists: () => ['follows', 'list'] as const,
    list: (params: PageParams) => ['follows', 'list', params] as const,
  },

  checkins: {
    lists: () => ['checkins', 'list'] as const,
    list: (params: PageParams) => ['checkins', 'list', params] as const,
  },

  bounces: {
    lists: () => ['bounces', 'list'] as const,
    list: (params: PageParams) => ['bounces', 'list', params] as const,
    details: () => ['bounces', 'detail'] as const,
    detail: (id: number) => ['bounces', 'detail', id] as const,
  },

  places: {
    lists: () => ['places', 'list'] as const,
    list: (params: PageParams) => ['places', 'list', params] as const,
  },

  featured: {
    lists: () => ['featured', 'list'] as const,
    list: () => ['featured', 'list', 'all'] as const,
    placeSearch: (q: string) => ['featured', 'place-search', q] as const,
  },
} as const;
