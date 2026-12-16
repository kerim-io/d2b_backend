// /admin/api/ml/* — read-only views over the fitted matching / recsys /
// forecast models. Every number rendered by the ML console originates here.

import { api, qs } from './client';
import type {
  MlConnectionsResponse,
  MlConnectionsSort,
  MlPairResponse,
  MlSimulateRequest,
  MlSimulateResponse,
  MlStatus,
  MlUserInsights,
  MlVenueForecastResponse,
  MlVenueSearchResult,
} from './types';

export function getMlStatus(): Promise<MlStatus> {
  return api.get<MlStatus>('/admin/api/ml/status');
}

export function getConnections(
  userId: number,
  opts: { limit: number; offset: number; sort: MlConnectionsSort; excludeFollowed: boolean },
): Promise<MlConnectionsResponse> {
  return api.get<MlConnectionsResponse>(
    `/admin/api/ml/users/${userId}/connections` +
      qs({
        limit: opts.limit,
        offset: opts.offset,
        sort: opts.sort,
        exclude_followed: opts.excludeFollowed,
      }),
  );
}

export function getPair(userA: number, userB: number): Promise<MlPairResponse> {
  return api.get<MlPairResponse>('/admin/api/ml/pair' + qs({ user_a: userA, user_b: userB }));
}

export function getUserInsights(userId: number): Promise<MlUserInsights> {
  return api.get<MlUserInsights>(`/admin/api/ml/users/${userId}/insights`);
}

export function searchMlVenues(q: string): Promise<MlVenueSearchResult[]> {
  return api.get<MlVenueSearchResult[]>('/admin/api/ml/venues/search' + qs({ q }));
}

export function getVenueForecast(
  placeId: string,
  windowStart?: string,
  windowEnd?: string,
): Promise<MlVenueForecastResponse> {
  return api.get<MlVenueForecastResponse>(
    `/admin/api/ml/venues/${encodeURIComponent(placeId)}/forecast` +
      qs({ window_start: windowStart, window_end: windowEnd }),
  );
}

export function simulate(body: MlSimulateRequest): Promise<MlSimulateResponse> {
  return api.post<MlSimulateResponse>('/admin/api/ml/simulate', body);
}
