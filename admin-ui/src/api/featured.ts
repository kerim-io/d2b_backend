import { api, qs } from './client';
import type { FeaturedRow, FeaturedCreate, FeaturedUpdate, GooglePlaceResult } from './types';

export function listFeatured(): Promise<FeaturedRow[]> {
  return api.get<FeaturedRow[]>('/admin/api/featured');
}

export function googleSearch(q: string): Promise<GooglePlaceResult[]> {
  return api.get<GooglePlaceResult[]>('/admin/api/featured/google-search' + qs({ q }));
}

export function createFeatured(body: FeaturedCreate): Promise<FeaturedRow> {
  return api.post<FeaturedRow>('/admin/api/featured', body);
}

export function updateFeatured(id: number, body: FeaturedUpdate): Promise<FeaturedRow> {
  return api.patch<FeaturedRow>('/admin/api/featured/' + id, body);
}

export function deleteFeatured(id: number): Promise<void> {
  return api.del('/admin/api/featured/' + id);
}
