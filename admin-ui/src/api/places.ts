import { api, qs } from './client';
import type { PlaceRow, Paginated } from './types';

export function listPlaces(page: number, search?: string): Promise<Paginated<PlaceRow>> {
  return api.get<Paginated<PlaceRow>>('/admin/api/places' + qs({ page, search }));
}
