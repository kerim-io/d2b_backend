import { api, qs } from './client';
import type { CheckinRow, Paginated } from './types';

export function listCheckins(page: number, activeOnly: boolean): Promise<Paginated<CheckinRow>> {
  return api.get<Paginated<CheckinRow>>(
    '/admin/api/checkins' + qs({ page, active_only: activeOnly || undefined }),
  );
}

export function deleteCheckin(id: number): Promise<void> {
  return api.del('/admin/api/checkins/' + id);
}
