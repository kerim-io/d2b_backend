import { api, qs } from './client';
import type { BounceRow, BounceDetail, BounceUpdate, Paginated } from './types';

export function listBounces(page: number, status?: string): Promise<Paginated<BounceRow>> {
  return api.get<Paginated<BounceRow>>('/admin/api/bounces' + qs({ page, status }));
}

export function getBounce(id: number): Promise<BounceDetail> {
  return api.get<BounceDetail>('/admin/api/bounces/' + id);
}

export function updateBounce(id: number, body: BounceUpdate): Promise<BounceDetail> {
  return api.patch<BounceDetail>('/admin/api/bounces/' + id, body);
}

export function deleteBounce(id: number): Promise<void> {
  return api.del('/admin/api/bounces/' + id);
}
