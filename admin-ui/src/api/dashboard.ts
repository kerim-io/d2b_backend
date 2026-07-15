import { api } from './client';
import type { DashboardStats } from './types';

export function getStats(): Promise<DashboardStats> {
  return api.get<DashboardStats>('/admin/api/stats');
}
