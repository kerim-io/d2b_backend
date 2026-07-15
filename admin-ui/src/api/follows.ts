import { api, qs } from './client';
import type { FollowRow, FollowCreate, Paginated, UserSummary } from './types';

export function listFollows(page: number): Promise<Paginated<FollowRow>> {
  return api.get<Paginated<FollowRow>>('/admin/api/follows' + qs({ page }));
}

export function createFollow(body: FollowCreate): Promise<FollowRow> {
  return api.post<FollowRow>('/admin/api/follows', body);
}

export function deleteFollow(id: number): Promise<void> {
  return api.del('/admin/api/follows/' + id);
}

/** User search for the add-follow comboboxes. Owned here (not api/users.ts) so
 *  fe-sections stays decoupled from the users workstream. Tolerates either a
 *  bare array or a Paginated envelope from the backend. */
export async function searchUsers(q: string): Promise<UserSummary[]> {
  const res = await api.get<UserSummary[] | Paginated<UserSummary>>(
    '/admin/api/users/search' + qs({ q }),
  );
  return Array.isArray(res) ? res : res.items;
}
