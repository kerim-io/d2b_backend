// Typed API wrappers for the users domain (users, search, follows).
// Thin functions over the frozen api client + qs helper.

import { api, qs } from './client';
import type {
  AdminUserCreate,
  AdminUserDetail,
  AdminUserListItem,
  AdminUserUpdate,
  FollowCreate,
  FollowRow,
  Paginated,
  UserSummary,
} from './types';
import type { UserListParams } from './keys';

const BASE = '/admin/api';

export function listUsers(params: UserListParams): Promise<Paginated<AdminUserListItem>> {
  return api.get<Paginated<AdminUserListItem>>(
    `${BASE}/users` + qs({ page: params.page, per_page: params.perPage, search: params.q }),
  );
}

export function searchUsers(q: string): Promise<UserSummary[]> {
  return api.get<UserSummary[]>(`${BASE}/users/search` + qs({ q }));
}

export function getUser(id: number): Promise<AdminUserDetail> {
  return api.get<AdminUserDetail>(`${BASE}/users/${id}`);
}

export function createUser(body: AdminUserCreate): Promise<AdminUserDetail> {
  return api.post<AdminUserDetail>(`${BASE}/users`, body);
}

export function updateUser(id: number, body: AdminUserUpdate): Promise<AdminUserDetail> {
  return api.patch<AdminUserDetail>(`${BASE}/users/${id}`, body);
}

export function deleteUser(id: number): Promise<void> {
  return api.del(`${BASE}/users/${id}`);
}

export function createFollow(body: FollowCreate): Promise<FollowRow> {
  return api.post<FollowRow>(`${BASE}/follows`, body);
}

export function deleteFollow(followId: number): Promise<void> {
  return api.del(`${BASE}/follows/${followId}`);
}
