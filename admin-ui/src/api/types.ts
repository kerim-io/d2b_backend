// ============================================================================
// FROZEN CONTRACT — DTOs for /admin/api/* and /ws/admin.
// Changes here require cross-workstream agreement (backend mirrors these shapes
// in api/routes/admin_api/schemas.py and websocket.py publish sites).
// ============================================================================

export type PresenceStatus = 'live' | 'recent' | 'stale';

export interface Paginated<T> {
  items: T[];
  total: number;
  page: number;
  pages: number;
}

export interface UserSummary {
  id: number;
  nickname: string | null;
  email: string | null;
  name: string | null; // "first last" or null
  profile_pic: string | null;
}

export interface AdminUserListItem extends UserSummary {
  is_active: boolean;
  is_admin: boolean;
  can_post: boolean;
  is_private: boolean;
  instagram_verified: boolean;
  instagram_handle: string | null;
  created_at: string | null;
  follower_count: number;
  following_count: number;
}

export interface FollowEdge {
  follow_id: number;
  user: UserSummary; // the "other" user on the edge
  created_at: string | null;
  is_sharing_location: boolean;
  close_friend_status: 'none' | 'pending' | 'accepted';
}

export interface AdminUserDetail extends AdminUserListItem {
  apple_user_id: string;
  first_name: string | null;
  last_name: string | null;
  phone: string | null;
  linkedin_handle: string | null;
  employer: string | null;
  bio: string | null;
  last_location: {
    latitude: number;
    longitude: number;
    updated_at: string | null;
  } | null;
  followers: FollowEdge[];
  following: FollowEdge[];
}

export interface AdminUserCreate {
  nickname?: string | null;
  email?: string | null;
  first_name?: string | null;
  last_name?: string | null;
  phone?: string | null;
  instagram_handle?: string | null;
  linkedin_handle?: string | null;
  employer?: string | null;
  bio?: string | null;
  is_active?: boolean;
  is_admin?: boolean;
  can_post?: boolean;
  is_private?: boolean;
}

export type AdminUserUpdate = AdminUserCreate & {
  instagram_verified?: boolean;
};

export interface UserLocationRow {
  id: number;
  nickname: string | null;
  profile_pic: string | null;
  latitude: number;
  longitude: number;
  status: PresenceStatus;
  is_online: boolean;
  source: 'location' | 'checkin';
  last_seen: string | null;
  venue_name: string | null;
  place_id: string | null;
}

export interface DashboardStats {
  users: number;
  checkins: number;
  bounces: number;
  places: number;
  follows: number;
  active_checkins: number;
  active_bounces: number;
  recent_users: number;
}

export interface FollowRow {
  id: number;
  follower: UserSummary;
  following: UserSummary;
  is_sharing_location: boolean;
  close_friend_status: 'none' | 'pending' | 'accepted';
  created_at: string | null;
}

export interface FollowCreate {
  follower_id: number;
  following_id: number;
}

export interface CheckinRow {
  id: number;
  user: UserSummary;
  place_id: string | null;
  venue_name: string | null;
  latitude: number;
  longitude: number;
  is_active: boolean;
  created_at: string | null;
  last_seen_at: string | null;
}

export interface BounceRow {
  id: number;
  creator: UserSummary;
  venue_name: string;
  venue_address: string | null;
  latitude: number;
  longitude: number;
  place_id: string | null;
  status: string; // 'active' | 'archived'
  is_public: boolean;
  is_now: boolean;
  message: string | null;
  bounce_time: string | null;
  created_at: string | null;
  invite_count: number;
}

export interface BounceInviteRow {
  id: number;
  user: UserSummary;
  status: string; // pending | accepted | declined
  created_at: string | null;
}

export interface BounceAttendeeRow {
  id: number;
  user: UserSummary;
  joined_at: string | null;
  last_seen_at: string | null;
}

export interface BounceDetail extends BounceRow {
  share_token: string | null;
  invites: BounceInviteRow[];
  attendees: BounceAttendeeRow[];
}

export interface BounceUpdate {
  venue_name?: string;
  status?: string;
  is_public?: boolean;
  is_now?: boolean;
}

export interface PlaceRow {
  id: number;
  place_id: string;
  name: string;
  address: string | null;
  latitude: number;
  longitude: number;
  bounce_count: number;
  created_at: string | null;
}

export interface FeaturedRow {
  id: number;
  city: string;
  rank: number;
  is_active: boolean;
  place: PlaceRow;
}

export interface FeaturedCreate {
  place_id: string;
  name: string;
  address?: string | null;
  latitude: number;
  longitude: number;
  city: string;
  rank?: number;
}

export interface FeaturedUpdate {
  is_active?: boolean;
  rank?: number;
}

export interface GooglePlaceResult {
  place_id: string;
  name: string;
  address: string;
  latitude: number;
  longitude: number;
}

export interface AdminConfig {
  google_maps_api_key: string;
}

export interface AdminMe extends UserSummary {
  is_admin: boolean;
}

// ============================================================================
// WebSocket /ws/admin event contract
// ============================================================================

export interface WsLocationEvent {
  type: 'location';
  ts: string;
  data: {
    user_id: number;
    latitude: number;
    longitude: number;
    status: 'live';
    last_seen: string;
  };
}

export interface WsCheckinEvent {
  type: 'checkin';
  ts: string;
  data: {
    user_id: number;
    checkin_id: number;
    active: boolean;
    venue_name: string | null;
    place_id: string | null;
    latitude?: number;
    longitude?: number;
  };
}

export type WsEntityKind = 'user' | 'follow' | 'bounce' | 'checkin' | 'featured';

export interface WsEntityEvent {
  type: 'entity';
  ts: string;
  data: {
    entity: WsEntityKind;
    op: 'create' | 'update' | 'delete';
    id: number;
    user_ids?: number[]; // e.g. follow → [follower_id, following_id]
  };
}

export type AdminWsEvent = WsLocationEvent | WsCheckinEvent | WsEntityEvent;
