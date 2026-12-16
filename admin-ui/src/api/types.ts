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

// ============================================================================
// ML console — DTOs for /admin/api/ml/* (additive extension).
// Probabilities are floats in [0,1]. mu/sd/mu0/contributions/intercepts/tau are
// on the dimensionless latent-affinity scale (a "match" means A > tau).
// score_std is the Laplace predictive sd on the logit scale (null = no
// covariance). null always means "the model has nothing here", never zero.
// ============================================================================

// ---- GET /admin/api/ml/status ----

export interface MlEvidenceTableRow {
  event_type: string;
  default_y: number;
  default_sigma: number;
  learned_y: number | null;
  learned_sigma: number | null;
  event_count: number;
}

export interface MlWeightSet {
  taste: number;
  graph: number;
  kappa: number;
  magnetism: number;
}

export interface MlMatchingStatus {
  built_at: string;
  age_seconds: number;
  ttl_seconds: number;
  counts: {
    evidenced_pairs: number;
    users_following: number;
    follow_edges: number;
    users_with_traits: number;
    idea_pairs: number;
    venue_ideas: number;
    users_with_magnetism: number;
    copresence_users: number;
  };
  prior_constants: {
    tau: number;
    prior_var: number;
    mag_var_scale: number;
    decay_days: number;
    idea_boost: number;
    uncertain_sd: number;
  };
  intercept: { default: number; learned: number | null; active: 'learned' | 'default' };
  weights: {
    default: MlWeightSet;
    learned: MlWeightSet | null;
    active: 'learned' | 'default';
  };
  calibration: { active: boolean };
  evidence_table: MlEvidenceTableRow[];
}

export interface MlRecsysStatus {
  built_at: string;
  age_seconds: number;
  ttl_seconds: number;
  counts: {
    users: number;
    venues: number;
    interactions: number;
    users_with_location_modes: number;
    users_with_centroid: number;
    ties_users: number;
  };
  mf: { factors: number; user_rows: number; venue_rows: number };
  graph: { dim: number; ppr_nodes: number | null };
  ranker: {
    learned: boolean;
    feature_names: string[];
    weights: Record<string, number>;
    bias: number;
    laplace: boolean;
    moe: { experts: number; pi: number[]; laplace: boolean } | null;
  };
  signal_weights: { learned: boolean; weights: Record<string, number> } | null;
  metrics: {
    test_cases: number;
    recall_at_10: number;
    mrr_at_50: number;
    popularity_baseline_recall_at_10: number;
    mean_score_std: number | null;
  } | null;
}

export interface MlForecastConstants {
  beta_prior_a: number;
  beta_prior_b: number;
  p_declined: number;
  pending_shrink: number;
  late_decay_minutes: number;
  default_lookback_hours: number;
  default_lookahead_hours: number;
}

export interface MlEncounterStatus {
  active: boolean;
  // Fit diagnostics, verbatim; null exactly when active=false.
  auc_train: number | null;
  n_pos: number | null;
  n: number | null;
  // Measured every fit — always real numbers.
  horizon_days: number;
  rho: number; // P(follow | co-presence)
  rho_remote: number; // per ordered-pair remote-follow base rate (180d window)
}

export interface MlPropensityStatus {
  active: boolean;
  // All four diagnostics null exactly when active=false.
  n_pairs: number | null;
  n_venues_own_prior: number | null;
  // Gamma(alpha, beta), shape/RATE parameterization; mean = alpha/beta visits/week.
  global_prior: { alpha: number; beta: number } | null;
  window_weeks: number | null;
}

export interface MlStatus {
  matching: MlMatchingStatus;
  recsys: MlRecsysStatus;
  forecast_constants: MlForecastConstants;
  encounter: MlEncounterStatus;
  propensity: MlPropensityStatus;
}

// ---- GET /admin/api/ml/users/{user_id}/connections ----

export type MlConnectionsSort = 'mutual' | 'outgoing' | 'incoming' | 'connect';

export interface MlConnectionItem {
  user: UserSummary;
  p_out: number; // P(viewer -> user follow)
  p_in: number; // P(user -> viewer)
  p_mutual: number; // p_out * p_in
  // Encounter-model extension (additive). Both null together: encounter model
  // unfitted OR the pair is off-candidate (no shared venue mass/tie/co-presence).
  p_meet: number | null; // P(cross paths) at the request's shared horizon
  p_connect: number | null; // p_connect_directed, viewer -> this user
  mu_out: number;
  sd_out: number;
  mu_in: number;
  sd_in: number;
  uncertain: boolean; // sd_out above server threshold (mostly-prior pair)
  already_follows: boolean;
  follows_back: boolean;
  reasons: string[];
}

export interface MlConnectionsResponse {
  viewer: UserSummary;
  items: MlConnectionItem[];
  total: number;
  offset: number;
  limit: number;
  sort: MlConnectionsSort; // echoes the REQUESTED sort (may be 'connect' during fallback)
  // null normally; the exact fallback sentence when sort=connect was requested
  // while the encounter model is null (ordering silently fell back to mutual).
  sort_note: string | null;
  encounter_model_active: boolean;
  exclude_followed: boolean;
  candidates_total: number;
  candidates_considered: number;
  truncated: boolean;
}

// ---- GET /admin/api/ml/pair?user_a=&user_b= ----

export interface MlPriorComponent {
  name: string; // taste | graph | kappa | magnetism | idea
  value: number;
  weight: number;
  contribution: number; // weight * value
}

export interface MlEvidenceByType {
  event_type: string;
  count: number;
  y: number;
  sigma: number;
  total_decay: number;
  mean_shift: number;
  precision_added: number;
}

export interface MlEvidenceEvent {
  event_type: string;
  ts: string;
  age_days: number;
  decay: number;
  y: number;
  sigma: number;
}

/** Verbatim connect_probability dict for one direction (encounter model).
 *  Invariant: p_connect_directed >= p_remote and >= p_meet * p_follow_given_meet. */
export interface MlConnectBlock {
  p_meet: number;
  p_follow_given_meet: number;
  p_remote: number;
  p_connect_directed: number;
  p_connect_mutual_lower_bound: number;
  already_connected: boolean;
}

export interface MlDirectedStory {
  p: number;
  mu: number;
  sd: number;
  uncertain: boolean;
  prior: {
    mu0: number;
    var0: number;
    sd0: number;
    intercept_b: number;
    components: MlPriorComponent[]; // mu0 == intercept_b + sum(contribution)
    magnetism_variance_widening: number;
  };
  evidence: {
    n_events: number;
    prior_precision: number;
    posterior_precision: number;
    by_type: MlEvidenceByType[];
    events: MlEvidenceEvent[]; // newest first, max 50
    events_truncated: boolean;
  };
  // null when the encounter model is unfitted or the pair is off-candidate.
  connect: MlConnectBlock | null;
  idea_reason: string | null;
}

export interface MlPairResponse {
  user_a: UserSummary;
  user_b: UserSummary;
  p_mutual: number;
  reasons: string[];
  tau: number;
  calibrated: boolean;
  encounter_model_active: boolean;
  // Constant disclaimer for p_meet: candidate-set conditioning. Render verbatim.
  encounter_caveat: string;
  copresence_count: number;
  a_follows_b: boolean;
  b_follows_a: boolean;
  a_to_b: MlDirectedStory;
  b_to_a: MlDirectedStory;
}

// ---- GET /admin/api/ml/users/{user_id}/insights ----

export interface MlLocationMode {
  lat: number;
  lng: number;
  share: number;
  sigma_m: number;
}

export interface MlSuggestionRow {
  place_id: string;
  places_fk_id: number;
  name: string | null;
  address: string | null;
  latitude: number | null;
  longitude: number | null;
  distance_m: number | null;
  score: number;
  score_std: number | null;
  uncertain: boolean;
  reasons: string[];
  friend_count: number;
}

export interface MlUserInsights {
  user: UserSummary;
  matching: {
    in_model: boolean;
    magnetism: { z: number; variance: number } | null;
    traits: Record<string, unknown> | null;
    follow_ideas: { user_id: number; user: UserSummary | null; reason: string }[];
    venue_ideas: { place_id: string; name: string | null; reason: string }[];
    following_count: number;
    followers_count: number;
    evidence_pairs: number;
    copresence_partners: number;
  };
  recsys: {
    in_model: boolean;
    centroid: { lat: number; lng: number } | null;
    location_modes: MlLocationMode[]; // [] when GMM not fitted
    venues_interacted: number;
    tie_count: number;
    suggestions: MlSuggestionRow[];
  };
}

// ---- GET /admin/api/ml/venues/search?q= ----

export interface MlVenueSearchResult {
  place_id: string;
  places_fk_id: number;
  name: string | null;
  address: string | null;
  lat: number | null;
  lng: number | null;
  in_recsys_model: boolean;
  upcoming_bounce_count: number;
}

// ---- GET /admin/api/ml/venues/{place_id}/forecast ----

export type MlAttendeeRole = 'creator' | 'accepted' | 'pending' | 'maybe' | 'declined';

export interface MlForecastBounce {
  bounce_id: number;
  title: string | null;
  bounce_time: string;
  expected: number;
  arrived: number;
  invited: number;
}

export interface MlForecastBlock {
  place_id: string | null;
  name: string | null;
  lat: number | null;
  lng: number | null;
  expected: number;
  low: number;
  high: number;
  arrived_count: number;
  invited_count: number;
  bounces: MlForecastBounce[];
  timeline: { t_iso: string; expected_cumulative: number }[];
}

export interface MlForecastPerson {
  user: UserSummary;
  p: number;
  status: 'arrived' | MlAttendeeRole;
  role: MlAttendeeRole;
  arrived_at: string | null;
  bounce_ids: number[];
  n_shown_up: number;
  n_committed: number;
  follow_through_posterior: number; // Beta posterior mean
  minutes_late: number | null; // null when arrived; 0.0 when not yet started
}

/** Habitual visitor from the visit-propensity model — never overlaps `people`. */
export interface MlPredictedRegular {
  user: UserSummary;
  p_visit: number; // over the same resolved window as `window`
  source: 'visit_propensity';
}

export interface MlVenueForecastResponse {
  venue: {
    place_id: string;
    name: string | null;
    address: string | null;
    lat: number | null;
    lng: number | null;
  };
  window: { start: string; end: string; default: boolean };
  forecast: MlForecastBlock | null; // null = no bounces in window
  people: MlForecastPerson[];
  // Ranked p_visit desc, capped at 50, excludes every user already in `people`.
  predicted_regulars: MlPredictedRegular[];
  propensity_model_active: boolean;
  // null when predicted_regulars is non-empty; human-readable reason when empty.
  predicted_regulars_reason: string | null;
}

// ---- POST /admin/api/ml/simulate ----

export interface MlSimulateRequest {
  user_ids: number[];
  place_id?: string | null;
}

export interface MlSimulateMatrix {
  directed_p: (number | null)[][]; // [i][j] = P(users[i] follows users[j]); diagonal null
  mutual_p: (number | null)[][]; // symmetric; diagonal null
  already_follows: boolean[][]; // diagonal false
  uncertain: (boolean | null)[][]; // diagonal null
}

export interface MlSimulatePairRow {
  i: number; // indices into users
  j: number;
  p_i_to_j: number;
  p_j_to_i: number;
  p_mutual: number;
  mu_i_to_j: number;
  sd_i_to_j: number;
  mu_j_to_i: number;
  sd_j_to_i: number;
  already_mutual: boolean;
  reasons: string[];
}

export interface MlSimulateVenuePerUser {
  user_id: number;
  in_model: boolean;
  score: number | null; // null when venue not in model
  score_std: number | null;
  uncertain: boolean | null;
  reasons: string[];
  distance_from_centroid_m: number | null;
}

export interface MlSimulateResponse {
  users: UserSummary[]; // matrix order == deduped request order
  matrix: MlSimulateMatrix;
  pairs: MlSimulatePairRow[]; // unordered pairs, sorted p_mutual desc
  expected_new_follows: number;
  expected_new_mutual_matches: number;
  existing_edges: number;
  venue: {
    place_id: string;
    name: string | null;
    address: string | null;
    lat: number | null;
    lng: number | null;
    in_recsys_model: boolean;
    per_user: MlSimulateVenuePerUser[];
  } | null;
}
