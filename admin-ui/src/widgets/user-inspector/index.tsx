// User inspector — drawer content rendered by the shell's OverlayHost when
// overlay.kind === 'user-inspector'. Reads selectedUserId from the ui store
// itself. Holds: an isolated edit-form draft, optimistic boolean toggles,
// follower/following management, and a danger zone.

import { useEffect, useMemo, useReducer, useState } from 'react';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { useNavigate } from 'react-router-dom';
import { ConfirmButton, Drawer, Field } from '../../lib/ui';
import { useRealtime } from '../../stores/realtime';
import { keys } from '../../api/keys';
import {
  createFollow,
  deleteFollow,
  deleteUser,
  getUser,
  updateUser,
} from '../../api/users';
import type {
  AdminUserDetail,
  AdminUserUpdate,
  FollowEdge,
  UserSummary,
} from '../../api/types';
import { useUiStore } from '../../stores/ui';
import FollowCombobox from './FollowCombobox';
import './user-inspector.css';

export default function UserInspector() {
  const selectedUserId = useUiStore((s) => s.selectedUserId);

  // Unsaved-changes coordination. `dirty` is reported up from the edit form;
  // `pending` is the queued action shown behind the inline discard bar.
  const [dirty, setDirty] = useState(false);
  const [pending, setPending] = useState<null | (() => void)>(null);

  // Register the central close guard while the draft is dirty. The drawer ×,
  // Escape and outside-click all route through requestCloseOverlay(), which
  // consults this guard: we queue the close and veto so the discard bar shows.
  // Cleared when clean and on unmount.
  useEffect(() => {
    if (dirty) {
      useUiStore.getState().setCloseGuard(() => {
        setPending(() => () => useUiStore.getState().closeOverlay());
        return false;
      });
    } else {
      useUiStore.getState().setCloseGuard(null);
    }
    return () => useUiStore.getState().setCloseGuard(null);
  }, [dirty]);

  // The drawer × routes through the guarded close path, same as Esc/outside.
  const requestClose = () => useUiStore.getState().requestCloseOverlay();

  // Switching to another user via a follow chip is not a close, so it bypasses
  // the central guard — queue it locally when the draft is dirty.
  const requestSelect = (id: number) => {
    const go = () => useUiStore.getState().select(id, { inspect: true });
    if (dirty) setPending(() => go);
    else go();
  };

  if (selectedUserId === null) return null;

  return (
    <InspectorBody
      key={selectedUserId}
      userId={selectedUserId}
      onClose={requestClose}
      onSelectUser={requestSelect}
      onDirtyChange={setDirty}
      guard={
        pending ? (
          <DiscardBar
            onDiscard={() => {
              const run = pending;
              useUiStore.getState().setCloseGuard(null);
              setPending(null);
              setDirty(false);
              run();
            }}
            onKeep={() => setPending(null)}
          />
        ) : null
      }
    />
  );
}

function DiscardBar({ onDiscard, onKeep }: { onDiscard: () => void; onKeep: () => void }) {
  return (
    <div className="ui-discard-bar" role="alert">
      <span>Discard unsaved changes?</span>
      <div className="ui-discard-actions">
        <button className="btn btn-ghost" onClick={onKeep}>
          Keep editing
        </button>
        <button className="btn btn-danger" onClick={onDiscard}>
          Discard
        </button>
      </div>
    </div>
  );
}

interface InspectorBodyProps {
  userId: number;
  onClose: () => void;
  onSelectUser: (id: number) => void;
  onDirtyChange: (dirty: boolean) => void;
  guard: React.ReactNode;
}

function InspectorBody({ userId, onClose, onSelectUser, onDirtyChange, guard }: InspectorBodyProps) {
  const { data: detail, isLoading, isError, error } = useQuery({
    queryKey: keys.users.detail(userId),
    queryFn: () => getUser(userId),
  });

  const title = detail?.nickname || detail?.name || (detail ? `User ${detail.id}` : 'User');

  return (
    <Drawer title={title} width={460} onClose={onClose} footer={guard}>
      {isLoading && <div className="ui-loading">Loading…</div>}
      {isError && (
        <div className="ui-error">Failed to load user: {(error as Error)?.message ?? 'unknown error'}</div>
      )}
      {detail && (
        <div className="ui-sections">
          <InspectorHeader detail={detail} />
          <UserForm key={detail.id} initial={detail} onDirtyChange={onDirtyChange} />
          <BooleanToggles detail={detail} />
          <FollowGroup
            title="Followers"
            edges={detail.followers}
            emptyText="No followers."
            currentId={detail.id}
            direction="followers"
            onSelectUser={onSelectUser}
          />
          <FollowGroup
            title="Following"
            edges={detail.following}
            emptyText="Not following anyone."
            currentId={detail.id}
            direction="following"
            onSelectUser={onSelectUser}
          />
          <DangerZone userId={detail.id} />
        </div>
      )}
    </Drawer>
  );
}

// ----------------------------------------------------------------------------
// Header + live presence leaf
// ----------------------------------------------------------------------------

function InspectorHeader({ detail }: { detail: AdminUserDetail }) {
  const navigate = useNavigate();
  const initial = (detail.nickname || detail.name || detail.email || '?').charAt(0).toUpperCase();

  const showOnMap = () => {
    useUiStore.getState().select(detail.id, { focus: true });
    navigate('/map');
  };

  return (
    <header className="ui-header">
      {detail.profile_pic ? (
        <img className="ui-avatar" src={detail.profile_pic} alt="" />
      ) : (
        <span className="ui-avatar is-empty" aria-hidden>
          {initial}
        </span>
      )}
      <div className="ui-header-main">
        <div className="ui-header-name">{detail.nickname || detail.name || `User ${detail.id}`}</div>
        <PresenceLine userId={detail.id} />
      </div>
      <button className="btn" onClick={showOnMap} title="Focus on the live map">
        Show on map
      </button>
    </header>
  );
}

function relativeTime(epochMs: number): string {
  if (!epochMs) return 'unknown';
  const diff = Date.now() - epochMs;
  if (diff < 60_000) return 'just now';
  const mins = Math.floor(diff / 60_000);
  if (mins < 60) return `${mins}m ago`;
  const hrs = Math.floor(mins / 60);
  if (hrs < 24) return `${hrs}h ago`;
  return `${Math.floor(hrs / 24)}d ago`;
}

/** Leaf realtime subscriber — the only realtime read in the inspector. */
function PresenceLine({ userId }: { userId: number }) {
  const presence = useRealtime((s) => s.getUser(userId));
  if (!presence) {
    return <div className="ui-presence none">no live location</div>;
  }
  const at = presence.venueName ? ` · at ${presence.venueName}` : '';
  return (
    <div className={`ui-presence ${presence.status}`}>
      <span className={`presence-dot ${presence.status}`} />
      {presence.status}
      {at} · {relativeTime(presence.lastSeen)}
    </div>
  );
}

// ----------------------------------------------------------------------------
// Edit form (isolated draft — doctrine principle 4)
// ----------------------------------------------------------------------------

const TEXT_FIELDS = [
  'nickname',
  'email',
  'first_name',
  'last_name',
  'phone',
  'instagram_handle',
  'linkedin_handle',
  'employer',
  'bio',
] as const;

type TextField = (typeof TEXT_FIELDS)[number];
type Draft = Record<TextField, string>;

function draftFrom(detail: AdminUserDetail): Draft {
  const d = {} as Draft;
  for (const f of TEXT_FIELDS) d[f] = (detail[f] as string | null) ?? '';
  return d;
}

interface DraftState {
  values: Draft;
  baseline: Draft;
}

type DraftAction =
  | { type: 'set'; field: TextField; value: string }
  | { type: 'reset' }
  | { type: 'rebaseline'; values: Draft };

function draftReducer(state: DraftState, action: DraftAction): DraftState {
  switch (action.type) {
    case 'set':
      return { ...state, values: { ...state.values, [action.field]: action.value } };
    case 'reset':
      return { ...state, values: state.baseline };
    case 'rebaseline':
      return { values: action.values, baseline: action.values };
  }
}

function UserForm({
  initial,
  onDirtyChange,
}: {
  initial: AdminUserDetail;
  onDirtyChange: (dirty: boolean) => void;
}) {
  const queryClient = useQueryClient();
  const base = useMemo(() => draftFrom(initial), [initial]);
  const [state, dispatch] = useReducer(draftReducer, { values: base, baseline: base });

  const changed = useMemo(() => {
    const out: Partial<Record<TextField, string | null>> = {};
    for (const f of TEXT_FIELDS) {
      if (state.values[f] !== state.baseline[f]) {
        const v = state.values[f].trim();
        out[f] = v === '' ? null : v;
      }
    }
    return out;
  }, [state]);

  const dirty = Object.keys(changed).length > 0;

  // Report dirty state up to the guard.
  useEffect(() => onDirtyChange(dirty), [dirty, onDirtyChange]);

  const save = useMutation({
    mutationFn: (body: AdminUserUpdate) => updateUser(initial.id, body),
    onSuccess: (updated) => {
      queryClient.setQueryData(keys.users.detail(initial.id), updated);
      dispatch({ type: 'rebaseline', values: draftFrom(updated) });
    },
    onSettled: () => {
      void queryClient.invalidateQueries({ queryKey: keys.users.detail(initial.id) });
      void queryClient.invalidateQueries({ queryKey: keys.users.lists() });
    },
  });

  const set = (field: TextField) => (e: React.ChangeEvent<HTMLInputElement | HTMLTextAreaElement>) =>
    dispatch({ type: 'set', field, value: e.target.value });

  return (
    <section className="ui-block">
      <h3 className="ui-block-title">Profile</h3>
      <div className="ui-form-grid">
        <Field label="Nickname">
          <input value={state.values.nickname} onChange={set('nickname')} />
        </Field>
        <Field label="Email">
          <input value={state.values.email} onChange={set('email')} />
        </Field>
        <Field label="First name">
          <input value={state.values.first_name} onChange={set('first_name')} />
        </Field>
        <Field label="Last name">
          <input value={state.values.last_name} onChange={set('last_name')} />
        </Field>
        <Field label="Phone">
          <input value={state.values.phone} onChange={set('phone')} />
        </Field>
        <Field label="Instagram">
          <input value={state.values.instagram_handle} onChange={set('instagram_handle')} />
        </Field>
        <Field label="LinkedIn">
          <input value={state.values.linkedin_handle} onChange={set('linkedin_handle')} />
        </Field>
        <Field label="Employer">
          <input value={state.values.employer} onChange={set('employer')} />
        </Field>
      </div>
      <Field label="Bio">
        <textarea rows={3} value={state.values.bio} onChange={set('bio')} />
      </Field>

      {save.isError && (
        <div className="ui-error">Save failed: {(save.error as Error)?.message ?? 'unknown error'}</div>
      )}

      <div className="ui-form-actions">
        <button
          className="btn btn-ghost"
          disabled={!dirty || save.isPending}
          onClick={() => dispatch({ type: 'reset' })}
        >
          Cancel
        </button>
        <button
          className="btn btn-primary"
          disabled={!dirty || save.isPending}
          onClick={() => save.mutate(changed as AdminUserUpdate)}
        >
          {save.isPending ? 'Saving…' : 'Save'}
        </button>
      </div>
    </section>
  );
}

// ----------------------------------------------------------------------------
// Boolean toggles (optimistic, outside the draft)
// ----------------------------------------------------------------------------

const TOGGLES: { field: keyof AdminUserUpdate; label: string; hint: string }[] = [
  { field: 'is_active', label: 'Active', hint: 'Account enabled' },
  { field: 'is_admin', label: 'Admin', hint: 'Full admin access' },
  { field: 'can_post', label: 'Can post', hint: 'May create bounces' },
  { field: 'is_private', label: 'Private', hint: 'Private profile' },
  { field: 'instagram_verified', label: 'IG verified', hint: 'Instagram verified' },
];

function BooleanToggles({ detail }: { detail: AdminUserDetail }) {
  const queryClient = useQueryClient();
  const key = keys.users.detail(detail.id);

  const toggle = useMutation({
    mutationFn: ({ field, value }: { field: keyof AdminUserUpdate; value: boolean }) =>
      updateUser(detail.id, { [field]: value } as AdminUserUpdate),
    onMutate: async ({ field, value }) => {
      await queryClient.cancelQueries({ queryKey: key });
      const prev = queryClient.getQueryData<AdminUserDetail>(key);
      if (prev) queryClient.setQueryData<AdminUserDetail>(key, { ...prev, [field]: value });
      return { prev };
    },
    onError: (_e, _v, ctx) => {
      if (ctx?.prev) queryClient.setQueryData(key, ctx.prev);
    },
    onSettled: () => {
      void queryClient.invalidateQueries({ queryKey: key });
      void queryClient.invalidateQueries({ queryKey: keys.users.lists() });
    },
  });

  return (
    <section className="ui-block">
      <h3 className="ui-block-title">Permissions & flags</h3>
      <div className="ui-toggles">
        {TOGGLES.map((t) => {
          const value = Boolean(detail[t.field as keyof AdminUserDetail]);
          return (
            <button
              key={t.field}
              type="button"
              className={`ui-toggle ${value ? 'is-on' : ''}`}
              title={t.hint}
              onClick={() => toggle.mutate({ field: t.field, value: !value })}
            >
              <span className="ui-toggle-track">
                <span className="ui-toggle-thumb" />
              </span>
              <span className="ui-toggle-label">{t.label}</span>
            </button>
          );
        })}
      </div>
    </section>
  );
}

// ----------------------------------------------------------------------------
// Follower / following management
// ----------------------------------------------------------------------------

function FollowGroup({
  title,
  edges,
  emptyText,
  currentId,
  direction,
  onSelectUser,
}: {
  title: string;
  edges: FollowEdge[];
  emptyText: string;
  currentId: number;
  direction: 'followers' | 'following';
  onSelectUser: (id: number) => void;
}) {
  const queryClient = useQueryClient();
  const key = keys.users.detail(currentId);
  const arrayField: 'followers' | 'following' = direction;

  const invalidateAround = (otherId: number) => {
    void queryClient.invalidateQueries({ queryKey: key });
    void queryClient.invalidateQueries({ queryKey: keys.follows.lists() });
    void queryClient.invalidateQueries({ queryKey: keys.users.detail(otherId) });
    void queryClient.invalidateQueries({ queryKey: keys.users.lists() });
  };

  const remove = useMutation({
    mutationFn: ({ followId }: { followId: number; otherId: number }) => deleteFollow(followId),
    onMutate: async ({ followId }) => {
      await queryClient.cancelQueries({ queryKey: key });
      const prev = queryClient.getQueryData<AdminUserDetail>(key);
      if (prev) {
        queryClient.setQueryData<AdminUserDetail>(key, {
          ...prev,
          [arrayField]: prev[arrayField].filter((e) => e.follow_id !== followId),
        });
      }
      return { prev };
    },
    onError: (_e, _v, ctx) => {
      if (ctx?.prev) queryClient.setQueryData(key, ctx.prev);
    },
    onSettled: (_d, _e, vars) => invalidateAround(vars.otherId),
  });

  const add = useMutation({
    mutationFn: (picked: UserSummary) =>
      createFollow(
        direction === 'followers'
          ? { follower_id: picked.id, following_id: currentId }
          : { follower_id: currentId, following_id: picked.id },
      ),
    onMutate: async (picked) => {
      await queryClient.cancelQueries({ queryKey: key });
      const prev = queryClient.getQueryData<AdminUserDetail>(key);
      if (prev) {
        const optimistic: FollowEdge = {
          follow_id: -Date.now(), // temporary negative id until refetch
          user: picked,
          created_at: new Date().toISOString(),
          is_sharing_location: false,
          close_friend_status: 'none',
        };
        queryClient.setQueryData<AdminUserDetail>(key, {
          ...prev,
          [arrayField]: [optimistic, ...prev[arrayField]],
        });
      }
      return { prev };
    },
    onError: (_e, _v, ctx) => {
      if (ctx?.prev) queryClient.setQueryData(key, ctx.prev);
    },
    onSettled: (_d, _e, picked) => invalidateAround(picked.id),
  });

  const excludeIds = useMemo(
    () => new Set<number>([currentId, ...edges.map((e) => e.user.id)]),
    [currentId, edges],
  );

  return (
    <section className="ui-block">
      <h3 className="ui-block-title">
        {title} <span className="ui-count">{edges.length}</span>
      </h3>
      <div className="ui-chips">
        {edges.length === 0 && <div className="ui-empty">{emptyText}</div>}
        {edges.map((edge) => (
          <FollowChip
            key={edge.follow_id}
            edge={edge}
            onOpen={() => onSelectUser(edge.user.id)}
            onRemove={() => remove.mutate({ followId: edge.follow_id, otherId: edge.user.id })}
          />
        ))}
      </div>
      <FollowCombobox excludeIds={excludeIds} onPick={(u) => add.mutate(u)} />
    </section>
  );
}

function FollowChip({
  edge,
  onOpen,
  onRemove,
}: {
  edge: FollowEdge;
  onOpen: () => void;
  onRemove: () => void;
}) {
  const u = edge.user;
  const label = u.nickname || u.name || u.email || `User ${u.id}`;
  const initial = label.charAt(0).toUpperCase();
  return (
    <span className="ui-chip" title={edge.close_friend_status !== 'none' ? `Close friend: ${edge.close_friend_status}` : undefined}>
      <button type="button" className="ui-chip-main" onClick={onOpen}>
        {u.profile_pic ? (
          <img className="ui-chip-avatar" src={u.profile_pic} alt="" />
        ) : (
          <span className="ui-chip-avatar is-empty">{initial}</span>
        )}
        <span className="ui-chip-name">{label}</span>
        {edge.is_sharing_location && <span className="ui-chip-loc" title="Sharing location">◉</span>}
      </button>
      <button type="button" className="ui-chip-x" onClick={onRemove} aria-label={`Remove ${label}`}>
        ×
      </button>
    </span>
  );
}

// ----------------------------------------------------------------------------
// Danger zone
// ----------------------------------------------------------------------------

function DangerZone({ userId }: { userId: number }) {
  const queryClient = useQueryClient();
  const del = useMutation({
    mutationFn: () => deleteUser(userId),
    onSuccess: () => {
      useUiStore.getState().select(null);
      useUiStore.getState().closeOverlay();
      void queryClient.invalidateQueries({ queryKey: keys.users.lists() });
      queryClient.removeQueries({ queryKey: keys.users.detail(userId) });
    },
  });

  return (
    <section className="ui-block ui-danger">
      <h3 className="ui-block-title">Danger zone</h3>
      {del.isError && (
        <div className="ui-error">Delete failed: {(del.error as Error)?.message ?? 'unknown error'}</div>
      )}
      <div className="ui-danger-row">
        <div>
          <div className="ui-danger-label">Delete this user</div>
          <div className="ui-danger-hint">
            Removes the account and its follows, check-ins and bounces. Cannot be undone.
          </div>
        </div>
        <ConfirmButton
          label="Delete user"
          confirmLabel="Really delete?"
          disabled={del.isPending}
          onConfirm={() => del.mutate()}
        />
      </div>
    </section>
  );
}
