// User create — drawer content rendered by OverlayHost when overlay.kind ===
// 'user-create'. Local-only form state; on success it swaps the overlay to the
// inspector for the newly created user.

import { useEffect, useState } from 'react';
import { useMutation, useQueryClient } from '@tanstack/react-query';
import { Drawer, Field } from '../../lib/ui';
import { keys } from '../../api/keys';
import { createUser } from '../../api/users';
import type { AdminUserCreate } from '../../api/types';
import { useUiStore } from '../../stores/ui';
import './user-create.css';

interface FormState {
  nickname: string;
  email: string;
  first_name: string;
  last_name: string;
  phone: string;
  instagram_handle: string;
  linkedin_handle: string;
  employer: string;
  bio: string;
  is_active: boolean;
  is_admin: boolean;
  can_post: boolean;
  is_private: boolean;
}

const INITIAL: FormState = {
  nickname: '',
  email: '',
  first_name: '',
  last_name: '',
  phone: '',
  instagram_handle: '',
  linkedin_handle: '',
  employer: '',
  bio: '',
  is_active: true,
  is_admin: false,
  can_post: false,
  is_private: false,
};

const CHECKBOXES: { field: keyof FormState; label: string }[] = [
  { field: 'is_active', label: 'Active' },
  { field: 'can_post', label: 'Can post bounces' },
  { field: 'is_private', label: 'Private profile' },
  { field: 'is_admin', label: 'Administrator' },
];

function buildPayload(form: FormState): AdminUserCreate {
  const text = (v: string) => {
    const t = v.trim();
    return t === '' ? undefined : t;
  };
  return {
    nickname: text(form.nickname),
    email: text(form.email),
    first_name: text(form.first_name),
    last_name: text(form.last_name),
    phone: text(form.phone),
    instagram_handle: text(form.instagram_handle),
    linkedin_handle: text(form.linkedin_handle),
    employer: text(form.employer),
    bio: text(form.bio),
    is_active: form.is_active,
    is_admin: form.is_admin,
    can_post: form.can_post,
    is_private: form.is_private,
  };
}

function isDirty(form: FormState): boolean {
  return (Object.keys(INITIAL) as (keyof FormState)[]).some((k) => form[k] !== INITIAL[k]);
}

export default function UserCreate() {
  const queryClient = useQueryClient();
  const [form, setForm] = useState<FormState>(INITIAL);
  const [askDiscard, setAskDiscard] = useState(false);

  const dirty = isDirty(form);

  // Guard the close paths (× / Esc / outside-click) while anything is typed.
  useEffect(() => {
    if (dirty) {
      useUiStore.getState().setCloseGuard(() => {
        setAskDiscard(true);
        return false;
      });
    } else {
      useUiStore.getState().setCloseGuard(null);
    }
    return () => useUiStore.getState().setCloseGuard(null);
  }, [dirty]);

  const requestClose = () => useUiStore.getState().requestCloseOverlay();

  const set =
    (field: keyof FormState) =>
    (e: React.ChangeEvent<HTMLInputElement | HTMLTextAreaElement>) =>
      setForm((f) => ({ ...f, [field]: e.target.value }));

  const toggle = (field: keyof FormState) => (e: React.ChangeEvent<HTMLInputElement>) =>
    setForm((f) => ({ ...f, [field]: e.target.checked }));

  const create = useMutation({
    mutationFn: () => createUser(buildPayload(form)),
    onSuccess: (user) => {
      // Clear the guard so the create→inspector overlay swap isn't vetoed.
      useUiStore.getState().setCloseGuard(null);
      void queryClient.invalidateQueries({ queryKey: keys.users.lists() });
      // Swaps the overlay from create → inspector for the new user.
      useUiStore.getState().select(user.id, { inspect: true });
    },
  });

  const canCreate = form.nickname.trim() !== '' || form.email.trim() !== '';

  const footer = askDiscard ? (
    <div className="ui-discard-bar" role="alert">
      <span>Discard this new user?</span>
      <div className="ui-discard-actions">
        <button className="btn btn-ghost" onClick={() => setAskDiscard(false)}>
          Keep editing
        </button>
        <button
          className="btn btn-danger"
          onClick={() => {
            useUiStore.getState().setCloseGuard(null);
            setAskDiscard(false);
            useUiStore.getState().closeOverlay();
          }}
        >
          Discard
        </button>
      </div>
    </div>
  ) : (
    <>
      <button className="btn btn-ghost" onClick={requestClose} disabled={create.isPending}>
        Cancel
      </button>
      <button
        className="btn btn-primary"
        onClick={() => create.mutate()}
        disabled={!canCreate || create.isPending}
        title={canCreate ? undefined : 'Provide at least a nickname or email'}
      >
        {create.isPending ? 'Creating…' : 'Create user'}
      </button>
    </>
  );

  return (
    <Drawer title="New user" width={460} onClose={requestClose} footer={footer}>
      <div className="uc-body">
        {create.isError && (
          <div className="uc-error">
            Create failed: {(create.error as Error)?.message ?? 'unknown error'}
          </div>
        )}

        <div className="uc-grid">
          <Field label="Nickname">
            <input value={form.nickname} onChange={set('nickname')} autoFocus />
          </Field>
          <Field label="Email">
            <input value={form.email} onChange={set('email')} />
          </Field>
          <Field label="First name">
            <input value={form.first_name} onChange={set('first_name')} />
          </Field>
          <Field label="Last name">
            <input value={form.last_name} onChange={set('last_name')} />
          </Field>
          <Field label="Phone">
            <input value={form.phone} onChange={set('phone')} />
          </Field>
          <Field label="Instagram">
            <input value={form.instagram_handle} onChange={set('instagram_handle')} />
          </Field>
          <Field label="LinkedIn">
            <input value={form.linkedin_handle} onChange={set('linkedin_handle')} />
          </Field>
          <Field label="Employer">
            <input value={form.employer} onChange={set('employer')} />
          </Field>
        </div>

        <Field label="Bio">
          <textarea rows={3} value={form.bio} onChange={set('bio')} />
        </Field>

        <div className="uc-checks">
          {CHECKBOXES.map((c) => (
            <label key={c.field} className="uc-check">
              <input
                type="checkbox"
                checked={form[c.field] as boolean}
                onChange={toggle(c.field)}
              />
              <span>{c.label}</span>
            </label>
          ))}
        </div>
      </div>
    </Drawer>
  );
}
