import { useState } from 'react';
import { useQuery, useMutation, useQueryClient } from '@tanstack/react-query';
import { keys } from '../../api/keys';
import { getBounce, updateBounce, deleteBounce } from '../../api/bounces';
import type { BounceDetail, BounceUpdate } from '../../api/types';
import { Drawer, Field, ConfirmButton } from '../../lib/ui';
import { UserCell, Badge, fmtWhen, ErrorNote } from '../_cells/cells';
import './bounces.css';

interface Props {
  bounceId: number;
  onClose: () => void;
}

/** Rendered by the shell's OverlayHost with explicit {bounceId, onClose} props. */
export default function BounceEditor({ bounceId, onClose }: Props) {
  // Keyed remount guarantees the edit draft resets when the target changes.
  return <BounceEditorInner key={bounceId} id={bounceId} onClose={onClose} />;
}

function BounceEditorInner({ id, onClose }: { id: number; onClose: () => void }) {
  const qc = useQueryClient();
  const { data, isLoading, error } = useQuery({
    queryKey: keys.bounces.detail(id),
    queryFn: () => getBounce(id),
  });

  return (
    <Drawer title={data ? data.venue_name : `Bounce #${id}`} onClose={onClose}>
      {error ? (
        <ErrorNote error={error} />
      ) : isLoading || !data ? (
        <div className="sc-dim">Loading…</div>
      ) : (
        <BounceForm detail={data} onClose={onClose} qc={qc} />
      )}
    </Drawer>
  );
}

function BounceForm({
  detail,
  onClose,
  qc,
}: {
  detail: BounceDetail;
  onClose: () => void;
  qc: ReturnType<typeof useQueryClient>;
}) {
  const [venueName, setVenueName] = useState(detail.venue_name);
  const [status, setStatus] = useState(detail.status);
  const [isPublic, setIsPublic] = useState(detail.is_public);
  const [isNow, setIsNow] = useState(detail.is_now);

  const invalidate = () => {
    qc.invalidateQueries({ queryKey: keys.bounces.detail(detail.id) });
    qc.invalidateQueries({ queryKey: keys.bounces.lists() });
  };

  const save = useMutation({
    mutationFn: () => {
      const body: BounceUpdate = {};
      if (venueName !== detail.venue_name) body.venue_name = venueName;
      if (status !== detail.status) body.status = status;
      if (isPublic !== detail.is_public) body.is_public = isPublic;
      if (isNow !== detail.is_now) body.is_now = isNow;
      return updateBounce(detail.id, body);
    },
    onSettled: invalidate,
  });

  const remove = useMutation({
    mutationFn: () => deleteBounce(detail.id),
    onSettled: () => qc.invalidateQueries({ queryKey: keys.bounces.lists() }),
    onSuccess: onClose,
  });

  const dirty =
    venueName !== detail.venue_name ||
    status !== detail.status ||
    isPublic !== detail.is_public ||
    isNow !== detail.is_now;

  return (
    <div className="bounce-editor">
      {save.error && <ErrorNote error={save.error} />}

      <Field label="Venue name">
        <input value={venueName} onChange={(e) => setVenueName(e.target.value)} />
      </Field>

      <Field label="Status">
        <select value={status} onChange={(e) => setStatus(e.target.value)}>
          <option value="active">active</option>
          <option value="archived">archived</option>
        </select>
      </Field>

      <label className="bounce-check">
        <input type="checkbox" checked={isPublic} onChange={(e) => setIsPublic(e.target.checked)} />
        Public
      </label>
      <label className="bounce-check">
        <input type="checkbox" checked={isNow} onChange={(e) => setIsNow(e.target.checked)} />
        Happening now
      </label>

      <div className="bounce-editor-actions">
        <button
          className="btn btn-primary btn-sm"
          disabled={!dirty || save.isPending}
          onClick={() => save.mutate()}
        >
          {save.isPending ? 'Saving…' : 'Save changes'}
        </button>
      </div>

      <section className="bounce-section">
        <h3 className="bounce-section-title">Invites ({detail.invites.length})</h3>
        {detail.invites.length === 0 ? (
          <div className="sc-dim">No invites.</div>
        ) : (
          <ul className="bounce-people">
            {detail.invites.map((inv) => (
              <li key={inv.id}>
                <UserCell user={inv.user} />
                <Badge tone={inv.status === 'accepted' ? 'live' : inv.status === 'declined' ? 'danger' : 'muted'}>
                  {inv.status}
                </Badge>
              </li>
            ))}
          </ul>
        )}
      </section>

      <section className="bounce-section">
        <h3 className="bounce-section-title">Attendees ({detail.attendees.length})</h3>
        {detail.attendees.length === 0 ? (
          <div className="sc-dim">No attendees.</div>
        ) : (
          <ul className="bounce-people">
            {detail.attendees.map((att) => (
              <li key={att.id}>
                <UserCell user={att.user} />
                <span className="sc-dim">joined {fmtWhen(att.joined_at)}</span>
              </li>
            ))}
          </ul>
        )}
      </section>

      <section className="bounce-danger">
        <h3 className="bounce-section-title">Danger zone</h3>
        {remove.error && <ErrorNote error={remove.error} />}
        <ConfirmButton
          label="Delete bounce"
          confirmLabel="Delete — confirm?"
          disabled={remove.isPending}
          onConfirm={() => remove.mutate()}
        />
      </section>
    </div>
  );
}
