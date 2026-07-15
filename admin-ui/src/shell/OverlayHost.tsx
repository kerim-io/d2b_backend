// Portal overlays (doctrine principle 5): inspector / create / bounce-editor
// render as right-hand drawers into #overlay-root. NO blocking scrim — the
// section behind keeps rendering and streaming. Close on Escape or a pointer
// press outside the drawer subtree.

import { Suspense, lazy, useEffect, useRef } from 'react';
import { createPortal } from 'react-dom';
import { useUiStore } from '../stores/ui';

const UserInspector = lazy(() => import('../widgets/user-inspector'));
const UserCreate = lazy(() => import('../widgets/user-create'));
const BounceEditor = lazy(() => import('../widgets/bounces/BounceEditor'));

export default function OverlayHost() {
  const overlay = useUiStore((s) => s.overlay);
  const requestClose = useUiStore((s) => s.requestCloseOverlay);
  const drawerRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (!overlay) return;

    // All close paths go through requestCloseOverlay so an unsaved-changes guard
    // registered by the overlay content can veto (and show its own discard UI).
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') requestClose();
    };
    const onDown = (e: PointerEvent) => {
      if (drawerRef.current && !drawerRef.current.contains(e.target as Node)) requestClose();
    };

    document.addEventListener('keydown', onKey);
    // Defer the outside-press listener a tick so the very click that opened the
    // overlay doesn't immediately close it.
    const id = window.setTimeout(() => document.addEventListener('pointerdown', onDown), 0);

    return () => {
      window.clearTimeout(id);
      document.removeEventListener('keydown', onKey);
      document.removeEventListener('pointerdown', onDown);
    };
  }, [overlay, requestClose]);

  const root = document.getElementById('overlay-root');
  if (!overlay || !root) return null;

  return createPortal(
    <div className="overlay-drawer-wrap" ref={drawerRef}>
      <Suspense fallback={null}>
        {overlay.kind === 'user-inspector' && <UserInspector />}
        {overlay.kind === 'user-create' && <UserCreate />}
        {overlay.kind === 'bounce-editor' && (
          <BounceEditor bounceId={overlay.bounceId} onClose={requestClose} />
        )}
      </Suspense>
    </div>,
    root,
  );
}
