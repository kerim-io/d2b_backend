// ============================================================================
// Pin DOM builder. Each user's marker DOM is built ONCE here; the map engine
// mutates the retained nodes on updates (never rebuilds). `buildMarker` returns
// the root plus handles to the mutable children; `updateMarker` applies a
// UserPresence to those handles and is shared by build + diff so there is a
// single place that knows how a pin reflects presence.
// ============================================================================

import type { UserPresence } from '../../stores/realtime';

export interface MarkerEls {
  root: HTMLElement;
  img: HTMLImageElement;
  ring: HTMLElement;
  label: HTMLElement;
  venue: HTMLElement;
}

function initialOf(p: UserPresence): string {
  const src = (p.nickname ?? '').trim();
  return src ? src[0]!.toUpperCase() : '?';
}

export function buildMarker(p: UserPresence): MarkerEls {
  const root = document.createElement('div');
  root.className = 'pin';

  const ring = document.createElement('div');
  ring.className = 'pin-ring';

  const avatar = document.createElement('div');
  avatar.className = 'pin-avatar';

  const img = document.createElement('img');
  img.className = 'pin-img';
  img.alt = '';
  img.decoding = 'async';
  // On a broken/missing image, fall back to the initial letter.
  img.addEventListener('error', () => {
    img.style.display = 'none';
    fallback.style.display = '';
  });

  const fallback = document.createElement('span');
  fallback.className = 'pin-fallback';

  avatar.appendChild(img);
  avatar.appendChild(fallback);
  ring.appendChild(avatar);

  const label = document.createElement('div');
  label.className = 'pin-label';

  const venue = document.createElement('div');
  venue.className = 'pin-venue';

  root.appendChild(ring);
  root.appendChild(label);
  root.appendChild(venue);

  const els: MarkerEls = { root, img, ring, label, venue };
  updateMarker(els, p);
  return els;
}

/** Mutate retained pin nodes to reflect `p`. Never rebuilds structure. */
export function updateMarker(els: MarkerEls, p: UserPresence): void {
  const { img, ring, label, venue } = els;

  // Status ring — preserve any selection marker managed on the root separately.
  ring.className = `pin-ring ring-${p.status}`;

  // Avatar: image when we have one, initial-letter fallback otherwise.
  const fallback = img.nextElementSibling as HTMLElement;
  fallback.textContent = initialOf(p);
  if (p.profilePic) {
    if (img.getAttribute('src') !== p.profilePic) img.src = p.profilePic;
    img.style.display = '';
    fallback.style.display = 'none';
  } else {
    img.removeAttribute('src');
    img.style.display = 'none';
    fallback.style.display = '';
  }

  label.textContent = p.nickname ?? '';

  if (p.venueName) {
    venue.textContent = p.venueName;
    venue.style.display = '';
  } else {
    venue.textContent = '';
    venue.style.display = 'none';
  }
}
