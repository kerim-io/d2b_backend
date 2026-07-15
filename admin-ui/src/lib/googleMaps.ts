// ============================================================================
// FROZEN CONTRACT — singleton Google Maps JS loader. fe-map owns the real
// implementation. Key comes from GET /admin/api/config so the built index.html
// stays a pure artifact.
// ============================================================================

import { api } from '../api/client';
import type { AdminConfig } from '../api/types';

let loadPromise: Promise<typeof google.maps> | null = null;

export function loadGoogleMaps(): Promise<typeof google.maps> {
  if (loadPromise) return loadPromise;

  loadPromise = (async () => {
    const config = await api.get<AdminConfig>('/admin/api/config');
    await new Promise<void>((resolve, reject) => {
      const script = document.createElement('script');
      const params = new URLSearchParams({
        key: config.google_maps_api_key,
        libraries: 'marker',
        loading: 'async',
        callback: '__gmapsReady',
      });
      (window as unknown as Record<string, unknown>).__gmapsReady = () => resolve();
      script.src = `https://maps.googleapis.com/maps/api/js?${params}`;
      script.async = true;
      script.onerror = () => reject(new Error('Google Maps failed to load'));
      document.head.appendChild(script);
    });
    return google.maps;
  })();

  loadPromise.catch(() => {
    loadPromise = null; // allow retry
  });

  return loadPromise;
}
