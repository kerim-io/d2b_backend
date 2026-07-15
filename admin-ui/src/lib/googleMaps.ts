// ============================================================================
// Singleton Google Maps JS loader. The key comes from GET /admin/api/config so
// the built index.html stays a pure artifact. Loads the `marker` library for
// AdvancedMarkerElement. Idempotent: concurrent callers share one promise, and
// a failure resets the promise so the next call retries cleanly.
// ============================================================================

import { api } from '../api/client';
import type { AdminConfig } from '../api/types';

const CALLBACK_NAME = '__gmapsReady';

let loadPromise: Promise<typeof google.maps> | null = null;

export function loadGoogleMaps(): Promise<typeof google.maps> {
  if (loadPromise) return loadPromise;

  // Already present (e.g. a prior load, or Vite HMR re-mount). Read through a
  // cast — at runtime the namespace may be absent, which the global type denies.
  const existing = (window as unknown as { google?: { maps?: typeof google.maps } }).google;
  if (existing?.maps) {
    loadPromise = Promise.resolve(existing.maps);
    return loadPromise;
  }

  loadPromise = (async () => {
    const config = await api.get<AdminConfig>('/admin/api/config');
    if (!config.google_maps_api_key) {
      throw new Error('Google Maps API key is not configured');
    }

    await new Promise<void>((resolve, reject) => {
      const win = window as unknown as Record<string, unknown>;
      const cleanup = () => {
        delete win[CALLBACK_NAME];
      };

      win[CALLBACK_NAME] = () => {
        cleanup();
        resolve();
      };

      const params = new URLSearchParams({
        key: config.google_maps_api_key,
        libraries: 'marker',
        loading: 'async',
        callback: CALLBACK_NAME,
      });
      const script = document.createElement('script');
      script.src = `https://maps.googleapis.com/maps/api/js?${params}`;
      script.async = true;
      script.onerror = () => {
        cleanup();
        script.remove();
        reject(new Error('Google Maps failed to load'));
      };
      document.head.appendChild(script);
    });

    return google.maps;
  })();

  loadPromise.catch(() => {
    loadPromise = null; // allow a fresh retry after any failure
  });

  return loadPromise;
}
