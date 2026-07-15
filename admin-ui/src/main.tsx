import React from 'react';
import ReactDOM from 'react-dom/client';
import { createBrowserRouter, RouterProvider, Navigate } from 'react-router-dom';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import AppShell from './shell/AppShell';
import { sections } from './shell/sections';
import { realtime } from './stores/realtime';
import { startInvalidationBridge } from './stores/invalidation';
import { useUiStore } from './stores/ui';
import './styles/tokens.css';
import './styles/base.css';

const queryClient = new QueryClient({
  defaultOptions: {
    queries: {
      staleTime: 15_000,
      retry: 1,
      refetchOnWindowFocus: false,
    },
  },
});

// Bridge WS entity events → targeted query-cache invalidation (fe-map owns the
// mapping). Runs for the app's lifetime; unsubscribe is unnecessary.
startInvalidationBridge(queryClient);

const router = createBrowserRouter(
  [
    ...Object.values(sections).map((s) => ({ path: s.path, element: <AppShell /> })),
    { path: '*', element: <Navigate to="/" replace /> },
  ],
  { basename: '/admin' },
);

// Deep-link: hydrate selection from ?user= on boot, then mirror the selection
// back into the query string. Subscribing outside React render keeps the URL in
// sync without coupling it to any component's lifecycle.
function initDeepLink() {
  const url = new URL(window.location.href);
  const initial = url.searchParams.get('user');
  if (initial && /^\d+$/.test(initial)) {
    useUiStore.getState().select(Number(initial), { inspect: true });
  }
  useUiStore.subscribe(
    (s) => s.selectedUserId,
    (id) => {
      const next = new URL(window.location.href);
      if (id == null) next.searchParams.delete('user');
      else next.searchParams.set('user', String(id));
      window.history.replaceState(window.history.state, '', next.toString());
    },
  );
}

initDeepLink();
realtime.start();

ReactDOM.createRoot(document.getElementById('root')!).render(
  <React.StrictMode>
    <QueryClientProvider client={queryClient}>
      <RouterProvider router={router} />
    </QueryClientProvider>
  </React.StrictMode>,
);
