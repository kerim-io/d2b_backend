// Minimal bootable shell — fe-shell replaces this with the real
// AppShell/NavRail/TopBar/SectionLayout/WidgetFrame/OverlayHost composition.

import { Suspense } from 'react';
import { NavLink, useLocation } from 'react-router-dom';
import { registry } from './registry';
import { sections } from './sections';

export default function AppShell() {
  const { pathname } = useLocation();
  const section =
    Object.values(sections).find((s) => s.path === pathname) ?? sections.dashboard;

  return (
    <div style={{ display: 'flex', height: '100%' }}>
      <nav style={{ width: 'var(--nav-rail-w)', borderRight: '1px solid var(--border)', padding: 12 }}>
        <h1 style={{ fontSize: 15, marginBottom: 16 }}>Bounce Admin</h1>
        {Object.values(sections).map((s) => (
          <NavLink
            key={s.path}
            to={s.path}
            style={({ isActive }) => ({
              display: 'block',
              padding: '6px 8px',
              borderRadius: 5,
              color: isActive ? 'var(--text)' : 'var(--text-dim)',
              background: isActive ? 'var(--surface-2)' : 'transparent',
            })}
          >
            {s.label}
          </NavLink>
        ))}
      </nav>
      <main style={{ flex: 1, padding: 16, overflow: 'auto' }}>
        {section.slots.map((slot) => {
          const def = registry[slot.widget];
          const Widget = def.component;
          return (
            <Suspense key={slot.widget} fallback={<div className="widget-placeholder">loading…</div>}>
              <Widget />
            </Suspense>
          );
        })}
      </main>
    </div>
  );
}
