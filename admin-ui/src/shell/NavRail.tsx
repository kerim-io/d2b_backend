// Left navigation rail. Sections come from the frozen section table; a plain
// <a> logout link leaves the SPA to the server-rendered auth flow.

import { NavLink } from 'react-router-dom';
import { sections } from './sections';

export default function NavRail() {
  return (
    <nav className="nav-rail">
      <div className="nav-brand">
        <span className="nav-brand-dot" />
        <span className="nav-brand-text">Bounce Admin</span>
      </div>

      <div className="nav-links">
        {Object.values(sections).map((s) => (
          <NavLink
            key={s.path}
            to={s.path}
            end={s.path === '/'}
            className={({ isActive }) => `nav-link${isActive ? ' is-active' : ''}`}
          >
            {s.label}
          </NavLink>
        ))}
      </div>

      <a className="nav-link nav-logout" href="/admin/logout">
        Log out
      </a>
    </nav>
  );
}
