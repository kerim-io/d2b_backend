// Composition root: NavRail + TopBar frame the routed SectionLayout; the
// OverlayHost portals drawers above everything. Chrome is static — it never
// re-renders on realtime ticks (only leaf subscribers do).

import { useLocation } from 'react-router-dom';
import { sections } from './sections';
import NavRail from './NavRail';
import TopBar from './TopBar';
import SectionLayout from './SectionLayout';
import OverlayHost from './OverlayHost';
import './shell.css';

export default function AppShell() {
  const { pathname } = useLocation();
  const section =
    Object.values(sections).find((s) => s.path === pathname) ?? sections.dashboard;

  return (
    <div className="app-shell">
      <NavRail />
      <TopBar />
      <SectionLayout key={section.path} section={section} />
      <OverlayHost />
    </div>
  );
}
