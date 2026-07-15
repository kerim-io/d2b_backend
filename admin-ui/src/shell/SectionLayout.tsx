// Renders a section's slots onto a layout grid. Slot areas map to regions:
//   tiles → responsive auto-fill grid (dashboard KPIs)
//   full  → single full-height region (the live map fills it)
//   main/side → two-column split (reserved for future sections)
// Every slot is mounted inside its own WidgetFrame.

import type { Section, Slot } from './sections';
import WidgetFrame from './WidgetFrame';

export default function SectionLayout({ section }: { section: Section }) {
  const tiles = section.slots.filter((s) => s.area === 'tiles');
  const full = section.slots.filter((s) => s.area === 'full');
  const main = section.slots.filter((s) => s.area === 'main');
  const side = section.slots.filter((s) => s.area === 'side');

  // A full-height section (map) must not page-scroll; scrolling sections pad + scroll.
  const isFull = full.length > 0;

  return (
    <div className={`section-layout ${isFull ? 'is-full' : 'is-scroll'}`}>
      {tiles.length > 0 && (
        <div className="section-tiles">
          {tiles.map((slot) => (
            <SlotFrame key={slot.widget} slot={slot} />
          ))}
        </div>
      )}

      {isFull &&
        full.map((slot) => (
          <div key={slot.widget} className="section-full">
            <SlotFrame slot={slot} />
          </div>
        ))}

      {(main.length > 0 || side.length > 0) && (
        <div className="section-split">
          <div className="split-main">
            {main.map((slot) => (
              <SlotFrame key={slot.widget} slot={slot} />
            ))}
          </div>
          <div className="split-side">
            {side.map((slot) => (
              <SlotFrame key={slot.widget} slot={slot} />
            ))}
          </div>
        </div>
      )}
    </div>
  );
}

function SlotFrame({ slot }: { slot: Slot }) {
  return <WidgetFrame widget={slot.widget} />;
}
