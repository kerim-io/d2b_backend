export default function Placeholder({ name }: { name: string }) {
  return (
    <div className="widget-placeholder">
      <span>{name}</span>
      <small>widget under construction</small>
    </div>
  );
}
