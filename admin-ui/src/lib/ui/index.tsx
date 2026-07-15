// ============================================================================
// FROZEN CONTRACT — shared UI primitive prop shapes. fe-shell owns the real
// implementations below; exported names/props are stable (only optional props
// may be added). PresenceDot remains the ONLY realtime subscriber.
// ============================================================================

import type { ReactNode } from 'react';
import { useRealtime } from '../../stores/realtime';
import type { PresenceStatus } from '../../api/types';

export interface Column<Row> {
  key: string;
  header: ReactNode;
  render: (row: Row) => ReactNode;
  width?: string;
  align?: 'left' | 'right' | 'center';
}

export interface DataTableProps<Row> {
  columns: Column<Row>[];
  rows: Row[];
  rowKey: (row: Row) => string | number;
  onRowClick?: (row: Row) => void;
  selectedKey?: string | number | null;
  loading?: boolean;
  emptyText?: string;
  /** Server-driven pagination */
  page?: number;
  pages?: number;
  total?: number;
  onPageChange?: (page: number) => void;
}

export function DataTable<Row>(props: DataTableProps<Row>) {
  const {
    columns,
    rows,
    rowKey,
    onRowClick,
    selectedKey,
    loading,
    emptyText = 'Nothing here yet.',
    page,
    pages,
    total,
    onPageChange,
  } = props;

  const showSkeleton = loading && rows.length === 0;
  const showEmpty = !loading && rows.length === 0;
  const clickable = Boolean(onRowClick);

  return (
    <div className="data-table-shell">
      <div className="data-table-wrap" data-loading={loading ? '1' : undefined}>
        <table className="data-table">
          <thead>
            <tr>
              {columns.map((c) => (
                <th key={c.key} style={{ width: c.width, textAlign: c.align }}>
                  {c.header}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {showSkeleton &&
              Array.from({ length: 8 }).map((_, i) => (
                <tr key={`sk-${i}`} className="is-skeleton" aria-hidden>
                  {columns.map((c) => (
                    <td key={c.key} style={{ textAlign: c.align }}>
                      <span className="skeleton-bar" />
                    </td>
                  ))}
                </tr>
              ))}

            {!showSkeleton &&
              rows.map((r) => {
                const key = rowKey(r);
                return (
                  <tr
                    key={key}
                    className={selectedKey === key ? 'is-selected' : undefined}
                    data-clickable={clickable ? '1' : undefined}
                    onClick={onRowClick ? () => onRowClick(r) : undefined}
                    tabIndex={clickable ? 0 : undefined}
                    onKeyDown={
                      onRowClick
                        ? (e) => {
                            if (e.key === 'Enter' || e.key === ' ') {
                              e.preventDefault();
                              onRowClick(r);
                            }
                          }
                        : undefined
                    }
                  >
                    {columns.map((c) => (
                      <td key={c.key} style={{ textAlign: c.align }}>
                        {c.render(r)}
                      </td>
                    ))}
                  </tr>
                );
              })}

            {showEmpty && (
              <tr className="is-empty">
                <td colSpan={columns.length}>{emptyText}</td>
              </tr>
            )}
          </tbody>
        </table>
      </div>

      {pages !== undefined && page !== undefined && onPageChange && pages > 1 && (
        <div className="data-table-pager">
          <span className="pager-info">
            Page {page} of {pages}
            {total !== undefined ? ` · ${total.toLocaleString()} total` : ''}
          </span>
          <div className="pager-controls">
            <button
              className="btn btn-ghost"
              disabled={page <= 1 || loading}
              onClick={() => onPageChange(page - 1)}
            >
              ‹ Prev
            </button>
            <button
              className="btn btn-ghost"
              disabled={page >= pages || loading}
              onClick={() => onPageChange(page + 1)}
            >
              Next ›
            </button>
          </div>
        </div>
      )}
    </div>
  );
}

export interface DrawerProps {
  title: ReactNode;
  onClose: () => void;
  children: ReactNode;
  width?: number;
  footer?: ReactNode;
}

export function Drawer({ title, onClose, children, width = 440, footer }: DrawerProps) {
  return (
    <aside className="drawer" style={{ width }} role="dialog" aria-modal="false">
      <header className="drawer-header">
        <h2>{title}</h2>
        <button className="btn btn-ghost drawer-close" onClick={onClose} aria-label="Close">
          ×
        </button>
      </header>
      <div className="drawer-body">{children}</div>
      {footer && <footer className="drawer-footer">{footer}</footer>}
    </aside>
  );
}

export interface StatTileProps {
  label: string;
  value: ReactNode;
  hint?: ReactNode;
  tone?: 'default' | 'live' | 'warn';
}

export function StatTile({ label, value, hint, tone = 'default' }: StatTileProps) {
  return (
    <div className={`stat-tile tone-${tone}`}>
      <div className="stat-value">{value}</div>
      <div className="stat-label">{label}</div>
      {hint && <div className="stat-hint">{hint}</div>}
    </div>
  );
}

export interface FieldProps {
  label: string;
  children: ReactNode;
  hint?: string;
  error?: string;
}

export function Field({ label, children, hint, error }: FieldProps) {
  return (
    <label className="field">
      <span className="field-label">{label}</span>
      {children}
      {hint && !error && <span className="field-hint">{hint}</span>}
      {error && <span className="field-error">{error}</span>}
    </label>
  );
}

/** Live presence indicator — the ONLY sanctioned realtime subscriber inside
 *  tables. Renders a colored dot per user; re-renders only itself on ticks. */
export function PresenceDot({ userId }: { userId: number }) {
  const status = useRealtime((s) => s.getUser(userId)?.status);
  return <span className={`presence-dot ${status ?? 'none'}`} title={status ?? 'no location'} />;
}

export function statusColor(status: PresenceStatus | undefined): string {
  switch (status) {
    case 'live':
      return 'var(--live)';
    case 'recent':
      return 'var(--recent)';
    case 'stale':
      return 'var(--stale)';
    default:
      return 'var(--muted)';
  }
}

export interface ConfirmButtonProps {
  label: string;
  confirmLabel?: string;
  onConfirm: () => void;
  className?: string;
  disabled?: boolean;
}

/** Two-step destructive action button (no window.confirm). */
export function ConfirmButton({
  label,
  confirmLabel = 'Confirm?',
  onConfirm,
  className = 'btn btn-danger',
  disabled,
}: ConfirmButtonProps) {
  return (
    <button
      className={className}
      disabled={disabled}
      onClick={(e) => {
        const el = e.currentTarget;
        if (el.dataset.armed === '1') {
          el.dataset.armed = '';
          el.textContent = label;
          onConfirm();
        } else {
          el.dataset.armed = '1';
          el.textContent = confirmLabel;
          setTimeout(() => {
            if (el.isConnected && el.dataset.armed === '1') {
              el.dataset.armed = '';
              el.textContent = label;
            }
          }, 2500);
        }
      }}
    >
      {label}
    </button>
  );
}

export function Toolbar({ children }: { children: ReactNode }) {
  return <div className="toolbar">{children}</div>;
}
