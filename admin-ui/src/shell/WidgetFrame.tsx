// Per-widget chrome (doctrine principle 1): a crashed or slow widget is
// contained here — its siblings keep rendering and streaming. ErrorBoundary
// wraps Suspense wraps the lazily-loaded widget from the registry.

import React, { Suspense } from 'react';
import { registry, type WidgetType } from './registry';

interface BoundaryProps {
  title: string;
  children: React.ReactNode;
}

interface BoundaryState {
  error: Error | null;
  /** Bumped on retry to force a fresh mount of the subtree. */
  nonce: number;
}

class WidgetErrorBoundary extends React.Component<BoundaryProps, BoundaryState> {
  state: BoundaryState = { error: null, nonce: 0 };

  static getDerivedStateFromError(error: Error): Partial<BoundaryState> {
    return { error };
  }

  componentDidCatch(error: Error, info: React.ErrorInfo) {
    console.error(`[widget:${this.props.title}]`, error, info.componentStack);
  }

  retry = () => this.setState((s) => ({ error: null, nonce: s.nonce + 1 }));

  render() {
    if (this.state.error) {
      return (
        <div className="widget-error" role="alert">
          <div className="widget-error-title">{this.props.title} failed to load</div>
          <div className="widget-error-detail">{this.state.error.message}</div>
          <button className="btn" onClick={this.retry}>
            Retry
          </button>
        </div>
      );
    }
    // Keying the subtree on nonce remounts the lazy widget on retry.
    return <React.Fragment key={this.state.nonce}>{this.props.children}</React.Fragment>;
  }
}

function WidgetSkeleton() {
  return (
    <div className="widget-skeleton" aria-busy>
      <span className="spinner" />
      <span className="widget-skeleton-label">loading</span>
    </div>
  );
}

export default function WidgetFrame({ widget }: { widget: WidgetType }) {
  const def = registry[widget];
  const Widget = def.component;
  return (
    <div className="widget-frame">
      <WidgetErrorBoundary title={def.title}>
        <Suspense fallback={<WidgetSkeleton />}>
          <Widget />
        </Suspense>
      </WidgetErrorBoundary>
    </div>
  );
}
