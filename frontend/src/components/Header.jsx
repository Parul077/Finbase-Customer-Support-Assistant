import React from 'react';

export default function Header({
  health,
  backendOffline,
  onToggleSidebar,
  onOpenEval,
  onNewChat,
  hasMessages,
}) {
  const isHealthy = health && health.status === 'healthy' && !backendOffline;

  return (
    <header className="top-header">
      <div className="header-left">
        <button
          type="button"
          className="icon-btn mobile-only"
          onClick={onToggleSidebar}
          aria-label="Toggle knowledge base sidebar"
        >
          <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
            <line x1="3" y1="6" x2="21" y2="6" />
            <line x1="3" y1="12" x2="21" y2="12" />
            <line x1="3" y1="18" x2="21" y2="18" />
          </svg>
        </button>

        <div className="brand">
          <div className="brand-mark" aria-hidden="true">
            <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2">
              <path d="M12 2L4 5v6c0 5.5 3.4 10.6 8 12 4.6-1.4 8-6.5 8-12V5l-8-3z" />
              <path d="M9 12l2 2 4-4" strokeLinecap="round" strokeLinejoin="round" />
            </svg>
          </div>
          <div className="brand-text">
            <span className="brand-name">FinBase Support</span>
            <span className="brand-tagline">AI Knowledge Assistant</span>
          </div>
        </div>
      </div>

      <div className="header-right">
        <div
          className={`status-pill ${isHealthy ? 'status-online' : backendOffline ? 'status-offline' : 'status-init'}`}
          role="status"
          aria-live="polite"
        >
          <span className="status-dot" aria-hidden="true" />
          {backendOffline ? (
            <span>API Offline</span>
          ) : isHealthy ? (
            <span>
              Online · {health.retrieval_mode === 'hybrid' ? 'Hybrid RAG' : 'Vector RAG'} ·{' '}
              {health.total_chunks} chunks
            </span>
          ) : (
            <span>Connecting…</span>
          )}
        </div>

        <button
          type="button"
          className="header-btn"
          onClick={onOpenEval}
        >
          <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
            <path d="M3 3v18h18" strokeLinecap="round" />
            <rect x="7" y="10" width="3" height="7" rx="1" />
            <rect x="12" y="6" width="3" height="11" rx="1" />
            <rect x="17" y="13" width="3" height="4" rx="1" />
          </svg>
          <span className="hide-xs">Eval Metrics</span>
        </button>

        {hasMessages && (
          <button
            type="button"
            className="header-btn header-btn-primary"
            onClick={onNewChat}
          >
            <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2">
              <path d="M12 5v14M5 12h14" strokeLinecap="round" />
            </svg>
            <span className="hide-xs">New Chat</span>
          </button>
        )}
      </div>
    </header>
  );
}
