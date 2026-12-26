import React from 'react';

const CATEGORY_OPTIONS = [
  { key: null, label: 'All Knowledge Base', short: 'Auto-detect across 6 PDFs' },
  { key: 'fixed_deposits_wealth', label: 'Fixed Deposits & Wealth', short: 'sample_1.pdf' },
  { key: 'payments_upi', label: 'Payments, UPI & Refunds', short: 'sample_2.pdf' },
  { key: 'credit_cards', label: 'Credit Cards', short: 'sample_3.pdf' },
  { key: 'savings_banking', label: 'Savings & Banking', short: 'sample_4.pdf' },
  { key: 'personal_loans', label: 'Personal Loans', short: 'sample_5.pdf' },
  { key: 'kyc_security', label: 'KYC & Security', short: 'sample_6.pdf' },
];

export default function Sidebar({
  open,
  onClose,
  documents,
  selectedCategory,
  onSelectCategory,
  health,
  backendOffline,
  onRetryConnect,
}) {
  const chunkMap = {};
  (documents || []).forEach((d) => {
    chunkMap[d.category] = d.chunk_count;
  });

  return (
    <aside className={`sidebar ${open ? 'sidebar-open' : ''}`} aria-label="Knowledge Base Navigation">
      <div className="sidebar-header mobile-only">
        <span className="sidebar-section-title">Knowledge Base</span>
        <button type="button" className="icon-btn" onClick={onClose} aria-label="Close sidebar">
          ✕
        </button>
      </div>

      <section className="sidebar-section">
        <h2 className="sidebar-section-title">Filter Scope</h2>
        <p className="sidebar-hint">
          Keep on <strong>All</strong> for automatic multi-document retrieval, or scope to one policy.
        </p>
        <ul className="category-list" role="listbox" aria-label="Product category filter">
          {CATEGORY_OPTIONS.map((opt) => {
            const active = selectedCategory === opt.key;
            const count = opt.key ? chunkMap[opt.key] : health?.total_chunks;
            return (
              <li key={opt.key || 'all'}>
                <button
                  type="button"
                  role="option"
                  aria-selected={active}
                  className={`category-item ${active ? 'active' : ''}`}
                  onClick={() => onSelectCategory(opt.key)}
                >
                  <div className="category-item-main">
                    <span className="category-label">{opt.label}</span>
                    <span className="category-sub">{opt.short}</span>
                  </div>
                  {typeof count === 'number' && count > 0 && (
                    <span className="chunk-badge">{count}</span>
                  )}
                </button>
              </li>
            );
          })}
        </ul>
      </section>

      <section className="sidebar-section sidebar-pipeline-card">
        <h2 className="sidebar-section-title">Pipeline Architecture</h2>
        {health && !backendOffline ? (
          <dl className="meta-grid">
            <div>
              <dt>Embeddings</dt>
              <dd title={health.embedding_model}>
                {health.embedding_model.split('/').pop()}
              </dd>
            </div>
            <div>
              <dt>Retriever</dt>
              <dd>{health.retrieval_mode === 'hybrid' ? 'Dense + BM25 RRF' : 'Dense Cosine'}</dd>
            </div>
            <div>
              <dt>Generator</dt>
              <dd className="mono">{health.llm_provider_configured}</dd>
            </div>
            <div>
              <dt>Indexed</dt>
              <dd>
                {health.documents_indexed} PDFs · {health.total_chunks} chunks
              </dd>
            </div>
          </dl>
        ) : (
          <div className="sidebar-offline-box">
            <p className="offline-title">Backend server not running</p>
            <code className="offline-cmd">uvicorn app.main:app --reload</code>
            <button type="button" className="retry-link-btn" onClick={onRetryConnect}>
              ↻ Retry connection
            </button>
          </div>
        )}
      </section>
    </aside>
  );
}
