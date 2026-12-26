import React, { useState } from 'react';

export default function SourceReferences({ sources }) {
  const [expandedIdx, setExpandedIdx] = useState(null);

  if (!sources || sources.length === 0) return null;

  return (
    <div className="sources-wrap">
      <div className="sources-header">
        <span className="sources-title">
          Verified Sources ({sources.length})
        </span>
      </div>

      <div className="sources-grid">
        {sources.map((src, idx) => {
          const isOpen = expandedIdx === idx;
          const pct = Math.round((src.relevance_score || 0) * 100);
          return (
            <div key={`${src.document}_${src.page}_${idx}`} className="source-card">
              <button
                type="button"
                className="source-card-btn"
                aria-expanded={isOpen}
                onClick={() => setExpandedIdx(isOpen ? null : idx)}
              >
                <div className="source-card-left">
                  <div className="source-file-line">
                    <span className="source-file">{src.document}</span>
                    <span className="source-page">Page {src.page}</span>
                    {src.chunk_type && (
                      <span className="source-type-tag">{src.chunk_type}</span>
                    )}
                  </div>
                  <span className="source-section">{src.section}</span>
                </div>

                <div className="source-score-wrap">
                  <div className="score-bar" aria-hidden="true">
                    <div className="score-fill" style={{ width: `${pct}%` }} />
                  </div>
                  <span className="score-label">{pct}%</span>
                  <span className="source-chevron" aria-hidden="true">
                    {isOpen ? '▲' : '▼'}
                  </span>
                </div>
              </button>

              {isOpen && (
                <div className="source-details">
                  <p className="source-snippet">{src.snippet}</p>
                  <div className="source-meta-line">
                    <span>Policy: {src.display_category}</span>
                    <span>Effective: {src.effective_date}</span>
                    <span>Cosine: {(src.vector_score ?? 0).toFixed(3)}</span>
                    {src.policy_codes && src.policy_codes.length > 0 && (
                      <span>Codes: {src.policy_codes.join(', ')}</span>
                    )}
                  </div>
                </div>
              )}
            </div>
          );
        })}
      </div>
    </div>
  );
}
