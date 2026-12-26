import React, { useEffect, useRef, useState } from 'react';
import { fetchEvaluationReport } from '../services/api';

export default function EvaluationModal({ open, onClose }) {
  const dialogRef = useRef(null);
  const [report, setReport] = useState(null);
  const [loading, setLoading] = useState(false);
  const [err, setErr] = useState(null);

  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;

    if (open) {
      if (!dialog.open) dialog.showModal();
      setLoading(true);
      setErr(null);
      fetchEvaluationReport()
        .then((data) => setReport(data))
        .catch((e) => setErr(e?.message || 'Evaluation report unavailable.'))
        .finally(() => setLoading(false));
    } else if (dialog.open) {
      dialog.close();
    }
  }, [open]);

  const handleBackdropClick = (e) => {
    if (e.target === dialogRef.current) {
      onClose();
    }
  };

  const s = report?.primary?.summary;

  return (
    <dialog
      ref={dialogRef}
      className="eval-dialog"
      onCancel={onClose}
      onClick={handleBackdropClick}
      aria-labelledby="eval-dialog-title"
    >
      <div className="dialog-inner">
        <div className="dialog-header">
          <h2 id="eval-dialog-title">RAG Evaluation &amp; Ablation Benchmark</h2>
          <button
            type="button"
            className="icon-btn"
            onClick={onClose}
            aria-label="Close evaluation dialog"
          >
            ✕
          </button>
        </div>

        <div className="dialog-body">
          {loading && <p>Loading measured evaluation metrics…</p>}
          {err && <div className="error-banner">{err}</div>}

          {!loading && !err && s && (
            <>
              <p className="sidebar-hint">
                Evaluated on <strong>{s.total_questions}</strong> real benchmark questions (
                {s.answerable_questions} answerable, {s.unanswerable_questions} out-of-domain)
                across {report.vector_store_chunks} indexed chunks using{' '}
                <code>{s.embedding_model}</code>.
              </p>

              <div className="kpi-grid">
                <div className="kpi-card">
                  <span className="kpi-label">Hit@{s.top_k} (Source PDF)</span>
                  <span className="kpi-value">{(s.hit_at_k * 100).toFixed(1)}%</span>
                </div>
                <div className="kpi-card">
                  <span className="kpi-label">MRR</span>
                  <span className="kpi-value">{s.mrr.toFixed(3)}</span>
                </div>
                <div className="kpi-card">
                  <span className="kpi-label">Citation Accuracy</span>
                  <span className="kpi-value">{(s.citation_accuracy * 100).toFixed(1)}%</span>
                </div>
                <div className="kpi-card">
                  <span className="kpi-label">Fact Coverage</span>
                  <span className="kpi-value">{(s.fact_coverage * 100).toFixed(1)}%</span>
                </div>
                <div className="kpi-card">
                  <span className="kpi-label">Abstention Acc</span>
                  <span className="kpi-value">{(s.abstention_accuracy * 100).toFixed(1)}%</span>
                </div>
                <div className="kpi-card">
                  <span className="kpi-label">Hallucination Rate</span>
                  <span className="kpi-value">{(s.hallucination_rate * 100).toFixed(1)}%</span>
                </div>
              </div>

              {report.ablations && report.ablations.length > 0 && (
                <>
                  <h3 className="sidebar-section-title">Configuration Ablation</h3>
                  <div className="table-scroll">
                    <table className="eval-table">
                      <thead>
                        <tr>
                          <th>Configuration</th>
                          <th>Mode</th>
                          <th>K</th>
                          <th>Hit@K</th>
                          <th>Prec@K</th>
                          <th>MRR</th>
                          <th>Cite Acc</th>
                          <th>Fact Cov</th>
                          <th>Abstain</th>
                          <th>Avg ms</th>
                        </tr>
                      </thead>
                      <tbody>
                        {report.ablations.map((ab) => (
                          <tr key={ab.config_name}>
                            <td className="mono">{ab.config_name}</td>
                            <td>{ab.retrieval_mode}</td>
                            <td>{ab.top_k}</td>
                            <td>{(ab.hit_at_k * 100).toFixed(1)}%</td>
                            <td>{(ab.precision_at_k * 100).toFixed(1)}%</td>
                            <td>{ab.mrr.toFixed(3)}</td>
                            <td>{(ab.citation_accuracy * 100).toFixed(1)}%</td>
                            <td>{(ab.fact_coverage * 100).toFixed(1)}%</td>
                            <td>{(ab.abstention_accuracy * 100).toFixed(1)}%</td>
                            <td>{ab.avg_latency_ms.toFixed(1)}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </>
              )}
            </>
          )}
        </div>
      </div>
    </dialog>
  );
}
