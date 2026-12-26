import React from 'react';
import SourceReferences from './SourceReferences';

function renderFormattedText(text) {
  const lines = String(text || '').split('\n').filter((l) => l.trim().length > 0);
  const blocks = [];
  let currentBullets = [];

  const flushBullets = (keyPrefix) => {
    if (currentBullets.length > 0) {
      blocks.push(
        <ul key={`${keyPrefix}_ul`}>
          {currentBullets.map((item, idx) => (
            <li key={idx}>{item}</li>
          ))}
        </ul>
      );
      currentBullets = [];
    }
  };

  lines.forEach((line, idx) => {
    const trimmed = line.trim();
    if (/^[•\-\*]\s+/.test(trimmed)) {
      currentBullets.push(trimmed.replace(/^[•\-\*]\s+/, ''));
    } else {
      flushBullets(`p${idx}`);
      blocks.push(<p key={`p${idx}`}>{trimmed}</p>);
    }
  });
  flushBullets('end');
  return blocks;
}

export default function ChatMessage({ message }) {
  if (message.role === 'user') {
    return (
      <div className="message-row message-row-user">
        <div className="message-bubble bubble-user">
          {message.content}
        </div>
      </div>
    );
  }

  const confPct = Math.round((message.confidence || 0) * 100);
  const wasRewritten =
    message.standaloneQuery &&
    message.originalQuestion &&
    message.standaloneQuery.trim().toLowerCase() !== message.originalQuestion.trim().toLowerCase();

  return (
    <div className="message-row">
      <div className="avatar" aria-hidden="true">FB</div>
      <article className="message-bubble bubble-assistant">
        <div className="assistant-meta-row">
          <span
            className={`ground-badge ${message.grounded ? 'ground-yes' : 'ground-no'}`}
          >
            {message.grounded ? '✓ Grounded in Policy' : '⚠ Insufficient Context'}
          </span>

          {message.grounded && (
            <span className="meta-chip" title="Top retrieved chunk relevance score">
              {confPct}% relevance
            </span>
          )}

          {typeof message.latencyMs === 'number' && (
            <span className="meta-chip">{Math.round(message.latencyMs)} ms</span>
          )}

          {message.cached && (
            <span className="meta-chip" title="Served from TTL query cache">
              cached
            </span>
          )}

          {message.llmProvider && (
            <span className="meta-chip" title="Generation engine">
              {message.llmProvider.replace('extractive_fallback', 'extractive-grounded')}
            </span>
          )}
        </div>

        {wasRewritten && (
          <p className="rewritten-note">
            <strong>Follow-up resolved for retrieval:</strong> {message.standaloneQuery}
          </p>
        )}

        <div className="answer-body">
          {renderFormattedText(message.content)}
        </div>

        {message.grounded && message.sources && message.sources.length > 0 && (
          <SourceReferences sources={message.sources} />
        )}
      </article>
    </div>
  );
}
