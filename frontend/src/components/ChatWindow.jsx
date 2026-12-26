import React, { useEffect, useRef } from 'react';
import ChatMessage from './ChatMessage';

export default function ChatWindow({ messages, isLoading, error, onRetry }) {
  const bottomRef = useRef(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth', block: 'end' });
  }, [messages, isLoading, error]);

  return (
    <section
      className="chat-window"
      aria-label="Conversation history"
      aria-live="polite"
      aria-relevant="additions"
    >
      <div className="chat-thread">
        {messages.map((msg) => (
          <ChatMessage key={msg.id} message={msg} />
        ))}

        {isLoading && (
          <div className="message-row">
            <div className="avatar" aria-hidden="true">FB</div>
            <div className="loading-bubble" role="status">
              <div className="typing-dots" aria-hidden="true">
                <span />
                <span />
                <span />
              </div>
              <span>Searching FinBase policy documents &amp; verifying citations…</span>
            </div>
          </div>
        )}

        {error && (
          <div className="error-banner" role="alert">
            <span>{error}</span>
            {onRetry && (
              <button type="button" className="retry-btn" onClick={onRetry}>
                Retry
              </button>
            )}
          </div>
        )}

        <div ref={bottomRef} />
      </div>
    </section>
  );
}
