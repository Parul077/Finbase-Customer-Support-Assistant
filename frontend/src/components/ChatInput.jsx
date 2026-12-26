import React, { forwardRef, useState } from 'react';

const ChatInput = forwardRef(function ChatInput({ onSend, disabled }, ref) {
  const [value, setValue] = useState('');
  const [validationMsg, setValidationMsg] = useState('');

  const handleSubmit = (event) => {
    event.preventDefault();
    const trimmed = value.trim();
    if (!trimmed) {
      setValidationMsg('Please enter a question before sending.');
      return;
    }
    setValidationMsg('');
    onSend(trimmed);
    setValue('');
    if (ref && ref.current) {
      ref.current.style.height = 'auto';
    }
  };

  const handleKeyDown = (event) => {
    if (event.key === 'Enter' && !event.shiftKey) {
      event.preventDefault();
      handleSubmit(event);
    }
  };

  const handleChange = (event) => {
    setValue(event.target.value);
    if (validationMsg) setValidationMsg('');
    event.target.style.height = 'auto';
    event.target.style.height = `${Math.min(event.target.scrollHeight, 150)}px`;
  };

  return (
    <>
      <form className="composer-form" onSubmit={handleSubmit} noValidate>
        <textarea
          ref={ref}
          rows={1}
          className="composer-input"
          placeholder="Ask about FD rates, UPI limits, credit cards, savings slabs, personal loans, or KYC…"
          aria-label="Ask a FinBase support question"
          value={value}
          onChange={handleChange}
          onKeyDown={handleKeyDown}
          disabled={disabled}
          maxLength={1500}
        />
        <button
          type="submit"
          className="send-btn"
          aria-label="Send question"
          disabled={disabled}
        >
          <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2">
            <line x1="22" y1="2" x2="11" y2="13" strokeLinecap="round" strokeLinejoin="round" />
            <polygon points="22 2 15 22 11 13 2 9 22 2" strokeLinejoin="round" />
          </svg>
        </button>
      </form>
      {validationMsg && (
        <p className="composer-error" role="alert">
          {validationMsg}
        </p>
      )}
    </>
  );
});

export default ChatInput;
