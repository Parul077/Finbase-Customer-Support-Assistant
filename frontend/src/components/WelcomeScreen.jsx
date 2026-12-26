import React from 'react';

const SUGGESTED_PROMPTS = [
  {
    category: 'fixed_deposits_wealth',
    badge: 'Fixed Deposits',
    accent: 'blue',
    title: 'Senior citizen FD rates',
    question: 'FD interest rate for senior citizens for a 1-to-2 year tenure?',
  },
  {
    category: 'payments_upi',
    badge: 'UPI & Refunds',
    accent: 'teal',
    title: 'Failed UPI reversal & compensation',
    question: 'How long for a failed UPI refund and is delay compensated?',
  },
  {
    category: 'credit_cards',
    badge: 'Credit Cards',
    accent: 'indigo',
    title: 'Luxe vs Metal comparison',
    question: 'Compare annual fee, waiver spend, and forex markup for Luxe vs Metal.',
  },
  {
    category: 'savings_banking',
    badge: 'Savings Account',
    accent: 'cyan',
    title: 'Interest slabs & zero balance',
    question: 'What are the savings account interest rate slabs by daily balance?',
  },
  {
    category: 'personal_loans',
    badge: 'Personal Loans',
    accent: 'violet',
    title: 'Foreclosure charges',
    question: 'Foreclosure charge for closing a personal loan before vs after 24 months?',
  },
  {
    category: 'kyc_security',
    badge: 'KYC & Security',
    accent: 'emerald',
    title: 'Video KYC prerequisites',
    question: 'What are Video KYC operating hours and customer prerequisites?',
  },
];

const ABSTENTION_PROMPT = {
  badge: 'Test Abstention',
  title: 'Out-of-domain home loan query',
  question: 'Does FinBase offer a 30-year home loan and what is its floating interest rate?',
};

export default function WelcomeScreen({ onSelectSuggestion }) {
  return (
    <div className="welcome-wrap">
      <div className="welcome-inner">
        <div className="welcome-hero">
          <span className="hero-eyebrow">Official FinBase Knowledge Base · Oct 2026</span>
          <h1>How can we help you today?</h1>
          <p>
            Ask about Fixed Deposits, UPI &amp; Refunds, Credit Cards, Savings Accounts, Personal Loans,
            or KYC &amp; Security. Every answer includes verified PDF section &amp; page citations.
          </p>
        </div>

        <div className="suggestion-grid" aria-label="Suggested support questions">
          {SUGGESTED_PROMPTS.map((item) => (
            <button
              key={item.title}
              type="button"
              className={`suggestion-card accent-${item.accent}`}
              onClick={() => onSelectSuggestion(item.question, null)}
            >
              <span className="suggestion-badge">{item.badge}</span>
              <strong className="suggestion-title">{item.title}</strong>
              <span className="suggestion-prompt">{item.question}</span>
            </button>
          ))}
        </div>

        <button
          type="button"
          className="abstention-banner"
          onClick={() => onSelectSuggestion(ABSTENTION_PROMPT.question, null)}
        >
          <div className="abstention-left">
            <span className="suggestion-badge badge-amber">{ABSTENTION_PROMPT.badge}</span>
            <span className="abstention-copy">
              <strong>{ABSTENTION_PROMPT.title}:</strong> &ldquo;{ABSTENTION_PROMPT.question}&rdquo;
            </span>
          </div>
          <span className="abstention-cta" aria-hidden="true">
            Try guard →
          </span>
        </button>
      </div>
    </div>
  );
}
