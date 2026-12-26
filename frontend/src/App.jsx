import React, { useCallback, useEffect, useRef, useState } from 'react';
import Header from './components/Header';
import Sidebar from './components/Sidebar';
import WelcomeScreen from './components/WelcomeScreen';
import ChatWindow from './components/ChatWindow';
import ChatInput from './components/ChatInput';
import EvaluationModal from './components/EvaluationModal';
import {
  askQuestion,
  clearConversation,
  fetchDocuments,
  fetchHealth,
} from './services/api';

function createSessionId() {
  return `fb_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 8)}`;
}

export default function App() {
  const [conversationId, setConversationId] = useState(createSessionId);
  const [messages, setMessages] = useState([]);
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState(null);
  const [lastFailedQuestion, setLastFailedQuestion] = useState(null);

  const [selectedCategory, setSelectedCategory] = useState(null);
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [evalModalOpen, setEvalModalOpen] = useState(false);

  const [health, setHealth] = useState(null);
  const [documents, setDocuments] = useState([]);
  const [backendOffline, setBackendOffline] = useState(false);

  const inputRef = useRef(null);

  const loadMetadata = useCallback(async () => {
    try {
      const [healthData, docsData] = await Promise.all([
        fetchHealth(),
        fetchDocuments(),
      ]);
      setHealth(healthData);
      setDocuments(docsData);
      setBackendOffline(false);
    } catch {
      setBackendOffline(true);
    }
  }, []);

  useEffect(() => {
    loadMetadata();
  }, [loadMetadata]);

  const handleSend = useCallback(
    async (rawQuestion) => {
      const question = (rawQuestion || '').trim();
      if (!question || isLoading) return;

      setError(null);
      setLastFailedQuestion(null);

      const userMessage = {
        id: `u_${Date.now()}`,
        role: 'user',
        content: question,
        timestamp: new Date().toISOString(),
      };

      setMessages((prev) => [...prev, userMessage]);
      setIsLoading(true);

      try {
        const res = await askQuestion({
          question,
          conversationId,
          category: selectedCategory,
        });

        const assistantMessage = {
          id: `a_${Date.now()}`,
          role: 'assistant',
          content: res.answer,
          sources: res.sources || [],
          grounded: res.grounded,
          confidence: res.confidence,
          standaloneQuery: res.standalone_query,
          originalQuestion: question,
          detectedCategories: res.detected_categories || [],
          retrievalMode: res.retrieval_mode,
          llmProvider: res.llm_provider,
          numericCheckPassed: res.numeric_check_passed,
          cached: res.cached,
          latencyMs: res.latency_ms,
          timestamp: new Date().toISOString(),
        };

        setMessages((prev) => [...prev, assistantMessage]);
        setBackendOffline(false);
      } catch (err) {
        const msg = err?.message || 'Unable to reach FinBase Support API.';
        setError(msg);
        setLastFailedQuestion(question);
      } finally {
        setIsLoading(false);
        setTimeout(() => inputRef.current?.focus(), 60);
      }
    },
    [conversationId, isLoading, selectedCategory]
  );

  const handleRetry = useCallback(() => {
    if (!lastFailedQuestion) return;
    // Remove duplicate trailing user message before retrying
    setMessages((prev) => {
      const last = prev[prev.length - 1];
      if (last && last.role === 'user' && last.content === lastFailedQuestion) {
        return prev.slice(0, -1);
      }
      return prev;
    });
    handleSend(lastFailedQuestion);
  }, [handleSend, lastFailedQuestion]);

  const handleNewChat = useCallback(async () => {
    const oldId = conversationId;
    setMessages([]);
    setError(null);
    setLastFailedQuestion(null);
    setConversationId(createSessionId());
    try {
      await clearConversation(oldId);
    } catch {
      // Ignore cleanup failures
    }
    inputRef.current?.focus();
  }, [conversationId]);

  const handleSelectSuggestion = useCallback(
    (question, category = null) => {
      if (category !== undefined) {
        setSelectedCategory(category);
      }
      handleSend(question);
    },
    [handleSend]
  );

  return (
    <div className="app-shell">
      <Header
        health={health}
        backendOffline={backendOffline}
        onToggleSidebar={() => setSidebarOpen((open) => !open)}
        onOpenEval={() => setEvalModalOpen(true)}
        onNewChat={handleNewChat}
        hasMessages={messages.length > 0}
      />

      <div className="app-body">
        <Sidebar
          open={sidebarOpen}
          onClose={() => setSidebarOpen(false)}
          documents={documents}
          selectedCategory={selectedCategory}
          onSelectCategory={(cat) => {
            setSelectedCategory(cat);
            setSidebarOpen(false);
          }}
          health={health}
          backendOffline={backendOffline}
          onRetryConnect={loadMetadata}
        />

        {sidebarOpen && (
          <div
            className="sidebar-backdrop"
            aria-hidden="true"
            onClick={() => setSidebarOpen(false)}
          />
        )}

        <main className="chat-main">
          {messages.length === 0 ? (
            <WelcomeScreen onSelectSuggestion={handleSelectSuggestion} />
          ) : (
            <ChatWindow
              messages={messages}
              isLoading={isLoading}
              error={error}
              onRetry={lastFailedQuestion ? handleRetry : null}
              onFollowUp={handleSend}
            />
          )}

          <div className="composer-dock">
            {selectedCategory && (
              <div className="active-filter-bar">
                <span>
                  Filtering by:{' '}
                  <strong>
                    {documents.find((d) => d.category === selectedCategory)?.display_category ||
                      selectedCategory}
                  </strong>
                </span>
                <button
                  type="button"
                  className="chip-clear-btn"
                  onClick={() => setSelectedCategory(null)}
                >
                  Clear filter
                </button>
              </div>
            )}
            <ChatInput
              ref={inputRef}
              onSend={handleSend}
              disabled={isLoading}
            />
            <p className="composer-footnote">
              Grounded strictly in FinBase&apos;s six official policy PDFs (effective Oct 1, 2026).
              Unsupported queries safely abstain instead of guessing.
            </p>
          </div>
        </main>
      </div>

      <EvaluationModal
        open={evalModalOpen}
        onClose={() => setEvalModalOpen(false)}
      />
    </div>
  );
}
