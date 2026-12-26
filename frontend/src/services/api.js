/**
 * API client for communicating with the FinBase FastAPI RAG backend.
 * Set VITE_API_BASE_URL in production (e.g., https://finbase-rag-api.onrender.com).
 * In local development, Vite proxies /api and /health to http://127.0.0.1:8000.
 */

const RAW_BASE = (import.meta.env.VITE_API_BASE_URL || '').trim().replace(/\/+$/, '');

function buildUrl(path) {
  return `${RAW_BASE}${path}`;
}

async function parseJsonOrThrow(response) {
  let payload = null;
  try {
    payload = await response.json();
  } catch {
    payload = null;
  }

  if (!response.ok) {
    const detail =
      payload?.detail && typeof payload.detail === 'string'
        ? payload.detail
        : Array.isArray(payload?.detail)
          ? payload.detail.map((e) => e.msg).join(', ')
          : `Request failed with status ${response.status}`;
    throw new Error(detail);
  }
  return payload;
}

export async function askQuestion({ question, conversationId, category = null, topK = null }) {
  const body = {
    question,
    conversation_id: conversationId,
  };
  if (category) {
    body.category = category;
  }
  if (topK) {
    body.top_k = topK;
  }

  const response = await fetch(buildUrl('/api/chat'), {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  });
  return parseJsonOrThrow(response);
}

export async function clearConversation(conversationId) {
  const response = await fetch(buildUrl(`/api/conversations/${encodeURIComponent(conversationId)}`), {
    method: 'DELETE',
  });
  return parseJsonOrThrow(response);
}

export async function fetchHealth() {
  const response = await fetch(buildUrl('/health'));
  return parseJsonOrThrow(response);
}

export async function fetchDocuments() {
  const response = await fetch(buildUrl('/api/documents'));
  return parseJsonOrThrow(response);
}

export async function fetchStats() {
  const response = await fetch(buildUrl('/api/stats'));
  return parseJsonOrThrow(response);
}

export async function fetchEvaluationReport() {
  const response = await fetch(buildUrl('/api/evaluation'));
  return parseJsonOrThrow(response);
}
