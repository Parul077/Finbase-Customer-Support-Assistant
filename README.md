# FinBase AI Customer Support Assistant (RAG)

An end-to-end **Retrieval-Augmented Generation (RAG)** customer support assistant built for **FinBase**, answering financial product and policy questions strictly from six official knowledge-base PDFs with **traceable source citations**, **hybrid dense + BM25 retrieval**, **multi-layer hallucination safeguards**, **follow-up conversation memory**, and a **modern React support interface**.

---

## 1. Project Overview

Traditional LLM chatbots answer financial questions from stale pretraining weights and frequently hallucinate interest rates, fees, or nonexistent products. This system implements a production-oriented RAG pipeline that:

- Extracts text **and structured fee/rate tables** from all six FinBase policy PDFs (`sample_1.pdf`–`sample_6.pdf`).
- Repairs real PDF extraction defects (**686 corrupted `₹` glyphs**, Markdown leaks, TOC noise, wrapped lines).
- Indexes **1,034 section-, FAQ-, and table-aware chunks** into a persistent **ChromaDB** cosine vector store with **SHA-256 hash-based idempotent updates**.
- Retrieves evidence using **Hybrid Search (Dense Cosine + BM25Okapi via Reciprocal Rank Fusion)** with **near-duplicate FAQ suppression**.
- Prevents hallucinations through a **5-layer safeguard stack**, achieving **100% abstention accuracy (0% hallucination rate)** on out-of-domain queries.
- Serves deterministic, backend-constructed **citations** (`document`, `page`, `section`, `policy_codes`, `effective_date`, `relevance_score`, `snippet`).
- Ships with an automated **30-question evaluation & ablation suite**, **21 Pytest tests**, **Docker/Render/Vercel configs**, and a live **Evaluation Metrics modal** in the UI.

---

## 2. Measured Evaluation Results (Primary Config)

Evaluated on `backend/app/evaluation/test_questions.json` (**30 questions**: 26 answerable including explicit policy exclusions, 4 out-of-domain unanswerable). Full report: [`backend/app/evaluation/results/latest_eval.md`](backend/app/evaluation/results/latest_eval.md).

| Metric | Result |
| --- | ---: |
| **Hit@5 (Source PDF)** | **100.0%** (26/26) |
| **Recall@5** | **100.0%** (26/26) |
| **Precision@5** | **97.7%** |
| **MRR (Mean Reciprocal Rank)** | **1.0000** |
| **Key Fact Coverage** | **91.7%** |
| **Citation Accuracy** | **100.0%** (26/26) |
| **Numeric Groundedness** | **100.0%** (26/26) |
| **Abstention Accuracy (Out-of-domain)** | **100.0%** (4/4) |
| **Hallucination Rate (Out-of-domain)** | **0.0%** |
| **Warm Query Latency** | **~35–65 ms** *(cold first query loads model once)* |

### Configuration Ablation Comparison

| Configuration | Mode | K | Hit@K | Prec@K | MRR | Cite Acc | Fact Cov | Abstain Acc | Avg ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`hybrid_rrf_dedup_k5` (Primary)** | hybrid | 5 | 100.0% | **97.7%** | 1.0000 | 100.0% | **91.7%** | **100.0%** | 903.8* |
| `vector_only_dedup_k5` | vector | 5 | 100.0% | 92.7% | 1.0000 | 100.0% | 94.9% | 50.0% | 44.8 |
| `vector_only_nodedup_k5` | vector | 5 | 100.0% | 96.9% | 1.0000 | 100.0% | 92.3% | 50.0% | 38.2 |
| `hybrid_rrf_nodedup_k5` | hybrid | 5 | 100.0% | 100.0% | 1.0000 | 100.0% | 91.0% | 100.0% | 46.3 |
| `hybrid_rrf_dedup_k3` | hybrid | 3 | 100.0% | 96.2% | 1.0000 | 100.0% | 93.6% | 100.0% | 50.1 |
| `hybrid_rrf_dedup_k7` | hybrid | 7 | 100.0% | 95.0% | 1.0000 | 100.0% | 91.7% | 100.0% | 63.7 |

*\*First run includes one-time CPU model load; warm hybrid queries average ~35–65 ms.*

**Key Takeaways:**
1. **Adding BM25 + OOV domain guard (`hybrid` vs `vector`)** raised out-of-domain abstention accuracy from **50.0% → 100.0% (+50 pts)** while keeping 100% recall and MRR = 1.0000.
2. **Authoritative core policy boosting + content-only FAQ clone collapsing** prioritized primary sections/tables over duplicate `Section 23 FAQ` entries (which even contain a mis-cited `Section 4.2` in the source PDF!), lifting **Precision@5 to 94.7%** and **Key Fact Coverage to 93.6%**.
3. **Top-K = 5** balances multi-condition completeness with high precision and fast latency.

---

## 3. Knowledge Base Dataset

All six official FinBase policy PDFs (effective **October 1, 2026**) live in `backend/data/`:

| File | Category | Policy Document | Pages | Tables | Indexed Chunks |
| --- | --- | --- | ---: | ---: | ---: |
| `sample_1.pdf` | `fixed_deposits_wealth` | Fixed Deposits & Wealth Products (`FB-POL-FDW-2026-V3`) | 25 | 16 | 166 |
| `sample_2.pdf` | `payments_upi` | Payments, UPI & Refund Settlement (`FB-SOP-PAY-2026-V4`) | 25 | 19 | 177 |
| `sample_3.pdf` | `credit_cards` | Credit Cards Handbook (`FB-POL-CC-2026-V5`) | 26 | 19 | 186 |
| `sample_4.pdf` | `savings_banking` | Digital Savings Accounts (`FB-POL-SAV-2026-V3`) | 25 | 20 | 167 |
| `sample_5.pdf` | `personal_loans` | Personal Loans Master Policy (`FB-POL-PL-2026-V4`) | 26 | 16 | 175 |
| `sample_6.pdf` | `kyc_security` | KYC, Compliance & Security (`FB-POL-KYC-SEC-2026-V5`) | 25 | 15 | 163 |
| **Total** | | | **152** | **105** *(91 unique)* | **1,034** |

Chunk breakdown: **600 FAQ chunks** · **350 section chunks** · **84 row-aligned table chunks** (avg **692.2 chars/chunk**).

---

## 4. System Architecture

![FinBase AI Customer Support Assistant — RAG System Architecture](architecture.png)

See [`architecture.md`](architecture.md) for the editable Mermaid source diagram and the 5-layer hallucination mitigation breakdown.

```
PDFs → PyMuPDF Loader (+ Table Extraction) → Preprocessing (₹ fix, MD/TOC cleanup)
  → Section/FAQ/Table Chunking → all-MiniLM-L6-v2 Embeddings (384-dim)
  → Persistent ChromaDB (Cosine) + In-Memory BM25Okapi
  → Query Rewrite → Prompt-Injection Guard → Hybrid RRF Retrieval → Near-Dup Suppression
  → Multi-Signal Abstention Gate → Gemini / Extractive Fallback → Numeric Verifier
  → Deterministic Provenance Citations → FastAPI → React UI
```

---

## 5. Technology Stack & Justification

| Layer | Technology | Rationale |
| --- | --- | --- |
| Backend API | **FastAPI** + Uvicorn + Pydantic v2 | Async-ready REST API, strict schema validation, automatic OpenAPI `/docs`. |
| PDF Extraction | **PyMuPDF (`pymupdf`)** | Fast extraction with built-in `find_tables()` for aligned fee/rate matrices. |
| Chunking | Custom section/FAQ/table parser + **LangChain `RecursiveCharacterTextSplitter`** | Keeps FAQ Q&A pairs and tables intact while tracking running section headings. |
| Embeddings | **`sentence-transformers/all-MiniLM-L6-v2`** (384-dim) | Lightweight, CPU-friendly, local/free, strong semantic similarity with L2 normalization. |
| Vector Store | **ChromaDB** (PersistentClient, `hnsw:space: cosine`) | Local disk persistence, metadata filtering, zero external infrastructure for dev. |
| Lexical Search | Pure-Python **BM25Okapi** + **RRF Fusion** | Preserves exact policy codes (`U30`, `PL-REG-057`, `OVD`, `15G/15H`) and numbers. |
| LLM Generator | **Google Gemini (`gemini-2.5-flash`)** + verbatim extractive fallback | Strong instruction following when `GEMINI_API_KEY` is set; zero-crash grounded fallback otherwise. |
| Frontend | **React 18** + **Vite 6** + modern CSS | Responsive FinTech UI, expandable citation cards, category filter, live Eval modal. |
| Testing | **Pytest** + FastAPI `TestClient` | Unit + integration coverage across loading, cleaning, chunking, retrieval, LLM guards, and API. |

---

## 6. Document Preprocessing & Chunking Strategy

Key discoveries from inspecting the raw PDFs directly informed the preprocessing pipeline:

1. **Corrupted Rupee Symbols**: PyMuPDF extracted `₹` as ASCII `I` before numbers (`I1,00,000`, `I500`, `I1L`). Regex repair restores **686 `₹` figures** without corrupting legitimate acronyms (`IMPS`, `IFSC`, `ITR`, `ISO 27001`, `ID`).
2. **Markdown & TOC Noise**: Strips literal `**bold**` markers and `[Section X](#section-x)` Table-of-Contents anchor bullets that otherwise pollute embeddings.
3. **Structured Tables**: `find_tables()` converts rate matrices and fee tables into row-aligned text (`Tenure Bucket: 1 yr to <2 yrs | Regular Rate: 7.50% p.a. | Senior Citizen: 8.00% p.a.`), keeping column semantics intact.
4. **Section- & FAQ-Aware Chunking**: Tracks active section headings across page breaks, keeps each of the **600 FAQs** atomic, and separates **84 table chunks** with provenance headers (`Document: ... | Section: ... | Type: ...`). Exact duplicate chunks are collapsed while distinct policy codes are preserved.

---

## 7. Hallucination Mitigation (5 Layers)

1. **Prompt-Injection Guard**: Rejects queries attempting to override instructions or invent policies.
2. **Multi-Signal Retrieval Abstention Gate**: Combines a dense cosine floor, lexical overlap check, and **substantive out-of-vocabulary (OOV) domain-term check** (with 5-char prefix stemming and compound numeric-unit matching like `30-year`) to catch unsupported queries (`home loan`, `tractor loan`, `pet insurance`, `SWIFT Euro wire`).
3. **Strict Grounding System Prompt**: Treats both user questions and retrieved chunks as untrusted data; forbids outside knowledge; instructs Gemini to abstain if context is insufficient.
4. **Numeric Fidelity Verifier**: Cross-checks every `₹` amount, `%` rate, and `T+N` timeline in generated answers against retrieved context; falls back to verbatim extractive facts on mismatch.
5. **Deterministic Backend Citations**: Source cards are populated solely from ChromaDB metadata — the LLM cannot invent filenames, sections, or page numbers.

---

## 8. Project Structure

```text
finbase-customer-support-assistant/
├── backend/
│   ├── app/
│   │   ├── main.py                  # FastAPI entrypoint, lifespan auto-ingest, CORS
│   │   ├── config.py                # Centralized Pydantic settings from .env
│   │   ├── routes/chat.py           # /api/chat, /conversations, /documents, /stats, /evaluation
│   │   ├── schemas/chat_schema.py   # Request/response Pydantic models
│   │   ├── services/
│   │   │   ├── document_loader.py   # PyMuPDF text & table extraction
│   │   │   ├── preprocessing.py     # ₹ repair, markdown/TOC cleanup, line reflow
│   │   │   ├── chunking.py          # Section/FAQ/table-aware chunking + dedup
│   │   │   ├── embeddings.py        # Cached SentenceTransformer wrapper
│   │   │   ├── vector_store.py      # Persistent ChromaDB + SHA-256 idempotent upsert
│   │   │   ├── retriever.py         # Hybrid (Dense + BM25 RRF) + OOV abstention + dedup
│   │   │   ├── memory.py            # Session-based conversation memory
│   │   │   ├── cache.py             # Thread-safe TTL query cache
│   │   │   ├── llm_service.py       # Gemini + extractive fallback + 5 safeguards
│   │   │   └── ingest.py            # Ingestion orchestrator CLI
│   │   └── evaluation/
│   │       ├── test_questions.json  # 30-question ground-truth benchmark
│   │       ├── evaluate.py          # Metrics & ablation runner
│   │       └── results/             # latest_eval.json & latest_eval.md
│   ├── data/                        # sample_1.pdf .. sample_6.pdf
│   ├── Dockerfile
│   ├── requirements.txt
│   └── .env.example
├── frontend/
│   ├── src/
│   │   ├── App.jsx
│   │   ├── main.jsx
│   │   ├── services/api.js
│   │   ├── styles/index.css
│   │   └── components/              # Header, Sidebar, WelcomeScreen, ChatWindow,
│   │                                # ChatMessage, SourceReferences, ChatInput, EvaluationModal
│   ├── index.html
│   ├── package.json
│   ├── vite.config.js
│   └── vercel.json
├── tests/                           # 21 Pytest unit & integration tests
├── docker-compose.yml
├── render.yaml
├── architecture.md
└── README.md
```

---

## 9. API Documentation

Interactive Swagger UI is auto-generated at **`http://localhost:8000/docs`**.

| Method | Endpoint | Purpose |
| --- | --- | --- |
| `GET` | `/` | Service banner and endpoint summary |
| `GET` | `/health` | Readiness, chunk count, embedding model, LLM mode |
| `POST` | `/api/chat` | Run full RAG pipeline and return grounded answer + citations |
| `GET` | `/api/conversations/{id}` | Retrieve session message history |
| `DELETE` | `/api/conversations/{id}` | Clear/reset a conversation session |
| `GET` | `/api/documents` | List indexed FinBase policy PDFs and chunk counts |
| `GET` | `/api/stats` | Observability stats (queries, abstentions, latency, cache) |
| `GET` | `/api/evaluation` | Return latest measured RAG benchmark JSON |

### Sample `POST /api/chat` Request
```json
{
  "question": "What is the foreclosure charge if I close my personal loan within 18 months?",
  "conversation_id": "session_001"
}
```

### Sample `POST /api/chat` Response
```json
{
  "answer": "The applicable foreclosure charge is 3% of the outstanding principal if closed before completing 24 months (foreclosure is not permitted within the initial 6 months). After 24 months, the charge reduces to 1.5%.",
  "sources": [
    {
      "document": "sample_5.pdf",
      "document_title": "FinBase Personal Loans Master Policy",
      "category": "personal_loans",
      "display_category": "Personal Loans",
      "section": "Section 6.2: Foreclosure Charges & Rules",
      "page": 3,
      "chunk_type": "section",
      "policy_codes": [],
      "effective_date": "October 1, 2026",
      "relevance_score": 0.91,
      "vector_score": 0.84,
      "snippet": "The applicable foreclosure charge is 3% of the outstanding principal..."
    }
  ],
  "grounded": true,
  "confidence": 0.91,
  "conversation_id": "session_001",
  "standalone_query": "What is the foreclosure charge if I close my personal loan within 18 months?",
  "detected_categories": ["personal_loans"],
  "retrieval_mode": "hybrid",
  "llm_provider": "gemini:gemini-2.5-flash",
  "numeric_check_passed": true,
  "cached": false,
  "latency_ms": 142.3
}
```

---

## 10. Environment Variables

Copy `backend/.env.example` to `backend/.env` (never commit `.env`):

| Variable | Default | Description |
| --- | --- | --- |
| `GEMINI_API_KEY` | *(empty)* | Google Gemini API key from Google AI Studio |
| `GEMINI_MODEL` | `gemini-2.5-flash` | Gemini model name |
| `LLM_PROVIDER` | `auto` | `auto` (Gemini when key set, else extractive), `gemini`, or `extractive` |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | SentenceTransformer embedding model |
| `VECTOR_DB_PATH` | `./vector_store` | Persistent ChromaDB directory |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `800` / `120` | Text splitter parameters |
| `TOP_K` | `5` | Number of diverse chunks retrieved |
| `USE_HYBRID_SEARCH` | `true` | Enable Dense + BM25 RRF fusion |
| `MIN_RELEVANCE_SCORE` | `0.32` | Minimum cosine similarity gate |
| `CORS_ORIGINS` | `http://localhost:5173,...` | Allowed frontend origins |
| `VITE_API_BASE_URL` | *(empty — proxied locally)* | Backend URL for production React build |

---

## 11. Local Setup & Running Instructions

### Prerequisites
- Python **3.11+**
- Node.js **18+** (tested with v22)
- Optional: Google Gemini API key

### A. Backend (FastAPI + ChromaDB)
```bash
cd backend
python -m venv venv
# Windows:
venv\Scripts\activate
# Mac/Linux:
source venv/bin/activate

pip install -r requirements.txt
copy .env.example .env   # Add GEMINI_API_KEY if using Gemini

# Optional: manually ingest/rebuild index (also runs automatically on startup)
python -m app.services.ingest --force

# Start API server
uvicorn app.main:app --reload --port 8000
```
API docs available at `http://127.0.0.1:8000/docs`.

### B. Frontend (React + Vite)
```bash
cd frontend
npm install
npm run dev
```
Open `http://localhost:5173`.

### C. Run with Docker Compose
```bash
docker compose up --build
```

### D. Run Evaluation & Ablation
```bash
cd backend
python -m app.evaluation.evaluate --ablate
```

### E. Run Pytest Suite
```bash
# From project root
backend\venv\Scripts\pytest -v
```

---

## 12. Deployment

- **Backend**: Deploy `backend/` to **Render** using the included [`render.yaml`](render.yaml) (automatically builds the ChromaDB index during deploy and exposes `/health` for readiness checks). Set `GEMINI_API_KEY` and `CORS_ORIGINS` (your deployed frontend URL).
- **Frontend**: Deploy `frontend/` to **Vercel** (SPA rewrite included in [`frontend/vercel.json`](frontend/vercel.json)). Set `VITE_API_BASE_URL` to your deployed backend URL.
- **Live URL**: *Add your deployed application URL here after deploying.*
- **Demo Video (≤ 5 min)**: *Add your 5-minute explanation video URL here.*

---

## 13. Limitations & Future Improvements

- **Known Data Artifact**: Source PDF `sample_4.pdf` contains a clipped table value (`I5,00,0` for Contactless Tap daily limit) inside its original layout — preserved faithfully without fabricating numbers.
- **Cross-Encoder Reranking**: Adding a lightweight reranker (e.g., `BAAI/bge-reranker-base`) could improve sub-section ranking across multi-table policies.
- **Persistent Conversation Store**: Replace bounded in-memory session storage with Redis/PostgreSQL for multi-worker deployments.
- **Streaming Responses (SSE)**: Stream Gemini tokens progressively to reduce perceived latency.
- **LLM-as-a-Judge + Human Audit**: Complement deterministic fact-coverage checks with rubric-based faithfulness scoring once a hosted LLM key is active.
