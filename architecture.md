# FinBase AI Customer Support Assistant — System Architecture

## End-to-End RAG Architecture

```mermaid
flowchart TD
    subgraph INGEST["A. Offline / Cold-Start Ingestion Pipeline (Idempotent via SHA-256)"]
        PDF["Six FinBase Policy PDFs<br/>(sample_1.pdf .. sample_6.pdf<br/>152 pages, 105 tables)"]
        LOAD["PyMuPDF Document Loader<br/>(Text + Row-Aligned Table Extraction)"]
        CLEAN["Preprocessing & Normalization<br/>• Repair corrupted ₹ glyphs (I1,000 → ₹1,000)<br/>• Strip Markdown & TOC noise<br/>• Reflow broken wraps; keep headings & policy codes"]
        CHUNK["Document-Aware Chunking<br/>• Section-aware + FAQ isolation (600 FAQs)<br/>• Dedicated structured table chunks (84 tables)<br/>• RecursiveCharacterTextSplitter (800/120)<br/>• Exact deduplication + provenance headers"]
        EMB["SentenceTransformer Embeddings<br/>all-MiniLM-L6-v2 (384-dim, L2-normalized)"]
        CHROMA["Persistent ChromaDB<br/>(Cosine HNSW · 1,034 chunks)"]
        BM25["In-Memory BM25Okapi Index<br/>(Exact codes, error IDs & figures)"]

        PDF --> LOAD --> CLEAN --> CHUNK --> EMB --> CHROMA
        CHUNK --> BM25
    end

    subgraph QUERY["B. Online Customer Query Pipeline (FastAPI /api/chat)"]
        UI["React Support Interface<br/>(Vite · Category Filter · Source Cards · Eval Modal)"]
        API["FastAPI Backend<br/>(CORS · Pydantic Validation · TTL Cache)"]
        MEM["Session Conversation Memory<br/>(Topic Anchor ONLY — never fact source)"]
        REWRITE["Follow-up Query Rewriter<br/>(Resolves 'What about senior citizens?')"]
        INJ["Prompt-Injection Safety Guard"]
        HYB["Hybrid Retriever (RRF Fusion)<br/>• Dense Cosine Top-25 (0.65)<br/>• BM25 Lexical Top-25 (0.35)<br/>• Soft category boost (cross-doc safe)"]
        DEDUP["Near-Duplicate FAQ Suppression<br/>(Jaccard collapse → diverse evidence)"]
        GATE["Multi-Signal Relevance & Abstention Gate<br/>(Cosine floor + OOV domain guard)"]
        ABSTAIN["Safe Abstention Response<br/>(grounded: false, sources: [])"]
        LLM["Grounded Generator<br/>• Google Gemini (when API key set)<br/>• Verbatim Extractive Fallback (offline/keyless)"]
        NUMCHK["Numeric Fidelity Verifier<br/>(₹, %, T+N cross-check vs context)"]
        CITE["Deterministic Backend Citation Builder<br/>(Never LLM-invented filenames/pages)"]

        UI -->|"POST /api/chat"| API
        API --> INJ
        MEM -.-> REWRITE
        INJ --> REWRITE --> HYB
        CHROMA --> HYB
        BM25 --> HYB
        HYB --> DEDUP --> GATE
        GATE -->|"Insufficient / OOD"| ABSTAIN --> UI
        GATE -->|"Relevant Context"| LLM --> NUMCHK --> CITE --> UI
        API -.-> MEM
    end
```

## Five-Layer Hallucination Mitigation Stack

1. **Pre-Retrieval Prompt-Injection Guard**: Blocks override phrases (`ignore previous instructions`, `invent a fee`, etc.) before touching the LLM.
2. **Multi-Signal Retrieval Abstention Gate**: Rejects out-of-domain queries (e.g., 30-year home loans, crypto staking, commercial tractor loans) using dense cosine similarity thresholds, lexical overlap checks, and out-of-vocabulary domain-term verification.
3. **Strict Grounding System Prompt**: Instructs Gemini to treat both user queries and retrieved chunks as untrusted data, answer solely from context, preserve figures verbatim, and abstain when facts are absent.
4. **Post-Generation Numeric Fidelity Check**: Extracts every `₹` amount, `%` figure, and `T+N` timeline from the generated response and verifies it exists in the retrieved source chunks.
5. **Deterministic Provenance Citations**: Builds every source card (`document`, `page`, `section`, `policy_codes`, `effective_date`, `relevance_score`, `snippet`) strictly from retrieved ChromaDB metadata — never from LLM text generation.
