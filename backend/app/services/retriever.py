"""Hybrid RAG retriever combining Dense Vector Search (ChromaDB) and BM25 via RRF.

Key AI/ML design decisions:
- Dense cosine similarity captures paraphrases ("closing my loan early" <-> "foreclosure").
- BM25 lexical scoring preserves exact financial codes, policy IDs, acronyms (OVD, TDS, APR,
  U16, PL-MICRO, 15G/15H), and numerical figures.
- Reciprocal Rank Fusion (RRF) merges both rankings cleanly without fragile scale calibration.
- Soft category hinting gently boosts matching FinBase product categories without blinding
  cross-document queries.
- Near-duplicate suppression prevents repeated FAQ variants (Q057, Q067, Q077) from crowding
  out complementary policy sections and tables.
- Strict relevance gating ensures unsupported/out-of-domain queries abstain safely.
"""

from __future__ import annotations

import logging
import math
import re
from collections import Counter
from typing import Any, Dict, List, Optional, Sequence, Tuple

from app.services.embeddings import EmbeddingService
from app.services.vector_store import VectorStore

logger = logging.getLogger(__name__)

# Minimal stopword list for lexical BM25 tokenization and overlap checks
_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does",
        "for", "from", "how", "i", "if", "in", "is", "it", "me", "my", "of",
        "on", "or", "should", "tell", "that", "the", "their", "there", "these",
        "this", "to", "was", "we", "what", "when", "where", "which", "who",
        "will", "with", "would", "you", "your", "about", "after", "before",
        "finbase", "policy", "please", "give", "much", "many",
    }
)

# Soft keyword -> category mapping (used ONLY for gentle boost, never blind exclusion)
CATEGORY_KEYWORDS: Dict[str, Tuple[str, ...]] = {
    "fixed_deposits_wealth": (
        "fixed deposit", "fd", "fds", "tenure", "senior citizen", "tds",
        "form 15g", "form 15h", "premature", "liquidation", "dicgc",
        "mutual fund", "sip", "digital gold", "wealth", "sgb", "liquid fund",
    ),
    "payments_upi": (
        "upi", "pin reset", "cooling period", "auto-reversal", "reversal",
        "failed transaction", "chargeback", "dispute", "refund", "merchant",
        "provisional credit", "u16", "u30", "npci", "tat", "settlement",
    ),
    "credit_cards": (
        "credit card", "neo card", "joining fee", "annual fee", "cashback",
        "reward", "forex", "grace period", "minimum amount due", "late fee",
        "billing cycle", "cardholder", "lounge", "fuel surcharge", "apr",
    ),
    "savings_banking": (
        "savings account", "savings", "zero balance", "minimum balance", "mab",
        "atm", "imps", "neft", "rtgs", "cheque", "debit card", "passbook",
        "balance slab", "daily balance", "partner atm", "cash withdrawal",
    ),
    "personal_loans": (
        "personal loan", "loan", "foreclosure", "part-prepayment", "prepayment",
        "emi", "nach", "e-nach", "bounce", "cibil", "experian", "credit score",
        "processing fee", "underwriting", "salaried", "self-employed", "penal interest",
    ),
    "kyc_security": (
        "kyc", "video kyc", "vkyc", "ovd", "aadhaar", "pan card", "passport",
        "driving license", "voter id", "digilocker", "fraud", "phishing",
        "sim swap", "2fa", "tls", "aes", "compliance", "security", "unauthorized",
        "zero liability", "report fraud",
    ),
}

# Follow-up trigger patterns that benefit from previous user query context
_FOLLOWUP_PATTERNS = re.compile(
    r"^(?:what about|how about|and for|and what|is it|are they|does it|can i|"
    r"what if|what else|tell me more|same for|also for|for senior|for salaried|"
    r"for self-employed|after that|before that|instead|why|in that case)\b",
    re.IGNORECASE,
)


def tokenize(text: str, remove_stopwords: bool = True) -> List[str]:
    """Tokenize text preserving financial codes, numbers, and symbols."""
    lowered = text.lower().replace("₹", " rs ")
    raw_tokens = re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", lowered)
    if not remove_stopwords:
        return raw_tokens
    return [t for t in raw_tokens if len(t) > 1 and t not in _STOPWORDS]


class BM25Index:
    """Pure-Python BM25Okapi lexical index over stored chunks."""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.documents: List[Dict[str, Any]] = []
        self.doc_lengths: List[int] = []
        self.avg_doc_length: float = 0.0
        self.term_freqs: List[Counter] = []
        self.idf: Dict[str, float] = {}

    def build(self, documents: Sequence[Dict[str, Any]]) -> None:
        self.documents = list(documents)
        self.doc_lengths = []
        self.term_freqs = []
        df: Counter = Counter()

        for doc in self.documents:
            tokens = tokenize(doc.get("text", ""), remove_stopwords=True)
            tf = Counter(tokens)
            self.term_freqs.append(tf)
            self.doc_lengths.append(len(tokens))
            for term in tf.keys():
                df[term] += 1

        n_docs = len(self.documents)
        self.avg_doc_length = (
            sum(self.doc_lengths) / n_docs if n_docs > 0 else 1.0
        )

        self.idf = {}
        self.vocab = set()
        self.stem_vocab = set()
        for term, freq in df.items():
            # Standard Okapi BM25 smoothed IDF
            self.idf[term] = math.log(1.0 + (n_docs - freq + 0.5) / (freq + 0.5))
            self.vocab.add(term)
            if len(term) >= 4:
                self.stem_vocab.add(term[:5])

    def contains_term(self, term: str) -> bool:
        """Return True if term or its 5-char stem appears in the indexed corpus."""
        if term in self.vocab:
            return True
        if len(term) >= 5 and term[:5] in self.stem_vocab:
            return True
        # For compound terms containing a digit (e.g., "30-year"), require exact compound match
        if "-" in term and any(ch.isdigit() for ch in term):
            return False
        if "-" in term:
            return all(part in self.vocab or (len(part) >= 5 and part[:5] in self.stem_vocab) for part in term.split("-") if len(part) > 1)
        return False

    def search(
        self,
        query: str,
        top_k: int = 20,
        category_filter: Optional[str] = None,
    ) -> List[Tuple[Dict[str, Any], float]]:
        if not self.documents:
            return []

        q_tokens = tokenize(query, remove_stopwords=True)
        if not q_tokens:
            return []

        scored: List[Tuple[int, float]] = []
        for idx, doc in enumerate(self.documents):
            if category_filter and doc.get("metadata", {}).get("category") != category_filter:
                continue

            tf = self.term_freqs[idx]
            dl = self.doc_lengths[idx]
            score = 0.0
            for term in q_tokens:
                freq = tf.get(term, 0)
                if freq == 0:
                    continue
                idf = self.idf.get(term, 0.0)
                denom = freq + self.k1 * (1.0 - self.b + self.b * (dl / max(self.avg_doc_length, 1.0)))
                score += idf * (freq * (self.k1 + 1.0)) / denom

            if score > 0.0:
                scored.append((idx, score))

        scored.sort(key=lambda pair: pair[1], reverse=True)
        return [(self.documents[idx], float(sc)) for idx, sc in scored[:top_k]]


def rewrite_followup_query(
    query: str,
    history: Optional[List[Dict[str, Any]]] = None,
) -> str:
    """Resolve short/ambiguous follow-up questions into standalone retrieval queries.

    Uses recent user questions ONLY to supply missing subject context (e.g.,
    'What about senior citizens?' -> 'What is the 1-year fixed deposit interest rate? What about senior citizens?').
    """
    cleaned = (query or "").strip()
    if not cleaned or not history:
        return cleaned

    word_count = len(cleaned.split())
    looks_like_followup = bool(_FOLLOWUP_PATTERNS.search(cleaned)) or (
        word_count <= 5
        and not any(
            kw in cleaned.lower()
            for kws in CATEGORY_KEYWORDS.values()
            for kw in kws
        )
    )
    if not looks_like_followup:
        return cleaned

    # Grab last user question for topic anchor
    prev_user_q = ""
    for msg in reversed(history):
        if msg.get("role") == "user":
            candidate = str(msg.get("content", "")).strip()
            if candidate and candidate.lower() != cleaned.lower():
                prev_user_q = candidate
                break

    if not prev_user_q:
        return cleaned

    rewritten = f"{prev_user_q} {cleaned}"
    logger.debug("Rewrote follow-up query '%s' -> '%s'", cleaned, rewritten)
    return rewritten


def detect_preferred_categories(query: str) -> List[str]:
    """Infer likely FinBase product category/categories from query keywords."""
    lowered = query.lower()
    scores: List[Tuple[str, int]] = []

    for cat, keywords in CATEGORY_KEYWORDS.items():
        hits = 0
        for kw in keywords:
            if " " in kw:
                if kw in lowered:
                    hits += 2
            elif re.search(rf"\b{re.escape(kw)}\b", lowered):
                hits += 1
        if hits > 0:
            scores.append((cat, hits))

    if not scores:
        return []

    scores.sort(key=lambda pair: pair[1], reverse=True)
    max_score = scores[0][1]
    # Keep ties or strong secondary categories (for cross-document queries!)
    return [cat for cat, sc in scores if sc >= max(1, max_score - 1)]


def _jaccard_similarity(text_a: str, text_b: str) -> float:
    set_a = set(tokenize(text_a, remove_stopwords=True))
    set_b = set(tokenize(text_b, remove_stopwords=True))
    if not set_a or not set_b:
        return 0.0
    inter = len(set_a & set_b)
    union = len(set_a | set_b)
    return inter / union if union > 0 else 0.0


_FAQ_BOILERPLATE_STRIP = re.compile(
    r"(?:•\s*)?(?:Applicability|Verification note|Exception criteria|Escalation SLA|"
    r"Instrument Category|Risk-o-meter Rating|Tax implication|Verification reference|"
    r"Switch Route|Reconciliation code|Dispute turnaround time|Card Network|"
    r"Security tier|Audit trail|Compliance code|SLA tier|Processing Queue|"
    r"Telemetry log|Monitoring node)\s*:[^\n]*",
    re.IGNORECASE,
)


def _strip_operational_tags(text: str) -> str:
    """Remove boilerplate FAQ numbering and telemetry tags when checking near-duplicates."""
    text = re.sub(r"Document:\s*[^\n]*", "", text)
    text = _FAQ_BOILERPLATE_STRIP.sub("", text)
    text = re.sub(r"\[Reference[^\]]*\]", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\([^)]*(?:case|query|incident|item)\s*\d+[^)]*\)", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\bQ\d{1,4}\s*:", "", text)
    return text


def _is_authoritative_core_chunk(chunk: Dict[str, Any]) -> bool:
    """True for primary policy sections and structured tables (not FAQ directory clones)."""
    meta = chunk.get("metadata", {})
    ctype = meta.get("chunk_type", "section")
    section = str(meta.get("section", "")).lower()
    if ctype == "faq":
        return False
    if "faq directory" in section:
        return False
    return True


def _suppress_near_duplicates(
    candidates: List[Dict[str, Any]],
    top_k: int,
    similarity_threshold: float = 0.68,
) -> List[Dict[str, Any]]:
    """Greedily select diverse top-K chunks, collapsing near-identical FAQ clones."""
    selected: List[Dict[str, Any]] = []
    faq_questions_seen: set[str] = set()

    for cand in candidates:
        if len(selected) >= top_k:
            break

        meta = cand.get("metadata", {})
        src = meta.get("source", "")
        ctype = meta.get("chunk_type", "section")

        # Collapse repeated identical FAQ prompts across operational case numbers
        if ctype == "faq":
            q_match = re.search(r"Q\d{1,4}\s*:\s*([^?\n]+)", cand.get("text", ""))
            if q_match:
                cleaned_q = re.sub(r"\W+", " ", q_match.group(1).lower()).strip()
                norm_q = f"{src}|{cleaned_q}"
                if norm_q in faq_questions_seen:
                    continue
                faq_questions_seen.add(norm_q)

        cand_body = _strip_operational_tags(cand.get("text", ""))
        cand_is_core = _is_authoritative_core_chunk(cand)
        threshold = 0.58 if ctype == "faq" else similarity_threshold
        is_dup = False
        for chosen in selected:
            if src != chosen.get("metadata", {}).get("source", ""):
                continue
            # Never let a repetitive FAQ clone suppress an authoritative core section/table
            if cand_is_core and not _is_authoritative_core_chunk(chosen):
                continue
            chosen_body = _strip_operational_tags(chosen.get("text", ""))
            if _jaccard_similarity(cand_body, chosen_body) >= threshold:
                is_dup = True
                break
        if not is_dup:
            selected.append(cand)
    return selected


# Conversational/non-domain words ignored when checking out-of-vocabulary terms
_NON_DOMAIN_QUERY_WORDS = frozenset(
    {
        "long", "take", "mean", "versus", "vs", "difference", "between", "compare",
        "compared", "immediately", "happens", "directly", "offer", "provide", "allow",
        "apply", "need", "needs", "required", "require", "eligible", "eligibility",
        "know", "explain", "details", "rules", "policy", "policies", "conditions",
        "criteria", "options", "available", "support", "supported", "charge", "charges",
        "fee", "fees", "rate", "rates", "limit", "limits", "amount", "time", "days",
        "months", "years", "account", "money", "back", "get", "pay", "close", "break",
        "open", "use", "buy", "sell", "book", "send", "receive", "check", "report",
        "start", "work", "works", "happen", "through", "across", "within", "beyond",
        "during", "against", "under", "total", "minimum", "maximum", "standard",
        "monthly", "annual", "daily", "tenure", "fixed", "exact", "list",
    }
)


def _count_oov_domain_terms(query: str, bm25_index: BM25Index) -> List[str]:
    """Identify substantive domain terms absent from the entire indexed knowledge base."""
    if not getattr(bm25_index, "vocab", None):
        return []
    q_tokens = tokenize(query, remove_stopwords=True)
    missing: List[str] = []
    seen = set()
    for tok in q_tokens:
        if tok in seen or tok in _NON_DOMAIN_QUERY_WORDS:
            continue
        if tok.isdigit() or len(tok) <= 2:
            continue
        seen.add(tok)
        if not bm25_index.contains_term(tok):
            missing.append(tok)
    return missing


class HybridRetriever:
    """Retriever supporting both Dense-only and Hybrid (Dense + BM25 RRF) modes."""

    def __init__(
        self,
        vector_store: VectorStore,
        embedding_service: EmbeddingService,
        use_hybrid: bool = True,
        vector_weight: float = 0.65,
        bm25_weight: float = 0.35,
        min_relevance_score: float = 0.32,
        rrf_k: int = 60,
    ) -> None:
        self.vector_store = vector_store
        self.embedding_service = embedding_service
        self.use_hybrid = use_hybrid
        self.vector_weight = vector_weight
        self.bm25_weight = bm25_weight
        self.min_relevance_score = min_relevance_score
        self.rrf_k = rrf_k
        self._bm25 = BM25Index()
        self._bm25_built_count = -1

    def refresh_bm25_index(self) -> None:
        """Rebuild the in-memory BM25 index from ChromaDB."""
        docs = self.vector_store.get_all_documents()
        self._bm25.build(docs)
        self._bm25_built_count = len(docs)
        logger.info("BM25 index built over %d chunks", self._bm25_built_count)

    def _ensure_bm25(self) -> None:
        if not self.use_hybrid:
            return
        current_count = self.vector_store.count()
        if self._bm25_built_count != current_count:
            self.refresh_bm25_index()

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        category_filter: Optional[str] = None,
        history: Optional[List[Dict[str, Any]]] = None,
        apply_threshold: bool = True,
        deduplicate: bool = True,
    ) -> Dict[str, Any]:
        """Retrieve relevant grounded chunks with transparent scoring diagnostics."""
        raw_query = (query or "").strip()
        if not raw_query:
            return {
                "query": raw_query,
                "standalone_query": raw_query,
                "detected_categories": [],
                "chunks": [],
                "has_relevant_context": False,
                "max_vector_score": 0.0,
                "retrieval_mode": "hybrid" if self.use_hybrid else "vector",
            }

        standalone_query = rewrite_followup_query(raw_query, history=history)
        detected_categories = detect_preferred_categories(standalone_query)

        # Over-fetch generously so repeated FAQ clones (10x copies per PDF) never crowd
        # authoritative core policy sections and tables out of the RRF fusion pool.
        candidate_pool = max(top_k * 12, 60)
        query_emb = self.embedding_service.embed_query(standalone_query)

        vector_hits = self.vector_store.query(
            query_embedding=query_emb,
            top_k=candidate_pool,
            category_filter=category_filter,
        )

        # Merge dense + BM25 via RRF when hybrid search is enabled
        merged: Dict[str, Dict[str, Any]] = {}
        max_rrf_possible = (self.vector_weight / (self.rrf_k + 1)) + (
            self.bm25_weight / (self.rrf_k + 1)
            if self.use_hybrid
            else 0.0
        )

        for rank, item in enumerate(vector_hits, start=1):
            cid = item["id"]
            rrf_component = self.vector_weight / (self.rrf_k + rank)
            merged[cid] = {
                **item,
                "vector_rank": rank,
                "bm25_rank": None,
                "bm25_score": 0.0,
                "rrf_score": rrf_component,
            }

        if self.use_hybrid:
            self._ensure_bm25()
            bm25_hits = self._bm25.search(
                query=standalone_query,
                top_k=candidate_pool,
                category_filter=category_filter,
            )
            max_bm25 = max((s for _, s in bm25_hits), default=1.0) or 1.0
            for rank, (doc, bm25_score) in enumerate(bm25_hits, start=1):
                cid = doc["id"]
                rrf_component = self.bm25_weight / (self.rrf_k + rank)
                if cid in merged:
                    merged[cid]["bm25_rank"] = rank
                    merged[cid]["bm25_score"] = round(bm25_score / max_bm25, 4)
                    merged[cid]["rrf_score"] += rrf_component
                else:
                    merged[cid] = {
                        "id": cid,
                        "text": doc["text"],
                        "metadata": doc["metadata"],
                        "distance": 1.0,
                        "vector_score": 0.0,
                        "vector_rank": None,
                        "bm25_rank": rank,
                        "bm25_score": round(bm25_score / max_bm25, 4),
                        "rrf_score": rrf_component,
                    }

        # Apply gentle soft category boost + authoritative core policy boost
        ranked_candidates: List[Dict[str, Any]] = []
        for item in merged.values():
            norm_rrf = item["rrf_score"] / max_rrf_possible if max_rrf_possible > 0 else 0.0
            cat = item.get("metadata", {}).get("category", "")
            in_detected_cat = cat in detected_categories
            cat_boost = 0.06 if (not category_filter and in_detected_cat) else 0.0
            # Prioritize primary policy sections & structured tables over FAQ directory clones
            is_core = _is_authoritative_core_chunk(item)
            core_boost = 0.09 if is_core else 0.0
            # Slightly penalize FAQ directory clones (which repeat core sections & carry boilerplate)
            faq_penalty = -0.04 if (not is_core and item.get("metadata", {}).get("chunk_type") == "faq") else 0.0

            vec_score = float(item.get("vector_score", 0.0))
            if self.use_hybrid:
                combined = min(
                    1.0,
                    max(
                        0.0,
                        (0.55 * max(vec_score, item.get("bm25_score", 0.0) * 0.75))
                        + (0.45 * norm_rrf)
                        + cat_boost
                        + core_boost
                        + faq_penalty,
                    ),
                )
            else:
                combined = min(1.0, max(0.0, vec_score + cat_boost + core_boost + faq_penalty))

            rank_score = (
                item["rrf_score"]
                + (0.002 if in_detected_cat else 0.0)
                + (0.0032 if is_core else -0.0012)
            )

            ranked_candidates.append(
                {
                    **item,
                    "rrf_score": round(float(item["rrf_score"]), 5),
                    "relevance_score": round(combined, 4),
                    "category_match": in_detected_cat,
                    "is_core_policy": is_core,
                    "_rank_score": rank_score,
                }
            )

        ranked_candidates.sort(
            key=lambda x: (x["_rank_score"], x["vector_score"]),
            reverse=True,
        )
        for item in ranked_candidates:
            item.pop("_rank_score", None)

        # Hallucination safeguard: check raw semantic floor before filtering
        top_vector_score = max((c["vector_score"] for c in vector_hits), default=0.0)

        # Cross-category leakage guard: for single-product queries with a strong match,
        # drop weak chunks from unrelated product PDFs (e.g., Personal Loan APR leaking into FD rates).
        if not category_filter and len(detected_categories) == 1 and top_vector_score >= 0.65:
            primary_cat = detected_categories[0]
            cleaned_candidates: List[Dict[str, Any]] = []
            for c in ranked_candidates:
                c_cat = c.get("metadata", {}).get("category", "")
                if c_cat != primary_cat and c.get("vector_score", 0.0) < top_vector_score - 0.12:
                    continue
                cleaned_candidates.append(c)
            if cleaned_candidates:
                ranked_candidates = cleaned_candidates

        if deduplicate:
            selected = _suppress_near_duplicates(ranked_candidates, top_k=top_k)
        else:
            selected = ranked_candidates[:top_k]

        if apply_threshold:
            # Keep chunks whose dense similarity clears the minimum bar OR strong hybrid match
            filtered = [
                c
                for c in selected
                if c["vector_score"] >= self.min_relevance_score
                or (
                    c["vector_score"] >= max(0.24, self.min_relevance_score - 0.08)
                    and c["bm25_score"] >= 0.7
                )
            ]
            # Extra out-of-domain guard 1: weak dense similarity floor
            if top_vector_score < self.min_relevance_score:
                filtered = []
            # Extra out-of-domain guard 2: substantive OOV domain terms check
            # Catches queries like "30-year home loan" or "commercial tractor loan" where
            # generic words ("loan", "interest", "eligibility") inflate cosine similarity.
            if filtered and self.use_hybrid and top_vector_score < 0.74:
                oov_terms = _count_oov_domain_terms(standalone_query, self._bm25)
                if len(oov_terms) >= 2:
                    logger.info(
                        "Abstaining due to %d OOV domain terms %s (max_vec=%.3f)",
                        len(oov_terms),
                        oov_terms,
                        top_vector_score,
                    )
                    filtered = []
            # Extra out-of-domain guard 3: borderline cosine lexical overlap check
            if filtered and top_vector_score < 0.45:
                q_terms = set(tokenize(standalone_query, remove_stopwords=True))
                if q_terms:
                    best_overlap = max(
                        len(q_terms & set(tokenize(c["text"], remove_stopwords=True))) / len(q_terms)
                        for c in filtered
                    )
                    if best_overlap < 0.25:
                        filtered = []
            final_chunks = filtered
        else:
            final_chunks = selected

        return {
            "query": raw_query,
            "standalone_query": standalone_query,
            "detected_categories": detected_categories,
            "chunks": final_chunks,
            "has_relevant_context": len(final_chunks) > 0,
            "max_vector_score": round(top_vector_score, 4),
            "retrieval_mode": "hybrid" if self.use_hybrid else "vector",
        }
