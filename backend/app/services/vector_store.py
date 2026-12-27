"""Persistent ChromaDB vector store with hash-based idempotent indexing."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import chromadb

logger = logging.getLogger(__name__)


class VectorStore:
    """Persistent ChromaDB collection configured for cosine similarity search."""

    def __init__(
        self,
        persist_dir: Path | str,
        collection_name: str = "finbase_knowledge_base",
    ) -> None:
        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name

        self.client = chromadb.PersistentClient(path=str(self.persist_dir))
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def count(self) -> int:
        """Return total number of stored chunks."""
        return int(self.collection.count())

    def get_collection_embedding_model(self) -> Optional[str]:
        """Return the embedding model name recorded on indexed chunks, if any."""
        if self.count() == 0:
            return None
        sample = self.collection.get(limit=1, include=["metadatas"])
        metas = sample.get("metadatas") or []
        if metas and metas[0]:
            val = metas[0].get("embedding_model")
            return str(val) if val else None
        return None

    def get_indexed_file_hashes(self) -> Dict[str, str]:
        """Return mapping of {source_filename: file_hash} currently stored."""
        total = self.count()
        if total == 0:
            return {}

        records = self.collection.get(include=["metadatas"])
        hashes: Dict[str, str] = {}
        for meta in records.get("metadatas") or []:
            if not meta:
                continue
            src = meta.get("source")
            fhash = meta.get("file_hash")
            if src and fhash and src not in hashes:
                hashes[src] = fhash
        return hashes

    def get_source_counts(self) -> Dict[str, int]:
        """Return chunk counts grouped by source filename."""
        total = self.count()
        if total == 0:
            return {}
        records = self.collection.get(include=["metadatas"])
        counts: Dict[str, int] = {}
        for meta in records.get("metadatas") or []:
            if not meta:
                continue
            src = meta.get("source", "unknown")
            counts[src] = counts.get(src, 0) + 1
        return dict(sorted(counts.items()))

    def delete_by_source(self, source: str) -> None:
        """Delete all existing chunks belonging to a source PDF."""
        self.collection.delete(where={"source": source})
        logger.info("Deleted old chunks for source: %s", source)

    def reset(self) -> None:
        """Drop and recreate the collection cleanly."""
        self.client.delete_collection(name=self.collection_name)
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        logger.info("Reset ChromaDB collection: %s", self.collection_name)

    def upsert_chunks(
        self,
        chunks: Sequence[Dict[str, Any]],
        embeddings: Sequence[List[float]],
        batch_size: int = 128,
    ) -> int:
        """Insert or update chunks with embeddings and sanitized scalar metadata."""
        if len(chunks) != len(embeddings):
            raise ValueError(
                f"Chunks count ({len(chunks)}) does not match embeddings count ({len(embeddings)})."
            )
        if not chunks:
            return 0

        for start in range(0, len(chunks), batch_size):
            end = start + batch_size
            batch_chunks = chunks[start:end]
            batch_embs = list(embeddings[start:end])

            ids = [c["id"] for c in batch_chunks]
            documents = [c["text"] for c in batch_chunks]
            metadatas = [_sanitize_metadata(c["metadata"]) for c in batch_chunks]

            self.collection.upsert(
                ids=ids,
                documents=documents,
                embeddings=batch_embs,
                metadatas=metadatas,
            )

        logger.info(
            "Upserted %d chunks into collection '%s' (total=%d)",
            len(chunks),
            self.collection_name,
            self.count(),
        )
        return len(chunks)

    def get_all_documents(self) -> List[Dict[str, Any]]:
        """Fetch all stored chunks (used to build the in-memory BM25 index)."""
        total = self.count()
        if total == 0:
            return []

        records = self.collection.get(include=["documents", "metadatas"])
        ids = records.get("ids") or []
        docs = records.get("documents") or []
        metas = records.get("metadatas") or []

        results: List[Dict[str, Any]] = []
        for idx, cid in enumerate(ids):
            results.append(
                {
                    "id": cid,
                    "text": docs[idx] if idx < len(docs) else "",
                    "metadata": metas[idx] if idx < len(metas) else {},
                }
            )
        return results

    def query(
        self,
        query_embedding: List[float],
        top_k: int = 5,
        category_filter: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Query ChromaDB with cosine distance converted to similarity [0, 1]."""
        total = self.count()
        if total == 0:
            return []

        n_results = min(max(top_k, 1), total)
        where_clause = {"category": category_filter} if category_filter else None

        raw = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
            where=where_clause,
            include=["documents", "metadatas", "distances"],
        )

        ids = (raw.get("ids") or [[]])[0]
        docs = (raw.get("documents") or [[]])[0]
        metas = (raw.get("metadatas") or [[]])[0]
        dists = (raw.get("distances") or [[]])[0]

        results: List[Dict[str, Any]] = []
        for idx, cid in enumerate(ids):
            distance = float(dists[idx]) if idx < len(dists) else 1.0
            # Chroma cosine distance = 1 - cosine_similarity
            cosine_similarity = max(0.0, min(1.0, 1.0 - distance))
            results.append(
                {
                    "id": cid,
                    "text": docs[idx] if idx < len(docs) else "",
                    "metadata": metas[idx] if idx < len(metas) else {},
                    "distance": round(distance, 4),
                    "vector_score": round(cosine_similarity, 4),
                }
            )
        return results


def _sanitize_metadata(meta: Dict[str, Any]) -> Dict[str, str | int | float | bool]:
    """Ensure all metadata values conform to ChromaDB primitive types."""
    clean: Dict[str, str | int | float | bool] = {}
    for k, v in meta.items():
        if v is None:
            clean[k] = ""
        elif isinstance(v, (str, int, float, bool)):
            clean[k] = v
        else:
            clean[k] = str(v)
    return clean
