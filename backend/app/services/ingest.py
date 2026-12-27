"""End-to-end idempotent ingestion pipeline (Load -> Clean -> Chunk -> Embed -> Store).

Can be invoked automatically on FastAPI startup (when vector_store is empty or PDFs change)
or manually from the CLI:
    python -m app.services.ingest [--force]
"""

from __future__ import annotations

import argparse
import logging
import time
from typing import Any, Dict, List

from app.config import Settings, get_settings
from app.services.chunking import chunk_documents, summarize_chunks
from app.services.document_loader import compute_file_sha256, load_pdf_document
from app.services.embeddings import EmbeddingService, get_embedding_service
from app.services.preprocessing import preprocess_documents
from app.services.vector_store import VectorStore

logger = logging.getLogger(__name__)


def run_ingestion(
    settings: Settings | None = None,
    force_reindex: bool = False,
    embedding_service: EmbeddingService | None = None,
    vector_store: VectorStore | None = None,
) -> Dict[str, Any]:
    """Run hash-aware idempotent ingestion over all PDFs in settings.data_dir."""
    cfg = settings or get_settings()
    emb = embedding_service or get_embedding_service(settings=cfg)
    store = vector_store or VectorStore(
        persist_dir=cfg.vector_db_path, collection_name=cfg.collection_name
    )

    t0 = time.perf_counter()
    pdf_files = sorted(cfg.data_dir.glob("*.pdf"))
    if not pdf_files:
        raise FileNotFoundError(f"No PDF files found in {cfg.data_dir}")

    # Auto-reset if stored collection was indexed with a different embedding model (avoids dim mismatch!)
    stored_emb_model = store.get_collection_embedding_model()
    model_changed = bool(
        store.count() > 0
        and stored_emb_model != emb.model_name
    )
    if force_reindex or model_changed:
        if model_changed and not force_reindex:
            logger.info(
                "Embedding model changed (%s -> %s); resetting vector store to avoid dimension mismatch.",
                stored_emb_model,
                emb.model_name,
            )
        else:
            logger.info("Force re-index requested; resetting vector store.")
        store.reset()
        existing_hashes: Dict[str, str] = {}
    else:
        existing_hashes = store.get_indexed_file_hashes()

    docs_to_process: List[Dict[str, Any]] = []
    skipped_files: List[str] = []
    replaced_files: List[str] = []

    for pdf_path in pdf_files:
        filename = pdf_path.name
        file_hash = compute_file_sha256(pdf_path)

        if not force_reindex and existing_hashes.get(filename) == file_hash:
            skipped_files.append(filename)
            continue

        if filename in existing_hashes:
            store.delete_by_source(filename)
            replaced_files.append(filename)

        docs_to_process.append(load_pdf_document(pdf_path, extract_tables=True))

    # Remove stale entries for PDFs that were deleted from data_dir
    current_names = {p.name for p in pdf_files}
    for indexed_name in list(existing_hashes.keys()):
        if indexed_name not in current_names:
            store.delete_by_source(indexed_name)

    if not docs_to_process:
        elapsed = round(time.perf_counter() - t0, 2)
        logger.info(
            "Knowledge base is up to date (%d PDFs unchanged, %d chunks stored, %.2fs).",
            len(skipped_files),
            store.count(),
            elapsed,
        )
        return {
            "status": "up_to_date",
            "indexed_files": [],
            "replaced_files": [],
            "skipped_files": skipped_files,
            "total_chunks": store.count(),
            "elapsed_seconds": elapsed,
        }

    cleaned_docs, preprocess_stats = preprocess_documents(docs_to_process)
    chunks = chunk_documents(
        cleaned_docs,
        chunk_size=cfg.chunk_size,
        chunk_overlap=cfg.chunk_overlap,
        deduplicate_exact=True,
    )
    # Stamp embedding model onto every chunk so dimension changes auto-trigger clean re-indexing
    for chunk in chunks:
        chunk["metadata"]["embedding_model"] = emb.model_name
    chunk_summary = summarize_chunks(chunks)

    texts = [c["text"] for c in chunks]
    logger.info("Generating embeddings for %d chunks using %s...", len(texts), emb.model_name)
    embeddings = emb.embed_texts(texts, batch_size=50)

    store.upsert_chunks(chunks, embeddings)
    elapsed = round(time.perf_counter() - t0, 2)

    result = {
        "status": "indexed",
        "indexed_files": [d["source"] for d in docs_to_process],
        "replaced_files": replaced_files,
        "skipped_files": skipped_files,
        "preprocess_stats": preprocess_stats,
        "chunk_summary": chunk_summary,
        "total_chunks": store.count(),
        "embedding_model": emb.model_name,
        "elapsed_seconds": elapsed,
    }
    logger.info(
        "Ingestion complete: %d PDFs -> %d new chunks (total=%d) in %.2fs",
        len(docs_to_process),
        len(chunks),
        store.count(),
        elapsed,
    )
    return result


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    )
    parser = argparse.ArgumentParser(description="Ingest FinBase PDFs into ChromaDB.")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Drop existing collection and re-index all PDFs from scratch.",
    )
    args = parser.parse_args()
    summary = run_ingestion(force_reindex=args.force)
    print("\n=== Ingestion Summary ===")
    for key, val in summary.items():
        print(f"{key}: {val}")


if __name__ == "__main__":
    main()
