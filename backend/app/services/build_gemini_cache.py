"""Build a compact precomputed Gemini embedding cache (gemini_embeddings.npz).

Runs ONCE locally respecting Gemini's Free Tier rate limit (100 embed items/min).
Once committed to backend/data/gemini_embeddings.npz (~1.6 MB float16), Render
loads all 1,036 chunks into ChromaDB in <1 second with ZERO startup API calls!

Usage (from backend/ folder with .env containing GEMINI_API_KEY):
    python -m app.services.build_gemini_cache
"""

from __future__ import annotations

import json
import logging
import re
import time
from pathlib import Path
from typing import List

import numpy as np

from app.config import get_settings
from app.services.embeddings import GeminiEmbeddingService, _l2_normalize

logger = logging.getLogger(__name__)


def _parse_retry_seconds(exc: Exception, default: float = 15.0) -> float:
    m = re.search(r"retry\s+(?:in|delay.*?seconds[:\s]*)\s*(\d+(?:\.\d+)?)", str(exc), re.I)
    if m:
        return min(65.0, float(m.group(1)) + 2.0)
    return default


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(message)s",
    )
    cfg = get_settings()
    if not cfg.has_gemini_key:
        raise SystemExit("ERROR: GEMINI_API_KEY not found in backend/.env")

    chunks_path = cfg.data_dir / "preprocessed_chunks.json"
    if not chunks_path.exists():
        raise SystemExit(f"ERROR: Missing {chunks_path}")

    bundle = json.loads(chunks_path.read_text(encoding="utf-8"))
    chunks = bundle["chunks"]
    total = len(chunks)
    out_path = cfg.data_dir / "gemini_embeddings.npz"
    partial_path = cfg.data_dir / "gemini_embeddings_partial.npy"

    model_name = cfg.gemini_embedding_model
    dim = cfg.gemini_embedding_dim
    svc = GeminiEmbeddingService(
        api_key=cfg.gemini_api_key,
        model_name=model_name,
        output_dimensionality=dim,
    )
    svc._ensure_configured()

    # Resume cleanly if partial file exists
    vectors: List[np.ndarray] = []
    if partial_path.exists():
        existing = np.load(partial_path)
        if existing.shape[0] < total and existing.shape[1] == dim:
            vectors = [existing[i] for i in range(existing.shape[0])]
            logger.info("Resuming from %d / %d cached embeddings...", len(vectors), total)

    batch_size = 25
    # Stay safely under 100 items/min Free Tier (~75 items/min => 20s sleep per 25 items)
    pace_seconds = 20.0
    logger.info(
        "Embedding %d chunks with %s (dim=%d, batch=%d, pacing=%.0fs/batch)...",
        total - len(vectors),
        svc.model_name,
        dim,
        batch_size,
        pace_seconds,
    )

    idx = len(vectors)
    while idx < total:
        batch_chunks = chunks[idx : idx + batch_size]
        texts = [c["text"] for c in batch_chunks]
        t0 = time.perf_counter()

        while True:
            try:
                res = svc._genai.embed_content(
                    model=svc.model_name,
                    content=texts,
                    task_type="retrieval_document",
                    output_dimensionality=dim,
                )
                arr = np.asarray(res["embedding"], dtype=np.float32)
                if arr.ndim == 1:
                    arr = arr.reshape(1, -1)
                arr = _l2_normalize(arr)
                vectors.extend(arr[i] for i in range(arr.shape[0]))
                break
            except Exception as exc:
                wait = _parse_retry_seconds(exc, default=20.0)
                logger.warning("Rate limit / API pause at %d/%d -> sleeping %.1fs (%s)", idx, total, wait, str(exc)[:120])
                time.sleep(wait)

        idx = len(vectors)
        # Save checkpoint after every batch
        np.save(partial_path, np.vstack(vectors).astype(np.float32))
        pct = (idx / total) * 100
        logger.info("Progress: %d / %d (%.1f%%) saved checkpoint.", idx, total, pct)

        if idx < total:
            elapsed = time.perf_counter() - t0
            sleep_for = max(0.0, pace_seconds - elapsed)
            if sleep_for > 0:
                time.sleep(sleep_for)

    final_matrix = np.vstack(vectors).astype(np.float16)
    ids_arr = np.asarray([c["id"] for c in chunks])
    np.savez_compressed(
        out_path,
        embeddings=final_matrix,
        ids=ids_arr,
        model_name=np.asarray(svc.model_name),
        file_hashes=np.asarray(json.dumps(bundle["file_hashes"])),
    )
    if partial_path.exists():
        partial_path.unlink()

    size_kb = out_path.stat().st_size / 1024
    print(f"\nDONE! Saved {out_path} ({size_kb:.1f} KB, shape={final_matrix.shape}, model={svc.model_name})")


if __name__ == "__main__":
    main()
