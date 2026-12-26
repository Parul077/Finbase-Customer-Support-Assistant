"""Document-aware chunking with section tracking, FAQ isolation, and table preservation."""

from __future__ import annotations

import hashlib
import logging
import re
from typing import Any, Dict, List, Optional, Tuple

from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.services.preprocessing import (
    FAQ_HEADER_PATTERN,
    SECTION_HEADING_PATTERN,
    extract_policy_codes,
)

logger = logging.getLogger(__name__)


def _make_chunk_id(source: str, page: int, chunk_type: str, index: int, text: str) -> str:
    """Create a deterministic, collision-free chunk identifier."""
    digest = hashlib.sha1(f"{source}:{page}:{chunk_type}:{index}:{text[:120]}".encode("utf-8")).hexdigest()[:12]
    stem = source.replace(".pdf", "")
    return f"{stem}_p{page:02d}_{chunk_type}_{index:03d}_{digest}"


def _split_into_sections_and_faqs(
    page_text: str, initial_section: str
) -> Tuple[List[Dict[str, str]], str]:
    """Split a page's cleaned text into logical section blocks and FAQ units."""
    lines = page_text.splitlines()
    blocks: List[Dict[str, str]] = []
    current_section = initial_section or "General Policy"
    current_type = "section"
    current_faq_id = ""
    current_lines: List[str] = []

    def flush() -> None:
        content = "\n".join(current_lines).strip()
        if content:
            blocks.append(
                {
                    "section": current_section,
                    "chunk_type": current_type,
                    "faq_id": current_faq_id,
                    "text": content,
                }
            )
        current_lines.clear()

    for line in lines:
        stripped = line.strip()
        if not stripped:
            if current_lines and current_lines[-1] != "":
                current_lines.append("")
            continue

        # Detect new FAQ entry (keep each Q&A intact as one unit)
        faq_match = FAQ_HEADER_PATTERN.match(stripped)
        if faq_match:
            flush()
            current_type = "faq"
            current_faq_id = faq_match.group(1)
            current_lines.append(stripped)
            continue

        # Detect new section heading
        if SECTION_HEADING_PATTERN.match(stripped):
            flush()
            current_section = stripped
            current_type = "section"
            current_faq_id = ""
            current_lines.append(stripped)
            continue

        current_lines.append(stripped)

    flush()
    return blocks, current_section


def _build_context_header(meta: Dict[str, Any], section: str, chunk_type: str) -> str:
    """Prepend concise provenance header to boost retrieval precision and grounding."""
    parts = [
        f"Document: {meta.get('document_title', meta.get('source', 'FinBase Policy'))}",
        f"Section: {section}",
    ]
    if chunk_type == "table":
        parts.append("Type: Structured Fee/Rate Table")
    elif chunk_type == "faq":
        parts.append("Type: Official Policy FAQ")
    return " | ".join(parts)


def _normalize_dedup_key(text: str) -> str:
    """Create a normalized content key to avoid storing verbatim duplicate chunks."""
    # Remove operational case/query numbering only for dedup comparison? NO:
    # keep distinct policy codes intact, only collapse exact text duplicates.
    return re.sub(r"\s+", " ", text.lower()).strip()


def chunk_documents(
    cleaned_documents: List[Dict[str, Any]],
    chunk_size: int = 800,
    chunk_overlap: int = 120,
    deduplicate_exact: bool = True,
) -> List[Dict[str, Any]]:
    """Convert cleaned documents into traceable chunks with rich metadata."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", "; ", " ", ""],
        length_function=len,
    )

    all_chunks: List[Dict[str, Any]] = []
    seen_exact_hashes = set()
    global_index = 0

    for doc in cleaned_documents:
        running_section = "Overview & Document Control"
        doc_chunk_count = 0

        for page in doc["pages"]:
            page_meta = page.get("metadata", {})
            source = page_meta.get("source", "unknown.pdf")
            page_num = int(page_meta.get("page", 1))
            page_text = page.get("text", "")

            # 1) Split text into section-aware and FAQ-aware blocks
            blocks, running_section = _split_into_sections_and_faqs(
                page_text, running_section
            )

            for block in blocks:
                block_text = block["text"].strip()
                if len(block_text) < 25:
                    continue

                section = block["section"]
                chunk_type = block["chunk_type"]
                faq_id = block["faq_id"]

                # Keep FAQ Q&A pairs intact unless unusually long
                if chunk_type == "faq" and len(block_text) <= max(chunk_size * 1.4, 1000):
                    sub_chunks = [block_text]
                elif len(block_text) <= chunk_size:
                    sub_chunks = [block_text]
                else:
                    sub_chunks = splitter.split_text(block_text)

                for part_idx, sub in enumerate(sub_chunks):
                    sub = sub.strip()
                    if len(sub) < 25:
                        continue

                    # Skip verbatim duplicate content within the same document
                    dedup_key = _normalize_dedup_key(f"{source}|{sub}")
                    if deduplicate_exact and dedup_key in seen_exact_hashes:
                        continue
                    seen_exact_hashes.add(dedup_key)

                    header = _build_context_header(page_meta, section, chunk_type)
                    enriched_text = f"{header}\n{sub}" if header not in sub else sub

                    policy_codes = extract_policy_codes(sub)
                    chunk_id = _make_chunk_id(source, page_num, chunk_type, doc_chunk_count, sub)

                    chunk_metadata = {
                        "chunk_id": chunk_id,
                        "source": source,
                        "category": page_meta.get("category", "general"),
                        "display_category": page_meta.get("display_category", "General"),
                        "document_title": page_meta.get("document_title", source),
                        "document_code": page_meta.get("document_code", ""),
                        "effective_date": page_meta.get("effective_date", "2026-10-01"),
                        "page": page_num,
                        "section": section[:200],
                        "chunk_type": chunk_type,
                        "faq_id": faq_id,
                        "policy_codes": ", ".join(policy_codes),
                        "file_hash": page_meta.get("file_hash", ""),
                        "part_index": part_idx,
                    }

                    all_chunks.append(
                        {
                            "id": chunk_id,
                            "text": enriched_text,
                            "raw_text": sub,
                            "metadata": chunk_metadata,
                        }
                    )
                    doc_chunk_count += 1
                    global_index += 1

            # 2) Store each extracted structured table as dedicated table chunk(s)
            for tbl in page.get("tables", []):
                tbl_text = tbl.get("text", "").strip()
                if not tbl_text:
                    continue

                table_section = page_meta.get("section", running_section)
                if len(tbl_text) <= max(chunk_size * 1.5, 1200):
                    tbl_parts = [tbl_text]
                else:
                    # Keep table summary header on every split part
                    tbl_lines = tbl_text.splitlines()
                    summary_line = tbl_lines[0] if tbl_lines else ""
                    body = "\n".join(tbl_lines[1:])
                    raw_parts = splitter.split_text(body)
                    tbl_parts = [f"{summary_line}\n{p}" for p in raw_parts if p.strip()]

                for part_idx, part in enumerate(tbl_parts):
                    dedup_key = _normalize_dedup_key(f"{source}|table|{part}")
                    if deduplicate_exact and dedup_key in seen_exact_hashes:
                        continue
                    seen_exact_hashes.add(dedup_key)

                    header = _build_context_header(page_meta, table_section, "table")
                    enriched_text = f"{header}\n{part}"
                    policy_codes = extract_policy_codes(part)
                    chunk_id = _make_chunk_id(source, page_num, "table", doc_chunk_count, part)

                    all_chunks.append(
                        {
                            "id": chunk_id,
                            "text": enriched_text,
                            "raw_text": part,
                            "metadata": {
                                "chunk_id": chunk_id,
                                "source": source,
                                "category": page_meta.get("category", "general"),
                                "display_category": page_meta.get("display_category", "General"),
                                "document_title": page_meta.get("document_title", source),
                                "document_code": page_meta.get("document_code", ""),
                                "effective_date": page_meta.get("effective_date", "2026-10-01"),
                                "page": page_num,
                                "section": table_section[:200],
                                "chunk_type": "table",
                                "faq_id": "",
                                "policy_codes": ", ".join(policy_codes),
                                "file_hash": page_meta.get("file_hash", ""),
                                "part_index": part_idx,
                            },
                        }
                    )
                    doc_chunk_count += 1
                    global_index += 1

        logger.info("Chunked %s into %d chunks", doc["source"], doc_chunk_count)

    return all_chunks


def summarize_chunks(chunks: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Return distribution stats across documents and chunk types."""
    by_source: Dict[str, int] = {}
    by_type: Dict[str, int] = {}
    total_chars = 0

    for c in chunks:
        src = c["metadata"].get("source", "unknown")
        ctype = c["metadata"].get("chunk_type", "section")
        by_source[src] = by_source.get(src, 0) + 1
        by_type[ctype] = by_type.get(ctype, 0) + 1
        total_chars += len(c.get("text", ""))

    return {
        "total_chunks": len(chunks),
        "avg_chunk_chars": round(total_chars / len(chunks), 1) if chunks else 0.0,
        "by_source": dict(sorted(by_source.items())),
        "by_type": dict(sorted(by_type.items())),
    }
