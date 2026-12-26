"""PDF document loader using PyMuPDF with structured table extraction."""

from __future__ import annotations

import hashlib
import logging
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

import pymupdf

from app.config import DEFAULT_EFFECTIVE_DATE, DOCUMENT_CATALOG

logger = logging.getLogger(__name__)


def compute_file_sha256(file_path: Path) -> str:
    """Compute SHA-256 hash of a file for idempotent re-indexing."""
    digest = hashlib.sha256()
    with open(file_path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _clean_cell(value: Any) -> str:
    if value is None:
        return ""
    text = str(value).replace("\r", " ").replace("\n", " ")
    return re.sub(r"\s+", " ", text).strip()


def format_table_rows(raw_table: List[List[Any]]) -> str:
    """Convert a extracted 2D PDF table into row-aligned structured text.

    Converting tables to 'Header: Value | Header: Value' keeps column semantics
    intact for both dense embeddings and LLM reasoning.
    """
    cleaned_rows: List[List[str]] = []
    for row in raw_table:
        cells = [_clean_cell(c) for c in row]
        if any(cells):
            cleaned_rows.append(cells)

    if len(cleaned_rows) < 2:
        return ""

    headers = cleaned_rows[0]
    # Ignore degenerate tables where almost all headers are blank
    if sum(1 for h in headers if h) < 2:
        return ""

    # Normalize column headers (fill blanks with Column N)
    normalized_headers = [
        h if h else f"Column {idx + 1}" for idx, h in enumerate(headers)
    ]

    formatted_lines: List[str] = []
    for row in cleaned_rows[1:]:
        pairs: List[str] = []
        for idx, value in enumerate(row):
            if not value:
                continue
            header = (
                normalized_headers[idx]
                if idx < len(normalized_headers)
                else f"Column {idx + 1}"
            )
            pairs.append(f"{header}: {value}")
        if pairs:
            formatted_lines.append(" | ".join(pairs))

    if not formatted_lines:
        return ""

    return "Table Summary (" + " / ".join(normalized_headers) + "):\n" + "\n".join(
        formatted_lines
    )


def _extract_document_header_metadata(first_page_text: str) -> Dict[str, str]:
    """Extract Document Code, Effective Date, and Issuing Authority if present."""
    meta: Dict[str, str] = {}
    code_match = re.search(r"Document Code:\s*([^\n]+)", first_page_text, re.I)
    if code_match:
        meta["document_code"] = code_match.group(1).strip()

    eff_match = re.search(r"Effective Date:\s*([^\n]+)", first_page_text, re.I)
    if eff_match:
        meta["effective_date"] = eff_match.group(1).strip()
    else:
        meta["effective_date"] = DEFAULT_EFFECTIVE_DATE

    auth_match = re.search(r"Issuing Authority:\s*([^\n]+)", first_page_text, re.I)
    if auth_match:
        meta["issuing_authority"] = auth_match.group(1).strip()

    return meta


def load_pdf_document(pdf_path: Path, extract_tables: bool = True) -> Dict[str, Any]:
    """Load a single PDF into page records plus document-level metadata."""
    pdf_path = Path(pdf_path)
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")

    filename = pdf_path.name
    catalog_entry = DOCUMENT_CATALOG.get(
        filename,
        {
            "category": pdf_path.stem.lower().replace(" ", "_"),
            "display_category": pdf_path.stem.replace("_", " ").title(),
            "title": pdf_path.stem.replace("_", " ").title(),
        },
    )

    file_hash = compute_file_sha256(pdf_path)
    pages: List[Dict[str, Any]] = []
    doc_header_meta: Dict[str, str] = {"effective_date": DEFAULT_EFFECTIVE_DATE}

    with pymupdf.open(str(pdf_path)) as doc:
        page_count = len(doc)
        for page_index, page in enumerate(doc):
            page_number = page_index + 1
            raw_text = page.get_text("text") or ""

            if page_index == 0:
                doc_header_meta = _extract_document_header_metadata(raw_text)

            structured_tables: List[Dict[str, Any]] = []
            if extract_tables:
                try:
                    found = page.find_tables()
                    for t_idx, table in enumerate(found.tables):
                        extracted = table.extract()
                        formatted = format_table_rows(extracted)
                        if formatted:
                            structured_tables.append(
                                {
                                    "table_index": t_idx + 1,
                                    "text": formatted,
                                    "row_count": max(0, len(extracted) - 1),
                                    "headers": [
                                        _clean_cell(c)
                                        for c in (extracted[0] if extracted else [])
                                    ],
                                }
                            )
                except Exception as exc:
                    logger.warning(
                        "Table extraction failed on %s page %d: %s",
                        filename,
                        page_number,
                        exc,
                    )

            metadata = {
                "source": filename,
                "category": catalog_entry["category"],
                "display_category": catalog_entry["display_category"],
                "document_title": catalog_entry["title"],
                "document_code": doc_header_meta.get("document_code", ""),
                "effective_date": doc_header_meta.get(
                    "effective_date", DEFAULT_EFFECTIVE_DATE
                ),
                "page": page_number,
                "total_pages": page_count,
                "file_hash": file_hash,
            }

            pages.append(
                {
                    "text": raw_text,
                    "tables": structured_tables,
                    "metadata": metadata,
                }
            )

    logger.info(
        "Loaded %s (%d pages, %d tables extracted)",
        filename,
        len(pages),
        sum(len(p["tables"]) for p in pages),
    )

    return {
        "source": filename,
        "file_hash": file_hash,
        "metadata": {
            **catalog_entry,
            **doc_header_meta,
            "source": filename,
            "total_pages": len(pages),
            "file_hash": file_hash,
        },
        "pages": pages,
    }


def load_all_pdfs(
    data_dir: Path, extract_tables: bool = True, file_filter: Optional[List[str]] = None
) -> List[Dict[str, Any]]:
    """Load all PDF documents inside data_dir sorted deterministically by name."""
    data_dir = Path(data_dir)
    if not data_dir.exists():
        raise FileNotFoundError(f"Data directory does not exist: {data_dir}")

    pdf_files = sorted(data_dir.glob("*.pdf"))
    if file_filter:
        allowed = set(file_filter)
        pdf_files = [p for p in pdf_files if p.name in allowed]

    if not pdf_files:
        logger.warning("No PDF files found in %s", data_dir)
        return []

    documents: List[Dict[str, Any]] = []
    for pdf_path in pdf_files:
        documents.append(load_pdf_document(pdf_path, extract_tables=extract_tables))

    return documents
