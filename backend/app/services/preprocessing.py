"""Text cleaning and normalization tailored for FinBase financial PDFs.

Handles real artifacts observed in the six FinBase PDFs:
1. Corrupted Indian Rupee symbol extracted as ASCII 'I' before numbers (e.g., I1,00,000 -> ₹1,00,000, I1L -> ₹1L).
2. Literal Markdown formatting leaking into PDF text (e.g., **0.50% p.a.**, [Section 1](#section-1)).
3. Unnecessary Table-of-Contents anchor bullets that pollute retrieval embeddings.
4. Broken PDF line wraps inside sentences while preserving headings, bullets, FAQ boundaries, and financial figures.
5. Repeated page headers/footers and stray page numbers.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Tuple

# Matches corrupted Rupee glyph 'I' immediately preceding a numeric amount
# Examples matched: I1,000, I50,00,000, I100, I1L, I10.5, I25,000
# Avoids matching identifiers like 'ISO', 'IMPS', 'ITR', 'ID', 'IFSC', or section codes.
_RUPEE_I_PATTERN = re.compile(
    r"(?<![A-Za-z0-9_])I(?=\d[\d,]*(?:\.\d+)?(?:\s*(?:L|Cr|k|K|lakh|lakhs|crore|crores|/-))?(?![A-Za-z0-9]))"
)

# Replacement glyph fallback (e.g., □, ■, U+FFFD) immediately before a number
_RUPEE_GLYPH_PATTERN = re.compile(r"[\u25a0\u25a1\ufffd](?=\d)")

# Literal markdown bold/italic markers (e.g., **T+2 business days**)
_MARKDOWN_BOLD_PATTERN = re.compile(r"\*\*([^*]+)\*\*")

# Markdown TOC links (e.g., • [Section 1: Policy Clause 1](#section-1))
_TOC_LINK_LINE_PATTERN = re.compile(r"^\s*[•\-\*]?\s*\[[^\]]+\]\(#[^)]+\)\s*$")

# Standalone page number lines (e.g., "Page 4 of 25", "4 / 25", "4")
_PAGE_NUMBER_LINE_PATTERN = re.compile(
    r"^\s*(?:page\s+\d+(?:\s+of\s+\d+)?|\d+\s*/\s*\d+|\d{1,3})\s*$",
    re.IGNORECASE,
)

# Section heading detectors
SECTION_HEADING_PATTERN = re.compile(
    r"^(?:Section\s+(?:[A-Z0-9\.\-]+):\s*.+|\d+\.\d+(?:\.\d+)?\s+[A-Z][^\n]{2,100})$"
)

# Policy clause / reference code detector
POLICY_CODE_PATTERN = re.compile(
    r"\b((?:FB-[A-Z]{2,5}-[A-Z0-9\-]+|(?:PL|CC|FDW|WLTH|PAY|SAV|KYC|WLT|SEC|REG)-[A-Z0-9\-]{2,16}))\b"
)

# FAQ item header detector (e.g., Q001: ..., Q057: ...)
FAQ_HEADER_PATTERN = re.compile(r"^(Q\d{1,4})\s*:\s*(.+)$")


def fix_currency_symbols(text: str) -> str:
    """Restore corrupted Rupee symbols (e.g., 'I1,00,000' -> '₹1,00,000')."""
    if not text:
        return ""
    text = _RUPEE_GLYPH_PATTERN.sub("₹", text)
    text = _RUPEE_I_PATTERN.sub("₹", text)
    return text


def strip_markdown_artifacts(text: str) -> str:
    """Remove literal Markdown bold markers and TOC anchor lines."""
    if not text:
        return ""
    text = _MARKDOWN_BOLD_PATTERN.sub(r"\1", text)
    # Convert inline markdown links [Label](url) -> Label
    text = re.sub(r"\[([^\]]+)\]\(#[^)]+\)", r"\1", text)
    return text


def _is_structural_line(line: str) -> bool:
    """Return True if a line begins a heading, bullet, numbered item, FAQ, or table row."""
    stripped = line.strip()
    if not stripped:
        return True
    if SECTION_HEADING_PATTERN.match(stripped):
        return True
    if FAQ_HEADER_PATTERN.match(stripped):
        return True
    if stripped.startswith(("•", "-", "*", "Table Summary (")):
        return True
    if re.match(r"^\d+[\.\)]\s+", stripped):
        return True
    if re.match(
        r"^(Document Code|Effective Date|Issuing Authority|Classification|Table of Contents)\s*:",
        stripped,
        re.I,
    ):
        return True
    if "|" in stripped:
        return True
    return False


def reflow_broken_lines(text: str) -> str:
    """Join lines broken mid-sentence by PDF layout while preserving structure."""
    raw_lines = [ln.rstrip() for ln in text.replace("\r\n", "\n").replace("\r", "\n").split("\n")]

    filtered_lines: List[str] = []
    skipping_toc = False

    for line in raw_lines:
        stripped = line.strip()

        # Filter TOC heading + its markdown anchor entries
        if stripped.lower() == "table of contents":
            skipping_toc = True
            continue
        if skipping_toc:
            if _TOC_LINK_LINE_PATTERN.match(stripped) or not stripped:
                continue
            skipping_toc = False

        if _TOC_LINK_LINE_PATTERN.match(stripped):
            continue
        if _PAGE_NUMBER_LINE_PATTERN.match(stripped):
            continue

        filtered_lines.append(stripped)

    if not filtered_lines:
        return ""

    merged: List[str] = []
    for line in filtered_lines:
        if not line:
            if merged and merged[-1] != "":
                merged.append("")
            continue

        if not merged or merged[-1] == "" or _is_structural_line(line):
            merged.append(line)
            continue

        prev = merged[-1]
        # Keep heading lines standalone so they are never glued to body text
        if SECTION_HEADING_PATTERN.match(prev) or re.match(
            r"^(Document Code|Effective Date|Issuing Authority|Classification)\s*:",
            prev,
            re.I,
        ):
            merged.append(line)
            continue

        # Repair hyphenated word breaks across lines (e.g., "pre-\npayment")
        if prev.endswith("-") and len(prev) > 2 and prev[-2].isalpha() and line[0].islower():
            merged[-1] = prev[:-1] + line
        else:
            # Join wrapped sentence fragments cleanly
            merged[-1] = f"{prev} {line}"

    cleaned = "\n".join(merged)
    # Collapse excess spaces (keep newlines)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    # Collapse 3+ blank lines to 2
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def clean_text(text: str) -> str:
    """Full cleaning pipeline for a single block of PDF text."""
    if not text:
        return ""
    text = text.replace("\xa0", " ").replace("\u200b", "")
    text = text.replace("\u2013", "-").replace("\u2014", "—")
    text = fix_currency_symbols(text)
    text = strip_markdown_artifacts(text)
    text = reflow_broken_lines(text)
    return text


def clean_table_text(table_text: str) -> str:
    """Clean structured table text while preserving row line boundaries."""
    if not table_text:
        return ""
    table_text = table_text.replace("\xa0", " ").replace("\u200b", "")
    table_text = fix_currency_symbols(table_text)
    table_text = strip_markdown_artifacts(table_text)
    lines = [re.sub(r"[ \t]{2,}", " ", ln).strip() for ln in table_text.splitlines()]
    return "\n".join(ln for ln in lines if ln).strip()


def extract_policy_codes(text: str) -> List[str]:
    """Extract unique policy/clause reference codes appearing in a text block."""
    seen: List[str] = []
    for match in POLICY_CODE_PATTERN.findall(text):
        if match not in seen:
            seen.append(match)
    return seen[:10]


def detect_section_heading(text: str) -> str | None:
    """Return the first section heading found in a text block, if any."""
    for line in text.splitlines():
        stripped = line.strip()
        if SECTION_HEADING_PATTERN.match(stripped):
            return stripped
    return None


def _normalize_signature(text: str) -> str:
    return re.sub(r"\W+", " ", text.lower()).strip()


def preprocess_documents(
    loaded_documents: List[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """Clean all loaded PDF documents and compute preprocessing diagnostics."""
    stats = {
        "documents": len(loaded_documents),
        "pages": 0,
        "tables_cleaned": 0,
        "rupee_fixes": 0,
        "chars_before": 0,
        "chars_after": 0,
    }

    cleaned_documents: List[Dict[str, Any]] = []

    for doc in loaded_documents:
        cleaned_pages: List[Dict[str, Any]] = []
        active_section = "Overview & Document Control"

        for page in doc["pages"]:
            raw_text = page.get("text", "")
            stats["pages"] += 1
            stats["chars_before"] += len(raw_text)
            stats["rupee_fixes"] += len(_RUPEE_I_PATTERN.findall(raw_text))

            cleaned_page_text = clean_text(raw_text)
            stats["chars_after"] += len(cleaned_page_text)

            # Update running section heading if a new heading appears on this page
            found_heading = detect_section_heading(cleaned_page_text)
            page_meta = dict(page.get("metadata", {}))
            page_meta["start_section"] = active_section
            if found_heading:
                # Track last heading on the page to carry forward to next page
                all_headings = [
                    ln.strip()
                    for ln in cleaned_page_text.splitlines()
                    if SECTION_HEADING_PATTERN.match(ln.strip())
                ]
                page_meta["section"] = all_headings[0]
                active_section = all_headings[-1]
            else:
                page_meta["section"] = active_section

            # Clean structured tables on this page
            cleaned_tables: List[Dict[str, Any]] = []
            seen_table_sigs = set()
            for tbl in page.get("tables", []):
                ct = clean_table_text(tbl.get("text", ""))
                if not ct:
                    continue
                sig = _normalize_signature(ct)
                if sig in seen_table_sigs:
                    continue
                seen_table_sigs.add(sig)
                stats["tables_cleaned"] += 1
                cleaned_tables.append(
                    {
                        **tbl,
                        "text": ct,
                    }
                )

            cleaned_pages.append(
                {
                    "text": cleaned_page_text,
                    "tables": cleaned_tables,
                    "metadata": page_meta,
                }
            )

        cleaned_documents.append(
            {
                **doc,
                "pages": cleaned_pages,
            }
        )

    return cleaned_documents, stats
