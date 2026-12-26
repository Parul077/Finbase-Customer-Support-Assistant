"""Unit tests for document-aware chunking, FAQ isolation, and table preservation."""

from app.services.chunking import chunk_documents, summarize_chunks


def _sample_cleaned_doc():
    return [
        {
            "source": "sample_5.pdf",
            "metadata": {"source": "sample_5.pdf", "category": "personal_loans"},
            "pages": [
                {
                    "text": (
                        "Section 6: Prepayment and Foreclosure\n"
                        "Foreclosure charge is 3% of outstanding principal before 24 months.\n"
                        "After 24 months, foreclosure charge reduces to 1.5%.\n\n"
                        "Q001: What is the minimum credit score required?\n"
                        "A minimum CIBIL score of 720 is mandatory under Clause PL-REG-001.\n\n"
                        "Q002: What is the processing fee?\n"
                        "Standard processing fee is 1.5% plus 18% GST (min ₹1,000, max ₹15,000)."
                    ),
                    "tables": [
                        {
                            "table_index": 1,
                            "text": (
                                "Table Summary (Loan Slab / Min / Max):\n"
                                "Loan Slab: PL-MICRO | Min: ₹50,000 | Max: ₹1,50,000"
                            ),
                        }
                    ],
                    "metadata": {
                        "source": "sample_5.pdf",
                        "category": "personal_loans",
                        "display_category": "Personal Loans",
                        "document_title": "FinBase Personal Loans Master Policy",
                        "document_code": "FB-POL-PL-2026-V4",
                        "effective_date": "October 1, 2026",
                        "page": 3,
                        "section": "Section 6: Prepayment and Foreclosure",
                        "file_hash": "abc123",
                    },
                }
            ],
        }
    ]


def test_chunking_preserves_sections_faqs_and_tables():
    chunks = chunk_documents(_sample_cleaned_doc(), chunk_size=500, chunk_overlap=80)
    summary = summarize_chunks(chunks)

    assert summary["by_type"]["section"] >= 1
    assert summary["by_type"]["faq"] == 2
    assert summary["by_type"]["table"] == 1

    # Verify policy code metadata extracted on FAQ
    faq_q1 = [c for c in chunks if c["metadata"]["faq_id"] == "Q001"][0]
    assert "PL-REG-001" in faq_q1["metadata"]["policy_codes"]
    assert faq_q1["metadata"]["source"] == "sample_5.pdf"
    assert faq_q1["metadata"]["page"] == 3


def test_chunking_deduplicates_verbatim_chunks():
    doc = _sample_cleaned_doc()
    # Duplicate the exact same page content on page 4
    dup_page = {**doc[0]["pages"][0], "metadata": {**doc[0]["pages"][0]["metadata"], "page": 4}}
    doc[0]["pages"].append(dup_page)

    chunks = chunk_documents(doc, chunk_size=500, chunk_overlap=80, deduplicate_exact=True)
    # Exact duplicates should not double the total chunk count
    single_chunks = chunk_documents(_sample_cleaned_doc(), chunk_size=500, chunk_overlap=80)
    assert len(chunks) == len(single_chunks)
