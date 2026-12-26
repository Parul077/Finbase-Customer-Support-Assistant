"""Unit tests for BM25 indexing, query rewriting, and near-duplicate suppression."""

from app.services.retriever import (
    BM25Index,
    _suppress_near_duplicates,
    detect_preferred_categories,
    rewrite_followup_query,
)


def test_bm25_ranks_exact_policy_code_and_error_first():
    index = BM25Index()
    index.build(
        [
            {
                "id": "1",
                "text": "Fixed deposit senior citizens receive 8.00% p.a. for 1 to 2 years.",
                "metadata": {"source": "sample_1.pdf", "category": "fixed_deposits_wealth"},
            },
            {
                "id": "2",
                "text": "UPI error code U30 PAY-ERR-402 Beneficiary Bank Offline Retry in 15 mins.",
                "metadata": {"source": "sample_2.pdf", "category": "payments_upi"},
            },
        ]
    )
    hits = index.search("What does U30 mean?", top_k=2)
    assert len(hits) == 1
    assert hits[0][0]["id"] == "2"


def test_followup_query_rewriting():
    history = [
        {"role": "user", "content": "What is the interest rate for a 1-year fixed deposit?"},
        {"role": "assistant", "content": "7.50% p.a. for regular customers."},
    ]
    rewritten = rewrite_followup_query("What about senior citizens?", history=history)
    assert "fixed deposit" in rewritten.lower()
    assert "senior citizens" in rewritten.lower()


def test_category_detection_supports_multiple_categories():
    cats = detect_preferred_categories("What is the foreclosure charge on a personal loan?")
    assert "personal_loans" in cats

    multi = detect_preferred_categories("What are the UPI transfer limits and KYC documents?")
    assert "payments_upi" in multi
    assert "kyc_security" in multi


def test_suppress_near_duplicates_removes_clone_faqs():
    candidates = [
        {
            "id": "q1",
            "text": "Q010: What is minimum credit score? (Operational case 10) Bureau score 720 required.",
            "metadata": {"source": "sample_5.pdf"},
        },
        {
            "id": "q2",
            "text": "Q057: What is minimum credit score? (Operational case 57) Bureau score 720 required.",
            "metadata": {"source": "sample_5.pdf"},
        },
        {
            "id": "s1",
            "text": "Section 4.2 Processing Fee: 1.5% plus 18% GST minimum ₹1,000 maximum ₹15,000.",
            "metadata": {"source": "sample_5.pdf"},
        },
    ]
    selected = _suppress_near_duplicates(candidates, top_k=2)
    assert [c["id"] for c in selected] == ["q1", "s1"]
