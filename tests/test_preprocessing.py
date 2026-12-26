"""Unit tests for FinBase PDF preprocessing and normalization."""

from app.services.preprocessing import (
    clean_text,
    detect_section_heading,
    extract_policy_codes,
    fix_currency_symbols,
    strip_markdown_artifacts,
)


def test_fix_currency_symbols_repairs_rupee_amounts():
    raw = "Deposit I1,000 up to I50,00,000; fee is I500; delay comp I100; above I1L."
    cleaned = fix_currency_symbols(raw)
    assert "₹1,000" in cleaned
    assert "₹50,00,000" in cleaned
    assert "₹500" in cleaned
    assert "₹100" in cleaned
    assert "₹1L" in cleaned


def test_fix_currency_symbols_preserves_legitimate_acronyms():
    raw = "Use IMPS, IFSC, ITR, ISO 27001, ID verification, and I2P rules. No false positives."
    cleaned = fix_currency_symbols(raw)
    assert "IMPS" in cleaned
    assert "IFSC" in cleaned
    assert "ITR" in cleaned
    assert "ISO 27001" in cleaned
    assert "ID verification" in cleaned


def test_strip_markdown_artifacts():
    raw = "Penalty is **1.00%** after **T+2 business days**. See [Section 1](#section-1)."
    cleaned = strip_markdown_artifacts(raw)
    assert "**" not in cleaned
    assert "1.00%" in cleaned
    assert "T+2 business days" in cleaned
    assert "Section 1" in cleaned
    assert "(#section-1)" not in cleaned


def test_clean_text_removes_toc_and_joins_wrapped_lines():
    raw = (
        "Table of Contents\n"
        "• [Section 1: Policy Clause 1](#section-1)\n"
        "• [Section 2: Policy Clause 2](#section-2)\n\n"
        "Section 2: Premature Liquidation and Penalties\n"
        "• A penalty of **1.00%** is deducted from the contracted interest rate\n"
        "applicable for the period the FD actually remained open.\n"
        "4\n"
    )
    cleaned = clean_text(raw)
    assert "Table of Contents" not in cleaned
    assert "#section-1" not in cleaned
    assert "Section 2: Premature Liquidation and Penalties" in cleaned
    assert "1.00%" in cleaned
    assert "rate applicable" in cleaned
    assert "\n4" not in cleaned


def test_extract_policy_codes_and_section_heading():
    sample = "Under Section 6.2, see Document Code FB-POL-PL-2026-V4 and Clause PL-REG-057."
    codes = extract_policy_codes(sample)
    assert "FB-POL-PL-2026-V4" in codes
    assert "PL-REG-057" in codes
    assert detect_section_heading("Section 6.2: Foreclosure Charges\nDetails here") == "Section 6.2: Foreclosure Charges"
