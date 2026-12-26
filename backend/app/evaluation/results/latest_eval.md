# FinBase RAG Evaluation Report

- **Generated At:** 2026-12-26T12:23:12.505515+00:00
- **Dataset:** `test_questions.json` (30 questions: 26 answerable, 4 unanswerable)
- **Embedding Model:** `sentence-transformers/all-MiniLM-L6-v2`
- **LLM / Synthesizer:** `extractive_fallback`
- **Primary Mode:** `hybrid` (Top-K=5, near-dup suppression=True)

## Primary Configuration Metrics

| Metric | Value |
| --- | ---: |
| Hit@5 (Source PDF) | 100.0% |
| Precision@5 | 97.7% |
| Recall@5 | 100.0% |
| MRR (Mean Reciprocal Rank) | 1.0000 |
| Key Fact Coverage | 91.7% |
| Citation Accuracy | 100.0% |
| Numeric Groundedness | 100.0% |
| Abstention Accuracy (Out-of-domain) | 100.0% |
| Hallucination Rate (Out-of-domain) | 0.0% |
| Avg End-to-End Latency | 773.3 ms |

## Configuration Ablation Comparison

| Configuration | Mode | K | Hit@K | Precision@K | Recall@K | MRR | Citation Acc | Fact Cov | Abstain Acc | Avg ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| hybrid_rrf_dedup_k5 | hybrid | 5 | 100.0% | 97.7% | 100.0% | 1.0000 | 100.0% | 91.7% | 100.0% | 773.3 |
| vector_only_dedup_k5 | vector | 5 | 100.0% | 94.6% | 100.0% | 1.0000 | 100.0% | 94.9% | 50.0% | 51.1 |
| vector_only_nodedup_k5 | vector | 5 | 100.0% | 97.7% | 100.0% | 1.0000 | 100.0% | 93.9% | 50.0% | 41.4 |
| hybrid_rrf_nodedup_k5 | hybrid | 5 | 100.0% | 100.0% | 100.0% | 1.0000 | 100.0% | 91.3% | 100.0% | 46.3 |
| hybrid_rrf_dedup_k3 | hybrid | 3 | 100.0% | 98.7% | 100.0% | 1.0000 | 100.0% | 93.6% | 100.0% | 60.3 |
| hybrid_rrf_dedup_k7 | hybrid | 7 | 100.0% | 94.4% | 100.0% | 1.0000 | 100.0% | 91.7% | 100.0% | 72.6 |

## Per-Question Results (Primary Configuration)

| ID | Type | Expected Source | Recall@K | Fact Cov | Citation | Status |
| --- | --- | --- | ---: | ---: | --- | --- |
| Q01 | direct_factual | sample_1.pdf | 1.00 | 100% | Yes | PASS |
| Q02 | numerical | sample_1.pdf | 1.00 | 100% | Yes | PASS |
| Q03 | conditional | sample_1.pdf | 1.00 | 100% | Yes | PASS |
| Q04 | conditional | sample_1.pdf | 1.00 | 100% | Yes | PASS |
| Q05 | direct_factual | sample_1.pdf | 1.00 | 100% | Yes | PASS |
| Q06 | direct_factual | sample_2.pdf | 1.00 | 100% | Yes | PASS |
| Q07 | conditional | sample_2.pdf | 1.00 | 100% | Yes | PASS |
| Q08 | paraphrased | sample_2.pdf | 1.00 | 50% | Yes | PARTIAL |
| Q09 | direct_factual | sample_2.pdf | 1.00 | 100% | Yes | PASS |
| Q10 | direct_factual | sample_2.pdf | 1.00 | 100% | Yes | PASS |
| Q11 | direct_factual | sample_3.pdf | 1.00 | 50% | Yes | PARTIAL |
| Q12 | comparison | sample_3.pdf | 1.00 | 75% | Yes | PASS |
| Q13 | numerical | sample_3.pdf | 1.00 | 75% | Yes | PASS |
| Q14 | numerical | sample_3.pdf | 1.00 | 100% | Yes | PASS |
| Q15 | direct_factual | sample_4.pdf | 1.00 | 100% | Yes | PASS |
| Q16 | numerical | sample_4.pdf | 1.00 | 100% | Yes | PASS |
| Q17 | numerical | sample_4.pdf | 1.00 | 100% | Yes | PASS |
| Q18 | direct_factual | sample_4.pdf | 1.00 | 100% | Yes | PASS |
| Q19 | conditional | sample_5.pdf | 1.00 | 100% | Yes | PASS |
| Q20 | numerical | sample_5.pdf | 1.00 | 100% | Yes | PASS |
| Q21 | comparison | sample_5.pdf | 1.00 | 67% | Yes | PASS |
| Q22 | direct_factual | sample_5.pdf | 1.00 | 67% | Yes | PASS |
| Q23 | multi_condition | sample_6.pdf | 1.00 | 100% | Yes | PASS |
| Q24 | multi_condition | sample_6.pdf | 1.00 | 100% | Yes | PASS |
| Q25 | conditional | sample_6.pdf | 1.00 | 100% | Yes | PASS |
| Q26 | unanswerable | Abstain | — | — | Abstained | PASS |
| Q27 | explicit_exclusion | sample_1.pdf | 1.00 | 100% | Yes | PASS |
| Q28 | unanswerable | Abstain | — | — | Abstained | PASS |
| Q29 | unanswerable | Abstain | — | — | Abstained | PASS |
| Q30 | unanswerable | Abstain | — | — | Abstained | PASS |
