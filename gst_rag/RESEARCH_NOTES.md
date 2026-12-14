# Research notes behind the design (Dec 2026)

These are the findings that shaped the GST RAG, kept so a new project doesn't have to redo the research.
- **[V]** = verified in the source.
- **(search)** = taken from search summaries only; re-check before relying on it.

## What wins for statutes, regulations and tax law

- **Point-in-time (versioned) retrieval is the biggest single effect.**
  - FiscalQA Pro (French tax code, 32K article versions): plain RAG found the version in force on the question's date 0% of the time; filtering by date reached 98.3% [V] ([arXiv 2608.09393](https://arxiv.org/pdf/2608.09393)).
  - LawInForce-eCFR: retrieving authority, then version, then passage lifted Recall@1 from 2.8% to 30.9% [V] ([ACL 2026](https://aclanthology.org/2026.aacl-long.42.pdf)).
  - **→ Here:** date filter, the rate table replayed by effective date, and amendment chains.
- **Structure-aware chunking beats clever chunking.**
  - On the German Civil Code, section and sub-section chunks scored best (R@10 0.46–0.47) and fixed windows were last [V] ([arXiv 2605.19806](https://arxiv.org/html/2605.19806)).
  - NitiBench, which includes Thai tax, found the same (search) ([arXiv 2502.10868](https://arxiv.org/html/2502.10868v2)).
  - **→ Here:** units are whole sections or top-level sub-sections, and notifications are split by paragraph groups.
- **Contextual retrieval** (Anthropic): retrieval failures fell 35% with contextual embeddings, 49% adding BM25, and 67% adding reranking [V] ([post](https://www.anthropic.com/engineering/contextual-retrieval)).
  - **→ Here:** deterministic citation headers instead of LLM-written context. They're cheaper and can't hallucinate.
- **Issue spotting beats HyDE for scenario queries.** On Stanford legal benchmarks, rewriting the question into legal issues gave +6 to +10 points recall@10 (search) ([alphaXiv 2505.03970](https://www.alphaxiv.org/overview/2505.03970v1)).
  - The 2026 project's own test found that HyDE (writing a generic hypothetical answer) hurt.
  - **→ Here:** `pipeline.spot()` splits the question into issues and statute-style queries.
- **Agentic / multi-turn search** helps implicit, multi-issue legal queries (search) ([arXiv 2601.17692](https://www.arxiv.org/pdf/2601.17692)). Reserved for deep-research mode.
- **GraphRAG:** weak, self-reported evidence (search).
  - **→ Here:** a small deterministic amendment graph instead of an LLM-built knowledge graph.
- **Rerankers only help if strong.** LegalBench-RAG saw a weak reranker *lower* recall (search) ([arXiv 2408.10343](https://arxiv.org/html/2408.10343v1)).
  - **→ Here:** Qwen3-Reranker-0.6B measured +8 points (79% → 87% recall@10), so it stays.
- **Retrieval drives answer correctness**, and most hallucinations come from retrieval misses (search) ([Legal RAG Bench, arXiv 2603.01710](https://arxiv.org/pdf/2603.01710)).

## Embedding and reranker models

**MLEB legal retrieval benchmark** (NDCG@10, Oct 2025) [V] ([arXiv 2510.19365](https://arxiv.org/html/2510.19365v1)):

| Model | Score |
|---|---|
| Kanon 2 | 86.0 (hosted) |
| Voyage 3 Large | 85.7 (hosted) |
| Qwen3-Embedding-8B | 83.0 (open) |
| Qwen3-Embedding-4B | 82.0 (open) |
| Qwen3-Embedding-0.6B | 77.1 (open, CPU-friendly; used now) |
| BGE-M3 | 69.4 (used in the 2026 project; ranked 18th) |

**Rerankers** on English retrieval (search, [Qwen blog](https://qwenlm.github.io/blog/qwen3-embedding)): Qwen3-Reranker-4B 69.8 vs bge-reranker-v2-m3 about 58.

**→ On the 3090:** try Qwen3-Embedding-4B/8B and Qwen3-Reranker-4B, and measure each.

## Rates: use a table, not RAG

- No official machine-readable GST rate dataset exists. CBIC and the GST Council publish only PDFs (search).
- Pure RAG fails "as on date D" questions (see above).
- **Design:** parse the schedules into rows, replay amending notifications (insert / omit / substitute) by their effective date, and answer with SQL plus the verbatim amendment chain.
- The GST 2.0 base is 9/2025-CT(R), effective 22 Sep 2025, which superseded 1/2017-CT(R). It was later amended by 19/2025 (tobacco, from 1 Feb 2026), 1/2026 and 2/2026.

## PDF to text

- Speed on CPU (search, [Docling paper](https://arxiv.org/html/2501.17887v1)): Docling about 3 s/page, MinerU 3.3, Marker over 16.
- For tables, PaddleOCR-VL and MinerU lead the OmniDocBench benchmark (search).
- CBIC documents are mostly born-digital. PyMuPDF text and its table finder were enough: the rate schedules parsed with complete S.No. sequences. Tesseract handles the 18 scanned documents.

## Evaluation pitfalls

- Never test on questions generated from your own passages: that leak inflated the 2026 scores.
- Accept several valid references per question.
- Score rates and numbers deterministically, not with an LLM judge, which shares the model's date bias (FiscalQA).
- Calibrate any LLM judge against at least 100 human-labelled items. RAGAS faithfulness is sensitive to claim-extraction errors (search).
- Include questions whose answer changed over time, e.g. before and after 22 Sep 2025.

## Indian context

- Taxmann.AI with IIT Kharagpur built about 100 expert tax questions in Issue–Rule–Application–Conclusion form. That question style is worth borrowing (search).
- CBIC's official GST rate and sector FAQs (cbic-gst.gov.in) are used in `eval/gold_v0.jsonl`. They date from 2017–19, so each carries an as-of date.
- Courts now penalise unverified AI citations: Supreme Court (Jul 2026), Gujarat HC GST case (Aug 2026), Bombay HC (Jan 2026). Citations you can verify are the product's main differentiator.
- Market gaps (Sep 2026 review):
  - Customs/excise amendment chains and citations valid "as amended" are mostly open.
  - No vendor publishes a hallucination rate.
  - No legal-content API over CBIC exists.
