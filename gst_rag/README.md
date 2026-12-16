# GST Research RAG

A fresh, GST-only retrieval system over official GST documents (CBIC, the GST Council and the GST Network), built in December 2026. It answers questions about Indian GST with verbatim citations. It says what was in force on a given date, and it abstains rather than guesses.

This replaces nothing: the earlier all-CBIC project (`rag/`, `reingest_spec/`, `pilot/`) is parked.

## What's in the corpus

All pulled from taxinformation.cbic.gov.in on 14 Dec 2026 (`acquire.py`):

| Source | Documents |
|---|---|
| Notifications, 8 GST series (Central Tax, CT (Rate), IGST, IGST (Rate), UTGST, UTGST (Rate), Compensation Cess, Cess (Rate)) | 1,318, including 80 corrigenda |
| Circulars | 282 |
| Instructions | 44 |
| Orders (incl. Removal of Difficulty) | 39 |
| Acts, section by section (CGST, IGST, UTGST, Compensation Cess, 101st Amendment, J&K extensions, 2023 amendment acts) | 305 sections |
| Rules, section by section (CGST, IGST, Compensation Cess, Settlement of Funds, UTGST) | 273 sections |
| Forms | 237 (metadata only so far) |

- **Downloaded:** 2,245 files, 462 MB.
- **Server-side gaps:** 3 files the server won't return (30/2017-CT and 2 corrigenda), and 13 listings with no file.
- **Scanned:** 18 documents are image-only and are OCRed with Tesseract (`ocr.py`).

### Added 16 Dec 2026 from Vinamr's sheet (`sources_extra.py`)

| Source | Documents | Weight in answers |
|---|---|---|
| GST Council meetings 1st–56th (2016–2025): agenda papers and minutes, gstcouncil.gov.in | 56 agendas + 56 minutes, 22,644 pages (3,155 scanned pages OCRed) | Council record: recommendations, not law |
| GST Council FAQs | 37 listed, 34 distinct files (3 are listed twice) | Guidance, not law |
| GST Council circulars/advisories | 3 | Guidance, not law |
| GSTN advisories ("News and Updates", services.gst.gov.in), 2017–2026 | 669 listed, 656 distinct (13 posted twice) | Portal procedure, not law |

**Vinamr ji's Drive folder "GST Project 16-12-2026"** (`sources_extra.py drive`; the folder is public by link, so it is listed and downloaded without signing in, and re-running picks up new files): 48 PDFs, 46 distinct.

| Kind | Files | Weight in answers |
|---|---|---|
| Expert commentary: ICAI Background Material on GST Vol. I–II, handbooks (returns, e-way bills, job work, government supplies, agriculture, …), technical guides on GSTR-9/9C, sectoral guides (FMCG, education, healthcare, textiles), a compilation of judicial and advance rulings, an article on GST 2.0 | 19 | Commentary: interpretation, not law (attributed by title) |
| GSTAT: Procedure Rules 2025, bench creation and allocation, members, roster, appeal due-date extension, help desk notice, compilation of instructions | 10 | Official notice (the Procedure Rules themselves are rules) |
| Statute PDFs: CGST Act and Rules, amendment Acts 2018–2024, Finance Act extracts 2024–2026, J&K extension, Settlement of Funds Rules 2017 and 2026 | 17 | Law, but searched after the CBIC section pages, which carry the current amended text |

These are third-party publications (most are ICAI's). They are indexed for internal research and cited by title; republishing their text would need the publishers' permission.

**Search tuning after adding them.** Keyword search used to fetch 100 candidates per retriever; the new material filled that pool before the law could get in (curated recall fell from 0.71 to 0.62). It now fetches 600 candidates, and down-weights non-law kinds unless the question is about them (Council, portal, tribunal, amendment Acts). Keyword-only top-10 recall: curated 0.753 (CBIC-only was 0.714), all questions with refs 0.536 (was 0.469), new-source questions 24/28.

**Finer granularity (16 Dec 2026).** Besides the ~1,500-character passages, the index now holds 995 clause-level entries for the Acts and Rules (e.g. "CGST Act, Section 17(5)(d)", "Section 2(114)(e)"), each linked to its parent passage, and 663 question-and-answer entries from the ICAI handbooks ("Handbook on E-Way Bills, Q41"). Search matches on the small piece; a clause and its parent never both take a top-10 slot; the answer model receives the whole parent passage around a matched clause (small-to-big), and the citation stays at clause level.

Measured on the CBIC documents with keyword + meaning search (questions whose provision is in the top k):

| Setup | Curated @10 | All @10 | All @50 | Practitioner @10 | Practitioner @50 |
|---|---|---|---|---|---|
| Passages only | 63/77 | 115/194 | 150/194 | 60/140 | 91/140 |
| + clauses, weight 1.0 | 65 | 114 | 145 | 62 | 91 |
| + clauses, weight 0.6 (default) | 64 | 116 | 148 | 61 | 91 |

The gain is within noise: chunk granularity is not where most misses come from. Of the curated misses with keyword search, 8 of 19 were retrieved but ranked 11–200 (a ranking problem the reranker addresses) and 11 were never retrieved because the question's words differ from the statute's (meaning search and LLM query rewriting address that). Clauses are kept for their exact citations. With keyword search alone they hurt (short clauses win on single words), so `W_LEAF` scales them down.

**Practitioner test set (`eval/gold_company_v0.jsonl`, built by `eval/build_gold_company.py`).** 530 questions taken from the Q&A in the ICAI handbooks Vinamr ji shared; for 140 of them the expected references are the sections/rules ICAI's own answer cites. Extraction is automatic, so some references are off (a neighbouring section). These questions are much harder than the curated ones: 35% top-10 with keyword search, 43% with keyword + meaning search on the CBIC documents.

The sheet lists 694 GSTN advisories: the portal's numbering reaches 694, but it currently serves 669, so about 25 appear to have been withdrawn. The GSTN portal rejects plain HTTP clients, so `sources_extra.py gstn` reads the same JSON its own page uses, from a headless browser (Playwright). Every passage carries `source` and `authority` (law / CBIC clarification / Council record / guidance / portal advisory). The UI shows it on each source, and the answer prompt tells the model that Council papers and portal advisories are not law.

Acts and Rules come from the site's **section pages**, not the whole-Act PDFs. The PDFs are years stale (the CGST Act PDF is as of Sep 2022). The section pages are current and carry every amendment footnote with its "w.e.f." date.

## How it works

```
CBIC API ──acquire──> raw PDFs / section HTML
         ──parse────> text + tables + amendment footnotes (parse.py, ocr.py)
         ──build────> provision-level units with citation headers (build_units.py)
         ──index────> keyword (SQLite FTS5 + legal citation keys) + meaning (Qwen3-Embedding) (index.py)
rate notifications ──> point-in-time rate table with amendment replay (rates.py)
CBIC history + notification text ──> merged amendment graph (amendments.py)

question ─> issue spotting (LLM) ─> per-issue hybrid search, statute share, date filter
         ─> rate rows if a rate is asked ─> answer from sources only ─> verify every quote
         ─> verified / partly / not supported / not found (pipeline.py)
```

### Design choices, each from the late-2026 research (see the project review)

- **Structure-aware units.** One Act/Rule section, or one top-level sub-section with its clauses and provisos, per unit; notifications and circulars in paragraph groups. Fixed-size windows lost to structural chunking on statute benchmarks.
- **Deterministic citation headers** ("CGST Act, 2017, Section 16(2) — Eligibility and conditions…") are indexed with the text. They're written by code, so they can't hallucinate.
- **Legal citation keys.** "s.16(2)(aa)", "section 16 (2)(aa)", "9/2025-CT(R)" and "Notification 9 of 2025" all normalise to the same tokens. A circular number like 164/20/2021-GST is never mistaken for notification 20/2021.
- **Hybrid search** (keyword + meaning, rank fusion). BM25 was the biggest single gain last time.
- **Statute share.** Circulars quote sections constantly and crowd out the section itself, so 40% of result slots are reserved for Act/Rule text.
- **Rates come from a table, not text search.**
  - Base schedules: 1/2017-CT(R) until 21 Sep 2025, and 9/2025-CT(R) (GST 2.0) from 22 Sep 2025. Each parsed with complete S.No. sequences.
  - Amending notifications are **replayed** by their effective date (insert / omit / substitute rows or whole schedules). For example, cigarettes move to 40% from 1 Feb 2026 under 19/2025-CT(R).
  - Where an amendment's wording isn't parsed yet, the row is flagged with the amending text instead of being silently left at the old rate.
- **Amendment graph.** CBIC's own records are merged with links read from the notification text. CBIC's records lag: they list nothing for 9/2025 even though three later notifications amend it.
- **Point-in-time.** Documents issued after the as-of date are excluded, and the rate table is date-aware.
- **Verification.** Every quote is checked against its source, and notifications cited in an answer but absent from the corpus are flagged. No verified quote means low confidence; the sources not answering means "not found".

## Evaluation (`eval/`)

`gold_v0.jsonl` has 336 questions. **None were generated from our own passages**; that leak inflated the old project's scores.
- **90 curated** questions, 13 of which must be refused, with expected sections and wrong answers to avoid.
- **34 official CBIC rate FAQs.**
- **212 official CBIC sector FAQs.**

The FAQs date from 2017–19, so each carries an as-of date, and all items stay `needs_review` until Vinamr confirms them in the tester UI.

`run_retrieval.py` scores retrieval deterministically: is an expected provision in the top k? Answer quality needs the LLM and Vinamr's ratings.

## Results so far (retrieval, 77 curated questions with expected provisions)

| Setup | Correct provision in top 10 | Top 50 |
|---|---|---|
| Keyword only | 55% | – |
| Keyword + meaning (Qwen3-Embedding-0.6B) | 66% | – |
| + 40% statute share | 79% | 94% |
| + Qwen3-Reranker-0.6B over the top 30 | **87%** | – |

All on CPU. The RTX 3090 can run the 4B/8B embedding and 4B reranker models, which rank higher on legal benchmarks; measure them the same way:

```bash
RERANKER=Qwen/Qwen3-Reranker-4B RERANK_DEVICE=cuda python gst_rag/eval/run_retrieval.py --k 10 --source curated_gold_set_2026_04
```

Answer quality is not measured yet: that needs the local answer model on the 3090 and Vinamr's ratings.

## Run it

```bash
pip install requests pymupdf beautifulsoup4 lxml numpy torch sentence-transformers fastapi uvicorn httpx pyyaml
python gst_rag/acquire.py inventory && python gst_rag/acquire.py download && python gst_rag/acquire.py history
python gst_rag/parse.py && python gst_rag/ocr.py          # ocr needs tesseract
python gst_rag/build_units.py && python gst_rag/index.py build
python gst_rag/amendments.py && python gst_rag/rates.py build
python gst_rag/eval/run_retrieval.py --k 10

# tester service (needs an OpenAI-compatible LLM: Ollama, LM Studio, llama.cpp, vLLM or hosted)
echo '{"vinay": "<random key>"}' > tokens.json
GST_TOKENS=tokens.json GST_ADMIN_TOKEN=<secret> LLM_URL=http://127.0.0.1:11434 LLM_MODEL=qwen3:8b \
  python -m uvicorn server:app --app-dir gst_rag --port 9700
# open http://localhost:9700/?t=<key>
```

Without a model, `python gst_rag/dev/mock_llm.py --port 9555` with `LLM_URL=http://127.0.0.1:9555` exercises the plumbing. Its answers are fake.

For the GST Council and GSTN sources: `python gst_rag/sources_extra.py council && python gst_rag/sources_extra.py gstn` (the second needs `pip install playwright && playwright install chromium`), then the parse / ocr / build_units / index steps above.

`gst_rag/data/` (about 2.3 GB, 1.7 GB of it GST Council PDFs) is git-ignored and can be rebuilt from the sources with the commands above.
