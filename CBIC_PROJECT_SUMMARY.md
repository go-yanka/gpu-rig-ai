# CBIC Verify — project summary for integration

*As of December 2026. Source repo: `go-yanka/gpu-rig-ai`, branch `claude/update-cbic-status-j9HYF`.*

## In one paragraph

CBIC Verify answers Indian indirect-tax questions (GST, Customs, Central Excise, legacy Service Tax) **only from official CBIC documents**:
- every answer quotes the source text word for word, and code re-checks each quote;
- it says "not found" instead of guessing;
- it can tell whether a notification is **still in force, amended, superseded or rescinded**, and shows the sentence that proves it.

It's a working prototype ready for a closed pilot, not a finished product.

## What we were trying to do

- **Problem:** CAs, customs brokers and importers waste time checking whether a notification or circular they rely on is still valid, and generic AI tools invent citations. Indian courts sanctioned AI-invented citations several times in 2025–26. In August 2026 the Gujarat High Court quashed GST orders because a tax officer relied on judgments an AI had made up.
- **Goal:** a research assistant with an explicit trust bar, where every claim is tied to a verifiable CBIC citation. It should abstain rather than guess.
- **Market gap:** GST research and case-law AI are crowded (Taxmann.AI, TaxTMI AI, Clear, SCC, Manupatra). These remain open:
  - customs and central-excise answers at the notification level, with **amendment chains** (which rule was in force on a given date);
  - a published error rate and explicit abstention;
  - an **API** for ERPs, accounting software and customs brokers.

## What exists today

| Component | What it does | Where |
|---|---|---|
| **Corpus** | ~15,800 CBIC documents (notifications, circulars, instructions, rules, acts, forms; English plus some Hindi twins), scraped and chunked into ~45K passages | Rig only, `/opt/indian-legal-ai/data/ingest_manifest_v2.sqlite`; exported with `pilot/local/export_chunks.py`. **Not in git.** |
| **Amendment graph** | Deterministic regex extraction of "amends / rescinds / in supersession of / last amended by" links, each with its proving sentence; answers "status of notification X". No AI involved, fully explainable. | `rag/cbic_rag/amendment_graph.py` (+ tests) |
| **Search** | Keyword (BM25) + meaning (BGE-M3 embeddings) hybrid search, merged by rank fusion | Rig: Qdrant + `rag/cbic_rag/`. Desktop: `pilot/local/local_retrieve.py` (SQLite, no server). |
| **Query rewrite** | An LLM names the legal issue and restates a business scenario (or a Hindi question) in statute language before searching | `rag/cbic_rag/query_rewrite.py` |
| **Answer + verification** | A local LLM (qwen3) writes a cited answer. Code checks every quote against its source. Notifications cited in a question but absent from the corpus are flagged in code. | `pilot/backend/pilot_api.py`, `cbic_rag/storyformat.py` |
| **Tester web app** | Ask, Notification status, Test missions (29 guided questions), and a structured feedback form | `pilot/app/index.html` |
| **Test sets** | 380-question gold set, 170 expert questions, 201 out-of-scope trap questions, ~5,500 training pairs | `reingest_spec/eval/`, `eval/`, `training/` |

Everything runs **locally**: Ollama (or llama.cpp) plus SQLite. Data never needs to leave the machine. One command starts it on Windows: `pilot/local/run_local.ps1`.

## How well it works (honest numbers)

| Measure | Result | Note |
|---|---|---|
| Correct document in top 10 (380 test questions) | **0.84** | Target was 0.95. The test set is LLM-generated, with one "correct" answer per question, which understates real quality. |
| Refusing out-of-scope questions | **0.985–1.0** | Strong |
| Answer correctness | **Unmeasured** on the current corpus | Last measured 40% on an older version |
| Amendment-status lookup | Works on samples; the full-corpus run is pending | Deterministic, auditable |
| Speed | ~20–90 s per answer on local hardware | A hosted model would be much faster |

**Known gaps:**
- no case law (tribunal or court rulings);
- the corpus snapshot dates from May 2026 and has no automatic update yet;
- the original GPU server has a memory/disk fault, so the pilot now runs on a desktop instead.

## How it could plug into a GST product

From easiest to hardest:

1. **Notification status check (lowest effort, highest value).** Wherever the product shows or applies a rate, exemption or notification number, call the status lookup. It returns in force / amended / superseded / rescinded, with proof. This needs only the amendment graph: a SQLite file plus a ~400-line pure-Python module, with no LLM and no GPU.
2. **Cited answer panel.** A "Ask about this transaction" side panel in GST screens: invoice, ITC, reverse charge, place of supply, import of goods. It calls the Q&A API and shows the answer, its quotes and a confidence label.
3. **Compliance hints.** Rule-based triggers, such as a blocked-credit item under Section 17(5) or an RCM service, that link to the verified CBIC source behind the rule.
4. **Shared corpus and feedback loop.** The host product's users rate answers. Their corrections become human-labelled gold data, which is the project's biggest missing ingredient.

## Integration contracts (HTTP, JSON)

The pilot service (`pilot/backend/pilot_api.py`, FastAPI, default port 9600). Auth is a per-user token in the `X-Tester-Token` header.

```
POST /api/ask        {"question": "...", "mission_id": null}
  -> {ask_id, status: answered|not_found|out_of_scope, confidence: high|medium|low|none,
      answer_markdown, sources:[{index, doc_id, title, section_ref, text, quoted}],
      verified_quotes, suspicious_quotes, chains:[...], unknown_refs:[...],
      issues, search_queries, timings}

GET  /api/chain?ref=50/2017-Customs
  -> {key, date, status, amended_by:[{key, date, evidence, doc_ids}], ended_by:[...], acts_on:[...], known}

POST /api/feedback   {ask_id, answer_correct, refs_correct, correct_reference?, would_rely?, comment?}
GET  /api/export.csv (admin token)   GET /api/health
```

The search layer (`/retrieve`, `{"question", "k"}` → `{"hits": [...]}`) can be swapped. The rig, the desktop index and any future hosted index all speak the same contract.

The amendment graph can also be used directly as a Python library, with no service:

```python
import amendment_graph as ag
g = ag.Graph("amendment_graph.sqlite")
g.chain(ag.parse_key("35/2020-Central Tax"))   # status, amended_by, evidence
```

## Decisions the integrating project needs to make

- **Which model:** a local model keeps tax data on the user's machine but is slower and weaker. A hosted model (Claude, Gemini) is faster and better, but questions leave the machine.
- **Deployment:** an embedded library (amendment graph only), a sidecar service, or a central hosted service.
- **Corpus updates:** a scheduled CBIC scrape plus graph rebuild. This isn't built yet.
- **Licensing:** much training and evaluation data was generated with Gemini/Claude. Check their terms before training any commercial model on it. The source documents themselves are public government publications.
- **Repository privacy:** the source repo is **public**. Keep tester logs, keys and any customer data out of it.

## Where to read more (in the source repo)

- `pilot/README.md`: how to run the pilot, and the go-live checklist
- `pilot/test_pack.json`: 29 test missions with expected answers
- `reingest_spec/SPEC.md`, `JOURNAL.md`, `LESSONS_2026-05-08.md`: design, history and lessons
- `INCIDENTS_ARCHIVE.md`: infrastructure failures, including the hardware fault
