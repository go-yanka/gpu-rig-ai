# GST Research — vision and requirements

*From the owner's discussion with Vinamr, 14 Dec 2026. A living list: add to it as decisions are made.*

## Vision

**A single source of reference for everything related to GST law in India**, built from official and authoritative sources, always cited and kept up to date.

## Requirements

| # | Requirement | Where we are (14 Dec 2026) | What it needs |
|---|---|---|---|
| R1 | **Vinamr's spec sheet drives ingestion.** He keeps adding sources to the sheet (`Sources.xlsx`, Google Drive), and the system keeps consuming it. | The CBIC GST inventory is built from the CBIC API and matches the sheet's counts. The sheet itself isn't read yet. | A source registry read from the sheet; an incremental ingest that picks up new rows and new documents and reports what changed. |
| R2 | **Many source types, continuously updated:** Supreme Court and High Court decisions, CBIC circulars/notifications/instructions/orders, GST Council meeting minutes and press releases, and more as Vinamr adds them. | CBIC Acts, Rules, notifications, circulars, instructions and orders: 2,245 documents. **Added 16 Dec 2026:** GST Council meetings 1–56 (agenda + minutes), Council FAQs and circulars, and 656 GSTN advisories, each labelled with its authority (`sources_extra.py`). Also Vinamr ji's Drive folder: ICAI background material, handbooks and guides (commentary), GSTAT rules and notices, and statute PDFs. Court judgments still to come. | One connector per source type (court judgments, GST Council, …), each with its own metadata (court, bench, date, citation, parties). A scheduled re-crawl. |
| R3 | **Every downloaded document kept in one permanent place**, so any citation can be traced back to the original file. | Files sit in `gst_rag/data/raw/` (git-ignored) **in a temporary cloud container that is deleted after the session**. Each has a SHA-256 and its CBIC source path. | A durable document store (decision needed: Google Drive folder, your desktop's D: drive, or cloud object storage), with a stable document ID, source URL, download date and checksum for each file. |
| R4 | **Exact citations:** an answer quotes the precise passage and says where it is (document, page, and the lines/paragraph). | Quotes are checked word for word against the retrieved passage. Passages know their document and starting page; Act/Rule passages know their section and sub-section. | Character offsets and page/line positions for every passage, so a citation can say "p. 3, lines 12–18" or "para 4.2" and the UI can highlight the exact lines in the original PDF. |
| R5 | **Plain-language rewrites** of the law to an international drafting standard Vinamr will send (likely ISO 24495-1:2023, *Plain language — governing principles*; confirm when it arrives). Always shown with a disclaimer: *"This is a plain-language rewrite for understanding only. It is not the law; the official text prevails."* | Not started. | Generate the rewrite per section/rule from the current official text. Link every rewritten sentence back to the clause it comes from. Store it separately from the law, and regenerate it when the law changes. Vinamr reviews it before publishing. |
| R6 | **Deep research mode** for hard problems, e.g. replying to a show-cause notice. It should give several angles of attack, not one, each with strong citations and evidence, and spend much more time thinking rather than give a quick average answer. | Only the quick Q&A path exists. | A separate "research" path: break the problem into issues, search per issue (statute, notifications, circulars, case law, interpretations), propose several lines of argument with supporting and opposing authority, and check every citation. Uses maximum reasoning effort on Claude (the control is the model's *effort/thinking* setting, not "temperature"), with a time and cost budget per request. |
| R7 | **Interpretations by institutions and experts** (e.g. ICAI, law firms, commentators) are consumed too. They can be quoted verbatim or used in a separate AI analysis that cross-references them against the law. | Not started. | Keep interpretations as a separate, clearly labelled source class, never presented as law. The analysis cross-references them with statute and case law. |
| R8 | **Bibliography** for every research output: every source used to reach the interpretation, reply or angle of attack. | Answers list their sources. | A formal bibliography section (official documents, judgments, interpretations) generated from the citations actually used, in a consistent citation style. |

| R9 | **Neutral, unbiased and independent.** Responses are objective and favour neither the government nor the taxpayer. | Answers come only from sources, with verified quotes. | Every analysis states the strongest case on each side with its authority. Retrieval looks for supporting *and* opposing material, the wording is not persuasive, and settled law is kept separate from contested points. Neutrality is checked by including pro-department and pro-taxpayer test questions in the test set. |
| R10 | **Independent critique, even of the Supreme Court.** Where a decision has weak points, the site can show a different reading or argue how the case could have been decided differently. | Not started. | Always labelled as *analysis, not law*. It must still say plainly what the decision holds and that it is binding (Article 141), whether it has been followed, distinguished or overruled since, and what any contrary reading rests on, with citations. |
| R11 | **A database of past and active cases, used to project how a case may go** and the likely back-and-forth between the department and the taxpayer, so the course of action can be chosen intelligently. | Not started. | For each case, structured fields read from the judgment: forum and stage (adjudication → Commissioner (Appeals) → GSTAT → High Court → Supreme Court), dates, provisions in issue, the department's and the taxpayer's arguments, findings, outcome, and later history (appealed, stayed, overruled). On top of that: find similar cases, outcome patterns by issue and forum, and an argument map of the usual moves and counter-moves at each stage. Projections are shown as evidence (similar cases and how they went, with counts), never as a promise, alongside the factors that cut the other way. |

## Principles

- **Law, analysis and opinion are never mixed.** Every statement is labelled as one of: official text; binding precedent; our analysis; a third-party interpretation; a plain-language rewrite. Each label has its own disclaimer.
- **Every claim is traceable** to an exact passage in a stored document (R3, R4).
- **Abstain rather than guess**, and say what is missing.
- **Projections are evidence-based and humble.** Show the similar cases and their outcomes, and the uncertainty. It is not legal advice.

## Open decisions

- **Durable document store (R3).** Where all documents live permanently.
- **Answer model: decided 15 Dec 2026, local only, no paid API.** It runs on the owner's RTX 3090 (24 GB) through an OpenAI-compatible local server (Ollama / LM Studio / llama.cpp). Candidates: Qwen3-32B at 4-bit (~20 GB) for quality, or Qwen3-14B at 8-bit with a longer context. The 3090 also runs the bigger embedding model and reranker (Qwen3-Embedding-4B/8B, Qwen3-Reranker-4B). Current focus: retrieval quality.
- **Drafting standard (R5).** Wait for Vinamr's document.
- **Case-law sources (R2).** Which courts and which sites, and whether they permit automated download.
