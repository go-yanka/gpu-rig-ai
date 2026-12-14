# GST Research — vision and requirements

*From the owner's discussion with Vinay, 14 Dec 2026. A living list: add to it as decisions are made.*

## Vision

**A single source of reference for everything related to GST law in India**, built from official and authoritative sources, always cited and kept up to date.

## Requirements

| # | Requirement | Where we are (14 Dec 2026) | What it needs |
|---|---|---|---|
| R1 | **Vinay's spec sheet drives ingestion.** He keeps adding sources to the sheet (`Sources.xlsx`, Google Drive), and the system keeps consuming it. | The CBIC GST inventory is built from the CBIC API and matches the sheet's counts. The sheet itself isn't read yet. | A source registry read from the sheet; an incremental ingest that picks up new rows and new documents and reports what changed. |
| R2 | **Many source types, continuously updated:** Supreme Court and High Court decisions, CBIC circulars/notifications/instructions/orders, GST Council meeting minutes and press releases, and more as Vinay adds them. | CBIC Acts, Rules, notifications, circulars, instructions and orders: 2,245 documents. | One connector per source type (court judgments, GST Council, …), each with its own metadata (court, bench, date, citation, parties). A scheduled re-crawl. |
| R3 | **Every downloaded document kept in one permanent place**, so any citation can be traced back to the original file. | Files sit in `gst_rag/data/raw/` (git-ignored) **in a temporary cloud container that is deleted after the session**. Each has a SHA-256 and its CBIC source path. | A durable document store (decision needed: Google Drive folder, your desktop's D: drive, or cloud object storage), with a stable document ID, source URL, download date and checksum for each file. |
| R4 | **Exact citations:** an answer quotes the precise passage and says where it is (document, page, and the lines/paragraph). | Quotes are checked word for word against the retrieved passage. Passages know their document and starting page; Act/Rule passages know their section and sub-section. | Character offsets and page/line positions for every passage, so a citation can say "p. 3, lines 12–18" or "para 4.2" and the UI can highlight the exact lines in the original PDF. |
| R5 | **Plain-language rewrites** of the law to an international drafting standard Vinay will send (likely ISO 24495-1:2023, *Plain language — governing principles*; confirm when it arrives). Always shown with a disclaimer: *"This is a plain-language rewrite for understanding only. It is not the law; the official text prevails."* | Not started. | Generate the rewrite per section/rule from the current official text. Link every rewritten sentence back to the clause it comes from. Store it separately from the law, and regenerate it when the law changes. Vinay reviews it before publishing. |
| R6 | **Deep research mode** for hard problems, e.g. replying to a show-cause notice. It should give several angles of attack, not one, each with strong citations and evidence, and spend much more time thinking rather than give a quick average answer. | Only the quick Q&A path exists. | A separate "research" path: break the problem into issues, search per issue (statute, notifications, circulars, case law, interpretations), propose several lines of argument with supporting and opposing authority, and check every citation. Uses maximum reasoning effort on Claude (the control is the model's *effort/thinking* setting, not "temperature"), with a time and cost budget per request. |
| R7 | **Interpretations by institutions and experts** (e.g. ICAI, law firms, commentators) are consumed too. They can be quoted verbatim or used in a separate AI analysis that cross-references them against the law. | Not started. | Keep interpretations as a separate, clearly labelled source class, never presented as law. The analysis cross-references them with statute and case law. |
| R8 | **Bibliography** for every research output: every source used to reach the interpretation, reply or angle of attack. | Answers list their sources. | A formal bibliography section (official documents, judgments, interpretations) generated from the citations actually used, in a consistent citation style. |

## Open decisions

- **Durable document store (R3).** Where all documents live permanently.
- **Claude API key.** Needed for answers, research mode and rewrites. It can only be given to the cloud environment as an environment variable, which anyone using that environment can read. Alternatively, run the answer service on your desktop with the key there.
- **Drafting standard (R5).** Wait for Vinay's document.
- **Case-law sources (R2).** Which courts and which sites, and whether they permit automated download.
