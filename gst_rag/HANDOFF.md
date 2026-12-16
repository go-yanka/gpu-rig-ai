# Handoff: moving the GST RAG to the RTX 3090 machine

The cloud build is done (Dec 2026). This is the checklist for the new local project. A Claude Code session started there should read this file, `README.md` and `VISION.md` first.

## 1. What you are getting

- **`gst_rag_code_<date>.zip`**: everything in `gst_rag/`. The same code is on GitHub at `go-yanka/gpu-rig-ai`, branch `claude/update-cbic-status-j9HYF`.
- **`gst_rag_data_<date>_partNofM.zip`**: `gst_rag/data/`, about 2.3 GB unpacked, split into parts under the 400 MB download limit. Each part is a normal zip; unzip all of them into the same folder:
  - `raw/tax_repository/`: the 2,245 original CBIC files (PDFs and section HTML), at CBIC's own paths;
  - `raw/gstcouncil/`: GST Council meeting agendas and minutes (1st–56th), FAQs and circulars, as downloaded;
  - `raw/gstn/advisories/`: the GSTN advisories, one HTML file each plus the portal's JSON per year;
  - `raw/drive/<folder id>/`: the PDFs from Vinamr ji's shared Drive folder (commentary, GSTAT, statute PDFs);
  - `inventory.jsonl` (CBIC) and `inventory_extra.jsonl` (Council, GSTN): one record per document, with source URL or path, number, date, title and SHA-256;
  - `history.jsonl`: CBIC's amendment records;
  - `parsed/`: text, tables and amendment footnotes, with OCR text for the 18 scanned documents;
  - `units.jsonl`: 53,691 citable passages (9,640 CBIC, 36,431 Council and GSTN, 7,620 from Vinamr ji's folder);
  - `index.sqlite`, `dense.npy`: keyword and meaning indexes (Qwen3-Embedding-0.6B);
  - `rates.sqlite`: the point-in-time rate table;
  - `amendments.sqlite`: the merged amendment graph.
- **`SHA256SUMS`**: check all three zips after download (`sha256sum -c SHA256SUMS` on Linux, `Get-FileHash` in PowerShell).

Unzip all three into the same folder, so the result is `<folder>/gst_rag/...` with `gst_rag/data/` inside it.

## 2. Set up the machine (Windows or Linux)

1. **Python 3.11+** and a current **NVIDIA driver**.
2. **PyTorch with CUDA:**
   `pip install torch --index-url https://download.pytorch.org/whl/cu124`
   Check it with `python -c "import torch; print(torch.cuda.is_available())"`, which should print `True`.
3. **The rest:** `pip install -r gst_rag/requirements.txt`
4. **Optional, for re-OCR:** Tesseract.
5. **Answer model:** install [Ollama](https://ollama.com/download), then `ollama pull qwen3:14b`.
   - Optional for quality: `qwen3:32b` (4-bit, about 20 GB). It fits on the 3090, but then the search models compete for GPU memory.
   - Ollama's default context window is too small for 10 sources and cuts the text off silently. Make a 16K version and use it:
     ```
     printf "FROM qwen3:14b\nPARAMETER num_ctx 16384\nPARAMETER temperature 0\n" > Modelfile
     ollama create gst-qwen3-14b -f Modelfile
     ```

## 3. First checks

```bash
python -m pytest gst_rag/test_amendment_graph.py                      # 10 tests should pass
python gst_rag/eval/run_retrieval.py --k 10 --source curated_gold_set_2026_04
# expect ~0.79 (CPU baseline). Then with the small reranker, expect ~0.87:
RERANKER=Qwen/Qwen3-Reranker-0.6B python gst_rag/eval/run_retrieval.py --k 10 --source curated_gold_set_2026_04
```

On Windows PowerShell, set variables with `$env:RERANKER="..."` before the command.

## 4. Use the 3090 for better search (do these first, measure each)

Every step is measured with `gst_rag/eval/run_retrieval.py --k 10 --source curated_gold_set_2026_04` (and `--k 50`). Keep a change only if the numbers go up.

| Step | Command | Why |
|---|---|---|
| A. Bigger reranker | `RERANKER=Qwen/Qwen3-Reranker-4B` on the eval | Ranked well above bge-reranker on legal retrieval; the 0.6B version already gave +8 pts |
| B. Bigger embedding model | `python gst_rag/index.py build --model Qwen/Qwen3-Embedding-4B` (about 10–20 min on the 3090), then rerun the eval | 4B scored 82 vs BGE-M3's 69 on the MLEB legal benchmark; 8B scored 83 |
| C. Answer model | `python gst_rag/start_server.py --model gst-qwen3-14b --reranker Qwen/Qwen3-Reranker-4B` | Full cited answers. Issue spotting splits scenario questions into separate searches |

## 5. Run the site for Vinamr

```bash
python gst_rag/start_server.py --search-only --tester vinamr                    # works without the answer model
python gst_rag/start_server.py --model gst-qwen3-14b --reranker Qwen/Qwen3-Reranker-4B --tester vinamr
cloudflared tunnel --url http://localhost:9700                                  # gives a public https link
```

- Send Vinamr `https://<tunnel>/?t=<his key>`. The launcher prints the keys, which are stored in `gst_rag/data/tester_tokens.json`. Never commit that file.
- His ratings and test-question reviews are saved in `gst_rag/data/tester_log.sqlite`. Export them with `curl -H "X-Admin-Token: <gst_rag/data/admin_token.txt>" http://localhost:9700/api/export/review.csv` (and `feedback.csv`).
- His **"Check test questions" reviews become the trusted test set**. Rebuild it from them before judging answer quality.

## 6. Keeping it up to date

```bash
python gst_rag/acquire.py inventory && python gst_rag/acquire.py download && python gst_rag/acquire.py history
python gst_rag/parse.py && python gst_rag/ocr.py && python gst_rag/build_units.py && python gst_rag/index.py build
python gst_rag/amendments.py && python gst_rag/rates.py build
python gst_rag/sources_extra.py council && python gst_rag/sources_extra.py gstn && python gst_rag/sources_extra.py drive
# then parse / ocr / build_units / index again
```

Each step is incremental where it can be: it re-downloads only changed files and re-embeds only changed passages.

## 7. Next work, in order (see `VISION.md` for the full requirements)

1. **Steps 4A–4C above**, then answer-quality testing with Vinamr.
2. **Durable document store (R3).** Move `gst_rag/data/raw/` to permanent storage (D: drive or similar) and back it up.
3. **Exact line-level citations (R4).** Character offsets and page/line positions per passage, and highlighting of the lines in the original PDF.
4. **Read Vinamr's spec sheet as the source registry (R1)** and add the next source types: court judgments (R2). GST Council meetings, FAQs and circulars, and GSTN advisories are in (16 Dec 2026).
5. **Split Council minutes by agenda item.** Today they are cut into ~1,500-character passages with page numbers. Cutting at agenda items ("Agenda Item 5: ...") would let answers cite "56th meeting, Agenda Item 5" and link decisions to the notifications that implemented them.
6. **Wider rate-table coverage.**
   - Wording patterns: 18 amending notifications to 1/2017-CT(R) still use wording the replay doesn't parse. Their rows are flagged, not wrong.
   - Other notifications: services (11/2017-CT(R)), exemptions (2/2017-CT(R)) and the GST 2.0 counterparts.
7. **Deep-research mode (R6), the case database (R11), plain-language rewrites (R5)** once retrieval and answers are solid.

## Known gaps (as of handoff)

- 3 CBIC files the server would not serve (30/2017-Central Tax and 2 corrigenda), and 13 listings with no file attached.
- 237 GST forms are listed but not downloaded or indexed.
- CBIC's own amendment records lag. Links read from the notification text fill the gap, and the answer says which source each link came from.
- Answer quality is unmeasured: no answer model has run yet.
- 3,155 Council pages are OCR text (English model only), so expect misread digits; Hindi pages need `tesseract-ocr-hin`, which `ocr.py` uses automatically when installed.
- About 190 GSTN advisories link to PDF attachments (manuals, FAQs) that are not downloaded yet; the advisory text itself is indexed.
