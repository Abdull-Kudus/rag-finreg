# rag-finreg

A question-answering assistant over **Bank of Ghana** and **National Bank of Rwanda** financial regulations. Every answer cites the document and page it came from, and a 55-question evaluation measures both retrieval and answer quality.

**Live demo:** [rag-finreg.onrender.com](https://rag-finreg.onrender.com) (free hosting: the first visit after a quiet spell takes about a minute to wake up)

Built by [Abdull-Kudus](https://github.com/Abdull-Kudus).

<p>
  <img src="docs/screenshots/desktop-dark-answer.png" alt="Desktop: a question about Rwanda's cyber incident deadline, answered with a citation to page 47 of the National Bank of Rwanda regulation" width="72%">
  <img src="docs/screenshots/mobile-light-answer.png" alt="Phone: the same answer and its sources" width="24%">
</p>

```
POST /ask  {"question": "How fast must a cyber incident be reported in Rwanda?"}

{
  "answer": "In Rwanda, a regulated institution must notify the Supervisory Authority as promptly as possible, but no later than two (2) hours after the incident occurs or is identified [3].",
  "refused": false,
  "citations": [{"number": 3, "doc_id": "bnr-cyber", "regulator": "National Bank of Rwanda", "page": 47, ...}],
  "sources": [ ...the five retrieved passages... ]
}
```

## Results

On 55 questions (45 answerable, 10 deliberately not answerable from the documents), with hybrid search and `gpt-oss-120b`:

| | |
|---|---:|
| Right page in the top 5 passages | **78%** (vector alone 62%, keyword alone 49%) |
| Answers fully correct | **69%**, plus 7% partly correct |
| Answers whose claims are all in the passages they cite | **92%** |
| Citations pointing to the right document | **93%** |
| Unanswerable questions correctly refused | **100%** (10 of 10) |
| Answerable questions wrongly refused | 18% (8 of 45) |
| Median answer time, live | 3.5 s |

Full tables in [eval/RESULTS.md](eval/RESULTS.md); every question's answer, citations and grade in [eval/runs/](eval/runs/).

What the numbers say:

- **Hybrid search is the biggest single win.** Merging vector and keyword results lifts the right page into the top 5 for 78% of questions, against 62% for vector search alone. Regulations are full of exact terms ("large exposure", "net own funds", "privileged access") that keyword search catches and embeddings blur.
- **The system would rather refuse than invent.** It refused all 10 unanswerable questions, and when it did answer, 92% of answers were fully backed by the passages it cited. The cost is caution: 8 answerable questions were refused, 6 of them because the right page was not in the top 5.
- **Comparisons across the two countries are the weak spot.** None of the three Ghana-vs-Rwanda questions passed: two scored 0 and one was refused. With five passages shared between two documents, one side of the comparison is often missing.

## How it works

```
PDF ──► English page text ──► 180-word chunks (one page each) ──► bge-small embeddings ──► Postgres
                                                                                       ├─ pgvector HNSW index
                                                                                       └─ full-text (tsvector) index
question ──► vector search ─┐
         └─► keyword search ─┴─► reciprocal rank fusion ──► top 5 ──► LLM with numbered sources ──► answer + [n] citations
```

1. **Corpus** (`data/sources.json`): 16 regulations, 8 per central bank, chosen so several topics exist in both countries (cyber security, outsourcing, large and related-party exposures). `scripts/download.py` fetches them from the regulators' websites and checks each file against `data/checksums.json`, so every run evaluates the same text. The PDFs are not committed.
2. **Extraction** (`finrag/pdf.py`): Rwandan gazettes print Kinyarwanda, English and French side by side. A paragraph is kept only when enough of its words are common English function words, which removes most of the other two languages. Three scanned BNR PDFs with no text layer were swapped for text-based regulations rather than adding OCR.
3. **Chunking** (`finrag/chunking.py`): 180-word windows with 40 words of overlap that never cross a page, so every chunk cites exactly one page.
4. **Storage** (`finrag/db.py`): one `chunks` table with a 384-dimension `vector` column (HNSW, cosine) and a generated `tsvector` column (GIN) for keyword search.
5. **Retrieval** (`finrag/retrieve.py`): vector search, keyword search (query terms OR-ed, ranked by `ts_rank_cd`), and hybrid search that merges the top 20 of each with reciprocal rank fusion. Ties are broken by document and position, so results are identical on every database.
6. **Answering** (`finrag/answer.py`): the LLM gets the question and five numbered sources, must cite `[n]` after each fact, and must reply with a fixed refusal sentence when the sources do not contain the answer. Citations are mapped back to document and page; out-of-range numbers are reported as invalid.
7. **API and page** (`finrag/api.py`, `finrag/web/`): FastAPI with `POST /ask`, `GET /documents`, `GET /health` and API docs at `/docs`. The page at `/` is plain HTML, CSS and JavaScript: clickable citations, the source passages with their regulator and page, and a link that opens each PDF at the cited page.
8. **LLM** (`finrag/llm.py`): any OpenAI-compatible API (Groq in the live demo) or a local model through Ollama, chosen by `LLM_PROVIDER`.

## Evaluation

`eval/questions.jsonl` holds 55 hand-written questions. Each answerable one has a reference answer and the document and page it comes from:

| Type | Count | Example |
|---|---:|---|
| Factual, single document | 42 | "What specific provisions apply to substandard, doubtful and loss credit facilities in Rwanda?" |
| Comparison, Ghana vs Rwanda | 3 | "Compare the large exposure definition in Ghana and Rwanda." |
| Not answerable from the documents | 10 | "What is the cash reserve requirement ratio for banks in Ghana?" |

Each unanswerable question was checked against the full extracted text so the documents really do not contain the answer. One candidate ("Who is the current Governor of the National Bank of Rwanda?") was dropped because a regulation's signature line names a governor, which made the expected behaviour ambiguous.

**Retrieval metrics** need no LLM: whether the gold page is in the top k, mean reciprocal rank of the first gold page, and the share of gold documents retrieved.

**Answer metrics**:

- *Correct / partly correct*: an LLM judge (`qwen3.8-27b`, a different model family from the one answering) compares the answer with the reference answer: 2 = every key fact right, 1 = partly, 0 = wrong or missing.
- *Supported by citations*: the judge checks every claim against the text of the passages the answer cites.
- *Citation precision*: share of citations pointing to a gold document (deterministic).
- *False refusals / correct refusals*: refusal on answerable vs unanswerable questions (deterministic string check).

**Checking the judge.** I read 14 of its 37 grades against the reference answers and the source PDFs: all 6 answers it scored below full marks, and a random 8 of the 31 it scored 2. I agree with 13 of the 14. The one disagreement is lenient: q19 got full marks while writing "net open funds" for "net own funds", the same slip the judge marked down in q18. So the correctness figure may be a point or two high, not low.

**A bug the evaluation found.** The first run reported only 57% of answers as supported. Reading the raw outputs showed that `gpt-oss-120b` sometimes cites with CJK brackets (`【2】`) instead of `[2]`, so those citations were not parsed and the judge saw no sources. `answer.py` now normalises them (with a test), and the affected 15 questions were re-run.

## Run it

Needs Python 3.11+ and Docker. For the LLM, either a free [Groq](https://console.groq.com) API key, or [Ollama](https://ollama.com) with `ollama pull gemma2:9b` for a fully local setup.

```bash
python -m venv .venv && . .venv/Scripts/activate      # .venv/bin/activate on macOS/Linux
pip install -r requirements.txt
docker compose up -d                                   # Postgres 16 + pgvector on port 5433
python scripts/download.py                             # 16 PDFs, about 13 MB, checksum-verified
python scripts/ingest.py                               # about 8 minutes on CPU, 1,131 chunks
uvicorn finrag.api:app --port 8000                     # then open http://localhost:8000

python eval/run.py retrieval                           # seconds, no LLM needed
python eval/run.py answers --mode hybrid               # resumable
python eval/run.py report                              # writes eval/RESULTS.md
python -m pytest                                       # unit and API tests, no database or LLM needed
```

Settings come from environment variables, or a `.env` file in the project root (not committed):

| Variable | Default | |
|---|---|---|
| `DATABASE_URL` | local Docker database | Postgres with pgvector |
| `LLM_PROVIDER` | `ollama` | `openai` for any OpenAI-compatible API |
| `LLM_BASE_URL` | Groq | API base URL when `LLM_PROVIDER=openai` |
| `LLM_API_KEY` | | API key when `LLM_PROVIDER=openai` |
| `LLM_MODEL` | `gemma2:9b` / `openai/gpt-oss-120b` | |
| `JUDGE_MODEL` | same as `LLM_MODEL` | model that grades answers in the evaluation |
| `TOP_K` | `5` | passages per answer |

## Deployment

The live demo runs on free tiers: the app on Render (`render.yaml`), Postgres with pgvector on Neon, and the LLM on Groq. `scripts/copy_index.py` copies the built index, embeddings included, from the local database to the hosted one, so nothing is re-embedded. The embedding model is downloaded at build time and runs on the server's CPU; the whole app peaked at about 185 MB of memory when measured locally, inside the free plan's 512 MB.

## Layout

```
finrag/        config, pdf extraction, chunking, embeddings, database, retrieval, answering, LLM clients, API, web page
scripts/       download.py, ingest.py, copy_index.py
eval/          questions.jsonl, run.py, runs/ (raw per-question outputs), RESULTS.md
data/          sources.json, checksums.json (PDFs go to data/raw/, not committed)
tests/         pytest suite
```

## Limitations

- **55 questions is a small test set.** One question is about 2 percentage points, so differences of a few points between settings are noise.
- **The judge is a model.** It was checked by hand (above) but not on every answer.
- **Five passages are not enough for comparisons.** Ghana-vs-Rwanda questions need both countries' passages in the top 5, and often only one makes it. Retrieving per country for comparison questions would be the next fix.
- **Paraphrase errors survive citations.** The model sometimes rewrites a term wrongly ("net open funds" for "net own funds") while citing the correct page, so a reader should check the cited page, as the page says.
- **English only.** French and Kinyarwanda text in the Rwandan gazettes is filtered out, and scanned PDFs are not supported.
- **Not legal advice.** Regulations change; the corpus is a snapshot (see `data/checksums.json`).

## Licence

Code: MIT, see [LICENSE](LICENSE). The regulations are published by the Bank of Ghana and the National Bank of Rwanda and are not redistributed here.
