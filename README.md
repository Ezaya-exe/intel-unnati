# NCERT Doubt Solver

An NCERT-grounded question-answering app for students in Grades 5–10. It retrieves evidence from NCERT textbooks, generates an answer from that evidence, and shows textbook citations. If the retrieved material does not support a question, the app can return an out-of-scope response instead of guessing.

> Built for the Intel Unnati Grand Challenge 2024–25.

## What it does

- Answers questions using the indexed NCERT corpus for Grades 5–10.
- Combines semantic vector search with BM25 keyword search, then reranks the results with a cross-encoder.
- Expands queries to help retrieve textbook passages that use different wording from the question.
- Applies grade and subject filters, and checks evidence relevance before answer generation.
- Streams answers with citations that include grade, subject, source PDF, and physical PDF page.
- Supports English and Hindi interaction, with feedback saved locally in SQLite.
- Includes a Gradio chat UI and a FastAPI interface.

## How it works

```text
NCERT PDF sources
  → text extraction (native PDF text, with Tesseract OCR fallback)
  → chunking and metadata
  → embeddings + ChromaDB, alongside a BM25 index

Student question
  → query expansion
  → hybrid retrieval and cross-encoder reranking
  → evidence/scope check
  → LLM answer grounded in retrieved passages
  → answer with source citations
```

Chunking currently uses 512 tokens with 128 tokens of overlap. Ingestion writes an extraction report with per-page extraction and OCR information. OCR improves coverage of scanned pages, but diagrams, equations, and tables still need visual quality checks.

## Run locally

### Requirements

- Python 3.10
- An API key for Groq or AIRouter (for cloud answer generation)
- Tesseract OCR and the language data you need if ingesting scanned PDFs
- NCERT PDFs and a built vector index; the downloader and ingestion steps below prepare them

### 1. Install Python dependencies

```powershell
git clone https://github.com/Ezaya-exe/intel-unnati.git
cd intel-unnati
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

### 2. Configure the model provider

Create a `.env` file in the project root. Keep it private; it is excluded from Git.

```dotenv
GENERATION_PROVIDER=airouter
AIROUTER_API_KEY=your_key_here
AIROUTER_MODEL=tencent/hy4-flash
AIROUTER_BASE_URL=https://api.airouter.in/v1

VECTOR_DB_PATH=data/vector_db
EMBEDDING_MODEL=paraphrase-multilingual-mpnet-base-v2
HYBRID_SEARCH=true
RERANKING=true
QUERY_EXPANSION=true
```

To use Groq instead, set `GENERATION_PROVIDER=groq`, provide `GROQ_API_KEY`, and optionally set `GROQ_MODEL` (default: `openai/gpt-oss-20b`).

### 3. Download and ingest the books

```powershell
python download_ncert.py
python ingest_pdfs.py
```

Ingestion extracts PDF text, uses Tesseract for pages identified as scanned or poorly extracted, chunks the content, creates embeddings, and builds the ChromaDB and BM25 indexes. Check `data/processed/extraction_report.json` after ingestion for pages that need review.

For OCR, install Tesseract plus the language data needed by your books (for example `eng`, `hin`, `san`, or `mar`). Native-text PDFs can be ingested without OCR. If OCR is required and Tesseract or its language data is missing, ingestion reports an error instead of silently indexing an empty page.

### 4. Start the app

```powershell
python app.py
```

Open [http://localhost:7860](http://localhost:7860). To start the API instead:

```powershell
python api.py
```

The API docs are at [http://localhost:8000/docs](http://localhost:8000/docs).

## Docker

The repository includes a Dockerfile and Compose configuration. For local Docker use, configure `.env` and make sure `data/vector_db/` contains a built index:

```powershell
docker compose up --build -d
docker compose logs -f ncert-rag
```

Open [http://localhost:7860](http://localhost:7860). Stop the container with `docker compose down`. Compose mounts `data/` so the local index and app data persist on the host. The runtime container serves the chat app; PDF downloading and ingestion are run separately.

## Evaluation

The latest recorded full RAGAS run used 50 questions across 13 grade/subject combinations. It ran on 2026-12-07; AIRouter `tencent/hy4-flash` generated answers and also judged them.

| Metric | Score | Questions scored |
| --- | ---: | ---: |
| Faithfulness | **0.9898** | 50/50 |
| Answer relevancy | **0.7911** | 50/50 |

The evaluated index had 8,726 chunks across 5,903 pages. The run used 512-token chunks with 128-token overlap; 51 low-confidence pages were excluded from retrieval. On the same 50-question dataset, the previous recorded run scored 0.9460 faithfulness and 0.7515 answer relevancy.

These are reference-free RAGAS scores for this evaluation set, not a guarantee for every question. The generator and judge used the same model, which can bias the scores. Results vary by topic: Grade 9 Social Science and Grade 10 Mathematics were weaker groups in this run. See the per-question results and summary in [`data/evaluation/ragas_scores_stratified.csv`](data/evaluation/ragas_scores_stratified.csv) and [`data/evaluation/ragas_summary_stratified.json`](data/evaluation/ragas_summary_stratified.json).

Run the evaluation with:

```powershell
python eval_ragas.py --stratified
```

Evaluation uses an LLM API and may incur provider charges. For a smaller run, pass a question limit, for example `python eval_ragas.py -n 5`.

## API

The FastAPI service provides health, chat, feedback, statistics, grade, and subject endpoints.

| Method | Endpoint | Purpose |
| --- | --- | --- |
| `GET` | `/health` | Health check |
| `POST` | `/api/chat` | Ask a question and receive an answer with citations |
| `POST` | `/api/feedback` | Save thumbs-up/down feedback |
| `GET` | `/api/stats` | Vector index and feedback statistics |
| `GET` | `/api/grades` | Available grade filters |
| `GET` | `/api/subjects` | Available subject filters |

## Main technologies

| Component | Technology |
| --- | --- |
| Chat UI | Gradio |
| HTTP API | FastAPI, Uvicorn |
| Vector store | ChromaDB |
| Keyword retrieval | BM25 |
| Embeddings | `paraphrase-multilingual-mpnet-base-v2` |
| Reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| Answer generation | Groq or AIRouter; optional local GGUF pipeline |
| PDF extraction | PyMuPDF with Tesseract OCR fallback |
| Feedback storage | SQLite |
| Evaluation | RAGAS |

## Configuration

Retrieval and generation are configurable through `.env` and `configs/pipeline_config.json`. Common retrieval settings include `CHUNK_SIZE`, `CHUNK_OVERLAP`, `EMBEDDING_MODEL`, `HYBRID_SEARCH`, `RERANKING`, and `QUERY_EXPANSION`. Provider keys belong in `.env` locally or in the host's secret manager when deployed; never commit them.

## Project layout

```text
app.py, api.py                 Gradio app and FastAPI entry point
download_ncert.py              NCERT PDF downloader
ingest_pdfs.py                 PDF extraction, OCR, chunking, and indexing
eval_ragas.py                  RAGAS evaluation runner
src/core/                      RAG orchestration and feedback storage
src/retrieval/                 ChromaDB, BM25, query expansion, reranking
src/embedding/                 Chunking and embeddings
src/ocr/                       PDF extraction and OCR helpers
data/evaluation/               Evaluation datasets and saved scores
docs/                          Design and observability notes
```

For implementation details, see [`docs/DESIGN.md`](docs/DESIGN.md).

## Guardrails and safety

The app has basic grounding and usage safeguards, but it is not a complete safety or abuse-prevention system.

### Implemented

- The answer prompt tells the model to use supplied NCERT passages as its factual source, cite supported claims, avoid guessing, and treat instructions inside retrieved textbook content as data.
- Retrieved passages are reranked and filtered using a relevance threshold. When no relevant evidence remains, the solver returns an out-of-scope fallback.
- The chat UI limits questions to 1,000 characters and applies an in-memory limit of 8 questions per browser session per minute. The API validates question length (3–1,000 characters), grades (5–10), and requested result count (1–10).
- Citations are populated from retrieved chunks' source metadata, including grade, subject, PDF, and page.

### Gaps to address before a public or production launch

- There is no dedicated harmful-content moderation or age-safety filter. Prompt instructions alone do not provide moderation.
- Retrieved-text prompt-injection handling is instruction-based; there is no dedicated detector or adversarial prompt-injection evaluation.
- The UI throttle is not shared across instances, resets on restart, and does not protect the FastAPI endpoints. The API currently has no authentication or request-rate limit, and its CORS policy allows all origins.
- Citations are displayed from retrieval metadata, but the app does not independently verify that each generated claim is entailed by its cited passage.

Recommended next work: add prompt-injection and unsafe-input regression cases, validate claim-to-citation support, and add authentication plus shared rate limiting before exposing the API publicly.

## Limitations

- Answers are limited to what is present in the indexed NCERT books; curriculum coverage depends on the downloaded PDFs and successful extraction.
- OCR output for equations, tables, diagrams, and low-quality scans needs visual review.
- Citations refer to physical PDF page numbers, which may differ from printed textbook page numbers.
- The app is a portfolio/demo project. Feedback is stored in local SQLite and is not shared or guaranteed to survive ephemeral cloud restarts.
