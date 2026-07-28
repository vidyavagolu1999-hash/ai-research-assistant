# AI Research & Knowledge Assistant

A production-oriented Retrieval-Augmented Generation (RAG) backend that lets users upload
research/technical PDFs, search across them semantically, ask grounded questions with citations,
compare documents, summarize them, and automatically classify them into topic categories using a
custom-trained TensorFlow model.

---

## 1. Project Overview

Organizations sit on large collections of technical documents that are hard to search with
keywords and dangerous to query with a generic LLM (hallucination risk). This project implements
a RAG pipeline — extract → chunk → embed → index → retrieve → generate — wrapped in a clean,
modular FastAPI backend, plus a TensorFlow classifier that auto-tags every uploaded document by
topic.

**Core capabilities**

| # | Capability | Where it's implemented |
|---|---|---|
| 1 | Understand multiple uploaded documents | `document_service.py` processing pipeline |
| 2 | Semantic search | `retrieval_service.py`, `vector_store.py`, `embedding_service.py` |
| 3 | Grounded answers with citations | `qa_service.py` |
| 4 | Compare documents | `compare_service.py` |
| 5 | Summarize documents | `summarize_service.py` |
| 6 | Classify documents (TensorFlow) | `ml/train_classifier.py`, `classification_service.py` |
| 7 | Conversation memory | `memory_service.py` |

---

## 2. Architecture

```
                                   ┌─────────────────────┐
                                   │      FastAPI App     │
                                   │   (app/main.py)      │
                                   └──────────┬───────────┘
                                              │
                    ┌─────────────────────────┼─────────────────────────┐
                    │                         │                         │
             ┌──────▼──────┐          ┌───────▼────────┐        ┌───────▼────────┐
             │  API Layer   │          │  Service Layer  │        │   Data Layer    │
             │ app/api/v1/  │──calls──▶│ app/services/   │──uses─▶│ app/db (SQLite) │
             └──────────────┘          └───────┬────────┘        └────────────────┘
                                                │
                        ┌───────────────────────┼───────────────────────┐
                        │                        │                       │
                ┌───────▼────────┐      ┌────────▼────────┐     ┌────────▼────────┐
                │  PDF Pipeline   │      │  Vector Store    │     │   LLM Client     │
                │ extract→clean→  │      │  (ChromaDB,      │     │ (OpenAI /        │
                │ chunk→embed     │      │  persistent)     │     │  Anthropic)      │
                └─────────────────┘      └──────────────────┘     └──────────────────┘
                                                │
                                        ┌────────▼────────┐
                                        │  TensorFlow      │
                                        │  Classifier      │
                                        │ (ml/saved_model) │
                                        └──────────────────┘
```

**Document Processing Pipeline** (runs in a `BackgroundTask` on upload):

```
Upload PDF → Text Extraction (pdfplumber + pypdf fallback)
           → Cleaning (whitespace/control-char normalization)
           → Sentence-aware overlapping chunking (chunking.py)
           → Embedding generation (sentence-transformers or OpenAI)
           → Indexing in ChromaDB (+ chunk rows in SQLite for BM25/audit)
           → Auto-classification (TensorFlow) → stored on the Document row
```

**Request flow for `/qa/ask`:**

```
question → resolve conversation scope (memory_service)
         → retrieve (keyword | semantic | hybrid) from vector store / BM25
         → build grounded prompt with numbered sources
         → LLM completion (constrained to given context only)
         → attach source documents, page numbers, retrieved chunks, confidence
         → record turn in ChatSession, log query for analytics
```

---

## 3. Technology Stack

| Layer | Choice | Why |
|---|---|---|
| API framework | FastAPI | async, auto OpenAPI docs, first-class Pydantic validation |
| Database | SQLite (SQLAlchemy ORM) | zero external infra for grading; swap `DATABASE_URL` for Postgres in prod |
| Vector DB | ChromaDB (persistent, local) | no external service required, still a real vector DB with ANN search |
| Embeddings | sentence-transformers (`all-MiniLM-L6-v2`) or OpenAI | pluggable via `EMBEDDING_PROVIDER` |
| LLM | Anthropic Claude or OpenAI GPT | pluggable via `LLM_PROVIDER` |
| Keyword search | rank-bm25 | classic sparse retrieval for hybrid search |
| ML classification | TensorFlow / Keras | required by assignment; Embedding→GlobalAvgPool→Dense text classifier |
| PDF parsing | pdfplumber (primary) + pypdf (fallback) | pdfplumber handles layout better; pypdf is a robust fallback |
| Testing | pytest + FastAPI TestClient | fast, no external services needed for the covered tests |

---

## 4. Chunking Strategy (documented per assignment requirement)

We use **sentence-aware, fixed-size chunking with overlap** (see `app/services/chunking.py`):

1. Text is split into sentences (not naive fixed-character cuts) so a chunk never ends mid-thought.
2. Sentences are packed into chunks up to `CHUNK_SIZE` (default 800 chars / ~150-200 tokens) —
   large enough to be a coherent, citable unit, small enough that a chunk's embedding stays
   precise and isn't diluted by unrelated content.
3. A `CHUNK_OVERLAP` (default 120 chars) tail from the previous chunk is carried into the next,
   so a claim and its supporting sentence split across a boundary aren't lost to the retriever.
4. Every chunk keeps its source **page number**, which is what powers accurate page citations in
   `/qa/ask` responses.

This is a deliberate middle ground: simpler than semantic/LLM-based chunk-boundary detection
(unnecessary cost/complexity for this scope), better than naive fixed-character chunking (which
regularly cuts sentences and hurts both embedding quality and citation readability).

---

## 5. Search Modes — when to use each

| Mode | Best for | Why |
|---|---|---|
| **Keyword (BM25)** | Exact terms, acronyms, proper nouns, identifiers/error codes | Dense embeddings can miss exact-match precision on rare tokens |
| **Semantic (embeddings)** | Natural-language, conceptual questions | Retrieves relevant content even when wording differs from the query |
| **Hybrid (default recommendation)** | General-purpose assistant use | Blends both scores (`HYBRID_ALPHA`) — best all-round recall + precision |

---

## 6. TensorFlow Classification Pipeline

`ml/train_classifier.py` implements all required stages:

1. **Data preprocessing** — load CSV, lowercase/clean text, stratified train/val/test split
2. **Feature engineering** — Keras `Tokenizer` (vocab) + padded integer sequences
3. **Model training** — `Embedding → GlobalAveragePooling1D → Dense(64, relu) → Dropout → Dense(softmax)`,
   a fast, appropriate architecture for short document excerpts (swap for LSTM/Transformer for
   longer full-document classification)
4. **Model evaluation** — accuracy + full `classification_report` on a held-out test split
5. **Model persistence** — saves `classifier.keras`, `tokenizer.pkl`, `label_encoder.pkl` to `ml/saved_model/`
6. **Prediction API** — `app/services/classification_service.py` loads these exact artifacts;
   exposed via `POST /api/v1/classify/text` and `POST /api/v1/classify/document/{id}`, and run
   automatically on every upload

**Categories:** Artificial Intelligence, Machine Learning, Computer Vision, Natural Language
Processing, Robotics, Cyber Security, Cloud Computing.

**Sample dataset:** `ml/sample_dataset/documents.csv` (63 hand-written labelled examples, 9 per
category) — this is intentionally small so the pipeline runs in seconds for grading/demo purposes.
Training and evaluation were run end-to-end during development (see terminal output below); with
only ~9 examples/class, held-out accuracy is naturally low. **For real accuracy, replace this CSV
with a larger dataset** (e.g. labelled arXiv abstracts by category) — no code changes are needed,
just re-run `python ml/train_classifier.py --data path/to/bigger.csv`.

```
Loaded 63 labelled examples across 7 categories
Split -> train=44 val=9 test=10
...
Test accuracy: 0.10   (expected/small-sample result — see note above)
Saved model + tokenizer + label encoder to ml/saved_model
```

Retrain any time with:
```bash
python ml/train_classifier.py --data ml/sample_dataset/documents.csv --epochs 40 --batch-size 4
```

---

## 7. Setup Instructions

### Prerequisites
- Python 3.11+
- An API key for either OpenAI or Anthropic (for the LLM-backed endpoints: QA, compare, summarize)

### Local setup

```bash
git clone <your-repo-url>
cd ai-research-assistant

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install -r requirements.txt

cp .env.example .env
# edit .env: set LLM_PROVIDER + the matching API key
#   (ANTHROPIC_API_KEY if LLM_PROVIDER=anthropic, OPENAI_API_KEY if LLM_PROVIDER=openai)

# Train the classifier once (produces ml/saved_model/*)
python ml/train_classifier.py

# Run the API
uvicorn app.main:app --reload
```

API docs: http://localhost:8000/docs (Swagger UI, auto-generated by FastAPI)
Alternative docs: http://localhost:8000/redoc

### Docker

```bash
docker compose -f docker/docker-compose.yml up --build
```

### Running tests

```bash
pytest tests/ -v
```
Note: a couple of tests that exercise semantic search require `sentence-transformers` to download
its model weights on first use (needs internet access once; cached afterward).

---

## 8. Environment Variables

See `.env.example` for the full list with defaults. Key ones:

| Variable | Purpose |
|---|---|
| `DATABASE_URL` | SQLAlchemy connection string (SQLite by default) |
| `CHROMA_PERSIST_DIR` | Local folder where vector data is persisted |
| `EMBEDDING_PROVIDER` / `EMBEDDING_MODEL` | `sentence-transformers` (local, free) or `openai` |
| `LLM_PROVIDER` | `anthropic` or `openai` |
| `ANTHROPIC_API_KEY` / `OPENAI_API_KEY` | LLM credentials — **never commit real values** |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | Chunking tuning (see §4) |
| `TOP_K` / `HYBRID_ALPHA` | Retrieval tuning |
| `CLASSIFIER_MODEL_DIR` | Where trained TF artifacts are loaded from |

---

## 9. API Documentation (summary)

Full interactive docs at `/docs`. A ready-to-import Postman collection is at
`postman/AI_Research_Assistant.postman_collection.json`.

| Method | Endpoint | Purpose |
|---|---|---|
| POST | `/api/v1/documents/upload` | Upload a PDF; processing runs in the background |
| GET | `/api/v1/documents` | List all documents + metadata/status |
| GET | `/api/v1/documents/{id}` | Get one document |
| POST | `/api/v1/documents/{id}/reprocess` | Re-run the pipeline (idempotent) |
| DELETE | `/api/v1/documents/{id}` | Delete a document (DB + vector store + file) |
| POST | `/api/v1/search` | Keyword / semantic / hybrid retrieval |
| POST | `/api/v1/qa/ask` | RAG question answering with citations + confidence |
| POST | `/api/v1/compare` | Compare 2+ documents along an aspect |
| POST | `/api/v1/summarize` | Executive / technical / bullet / key-takeaway summaries |
| POST | `/api/v1/classify/text` | Classify arbitrary text |
| POST | `/api/v1/classify/document/{id}` | (Re-)classify an uploaded document |
| POST | `/api/v1/chat/session` | Start a conversation session explicitly |
| GET | `/api/v1/analytics` | Knowledge-base analytics |

---

## 10. Assumptions

- A single organization / no multi-tenancy is assumed for the base scope (auth is listed as a
  bonus feature, not implemented in the base submission).
- PDFs are text-based (not scanned images); OCR is listed as a bonus/future improvement.
- Document processing runs as a FastAPI `BackgroundTask` in-process rather than a dedicated task
  queue — acceptable at demo scale, called out as a scaling limitation below.
- "Most queried documents" counts a document as queried whenever one of its chunks is retrieved
  and used in a QA answer (not on every raw search hit), per `Document.query_count`.

## 11. Design Decisions

- **Vector DB = ChromaDB, persistent, local**: satisfies "vector database indexing" without
  forcing a hosted service dependency for grading; the `VectorStore` class is a thin wrapper so
  swapping to Pinecone/Weaviate/pgvector later only touches one file.
- **LLM and embedding providers are both pluggable** behind one-method interfaces
  (`llm_client.py`, `embedding_service.py`) so the grader can run this with either OpenAI or
  Anthropic keys, whichever they have.
- **Conversation memory** tracks an explicit "last active document" per session rather than
  relying solely on the LLM to resolve pronouns from raw history — this is deterministic, cheap,
  and directly solves the "What are its limitations?" example in the assignment.
- **Compare/summarize retrieve per-document, not pooled**: for comparison, pooling all documents
  into one retrieval call lets bigger/more-similar documents dominate; retrieving separately per
  document guarantees every selected document contributes context.

## 12. Limitations

- Processing runs in-process (`BackgroundTasks`), not on a durable queue (Celery/RQ) — a crash
  mid-processing loses that job; acceptable for this scope, flagged as a production gap.
- BM25 keyword index is rebuilt in-memory per request rather than persisted — fine at the
  document counts expected here, would move to a persisted/inverted index (or OpenSearch) at
  scale.
- No authentication/multi-user isolation in the base submission (see Bonus Features below).
- OCR for scanned/image-only PDFs is not implemented.
- The bundled sample classifier dataset (63 rows) is a pipeline demonstration, not a production
  dataset — see §6.

## 13. Future Improvements

- Move processing to Celery/RQ + Redis for durability and horizontal scaling.
- Add authentication (JWT) and per-user document isolation.
- Add a reranking stage (cross-encoder) after hybrid retrieval for higher-precision top-k.
- OCR fallback (e.g. Tesseract) for scanned PDFs.
- Streaming LLM responses over SSE/WebSocket for `/qa/ask`.
- Swap the lightweight classifier for a fine-tuned transformer (e.g. DistilBERT) once a larger
  labelled dataset is available.

---

## 14. Repository Structure

```
ai-research-assistant/
├── app/
│   ├── main.py                  # FastAPI app, middleware, exception handlers
│   ├── core/                    # config.py, logging_config.py
│   ├── db/                      # SQLAlchemy models + session management
│   ├── schemas/                 # Pydantic request/response models
│   ├── services/                # All business logic (pipeline, RAG, ML, memory, analytics)
│   └── api/v1/                  # Route handlers, one file per resource
├── ml/
│   ├── train_classifier.py      # Full TF training pipeline (stages 1-5)
│   ├── sample_dataset/          # Labelled CSV for classifier training
│   └── saved_model/             # classifier.keras, tokenizer.pkl, label_encoder.pkl
├── sample_documents/            # Sample PDF for demo/testing
├── tests/                       # pytest suite
├── postman/                     # Postman collection
├── docker/                      # Dockerfile + docker-compose.yml
├── requirements.txt
├── .env.example
└── README.md
```

---

## 15. Submission Checklist

- [x] Complete source code
- [ ] Public GitHub repository (push this project and set visibility to public)
- [x] README documentation (this file)
- [x] Trained TensorFlow model (`ml/saved_model/`)
- [x] Sample documents (`sample_documents/`)
- [x] API documentation (`/docs` + Postman collection)
- [x] Postman Collection
- [ ] Screenshots demonstrating functionality (add after running locally — Swagger UI + a couple
      of example requests/responses are usually enough)
