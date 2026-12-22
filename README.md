# Resume Intelligence

An evidence-based recruitment assistant for searching, comparing, and shortlisting candidates from uploaded resumes. Built with React, FastAPI, PostgreSQL, Gemini, and Qdrant.

## Features

- Batch resume uploads with processing status, deduplication, and retry.
- Native PDF, DOCX, and text extraction with structured candidate profiles.
- Retrieval-augmented chat grounded in resume evidence, including contextual follow-up questions.
- Hybrid retrieval using Gemini embeddings, sparse text matching, and reciprocal rank fusion in Qdrant.
- Candidate search and profiles with skills, projects, experience, education, and source resumes.
- Job-description matching with evidence-based scores and requirement coverage.
- Side-by-side comparison of up to four candidates and persistent shortlists.
- Background processing with Celery and Redis, plus reconciliation tools.

## Retrieval pipeline

1. Upload and deduplicate resumes.
2. Extract text and structured candidate information.
3. Store profiles and evidence in PostgreSQL.
4. Chunk resume text and index dense and sparse representations in Qdrant.
5. Retrieve relevant passages for a query and generate a grounded response with Gemini.

Scores support human review. Missing evidence does not establish that a candidate lacks a qualification.

## Configuration

Copy `.env.example` to `.env` in the project root. Set `GEMINI_API_KEY` for AI processing and adjust `DATABASE_URL` for your PostgreSQL instance. Start the local services before running the API. Use anonymized sample resumes only.

## Run the UI

```sh
cd frontend
npm install
npm run dev
```

## Run the API

```sh
cd backend
python -m venv .venv
# Activate the environment, then:
python -m pip install -e .
python -m uvicorn app.main:app --reload
```

The API exposes `GET /api/health`, the upload-batch endpoints below, and `POST /api/search`. The app automatically reads the root `.env`; preserve your existing database URL and keep it private. Local Qdrant data is stored at `storage/qdrant`, and Redis must be listening at `localhost:6379`.

Start the worker from the `backend/` directory after activating the virtual environment:

```sh
python -m celery -A app.worker.celery_app worker --loglevel=INFO --pool=solo
```

Upload flow: create a batch with `POST /api/upload-batches`, send up to 50 supported files per request to `POST /api/upload-batches/{batch_id}/files`, then poll `GET /api/upload-batches/{batch_id}`. Failed processing can be retried with `POST /api/upload-batches/{batch_id}/files/{resume_id}/retry`. Legacy `.doc` conversion requires LibreOffice on the worker machine.

## Local services

```sh
docker compose up -d
```

This optional Docker setup starts PostgreSQL, a Qdrant server, and Redis. The Python app uses embedded local Qdrant by default. For a Qdrant server, set `QDRANT_URL=http://localhost:6333` in the root `.env`; server mode creates keyword payload indexes for candidate, tenant, resume, and section filters. If you run Redis through WSL instead, start it in Ubuntu with `sudo service redis-server start` before starting the Celery worker. The current local upload store does not yet have authentication, tenant isolation, private object storage, or retention controls. Use only anonymized sample resumes in this POC until those protections are implemented.

## POC scope

The first goal is to demonstrate the core workflow with authorized, anonymized resume data: processing status, exact candidate filters, retrieved resume evidence, and context-aware follow-ups. A 10,000-resume run is a benchmark milestone and requires representative data and an environment where processing throughput can be measured.


## Candidate name indexing

For an existing PostgreSQL database, apply backend/migrations/0002_candidate_name.sql in pgAdmin's Query Tool or with psql before restarting the API and worker. Fresh databases get the nullable indexed column from SQLAlchemy metadata.

From the backend/ directory, backfill existing records and queue all indexed resumes for idempotent re-indexing:

    python -m scripts.backfill_candidate_names
    python -m scripts.reindex

Keep the Celery worker running while re-indexing completes. The backfill script prints only the number of updated rows; it does not print candidate names.


## Candidate identity migration

The current `hiremolize` database role is not the owner of `public.resumes`; apply the additive migration using the PostgreSQL owner (in this setup, `postgres`) from pgAdmin Query Tool. Open `backend/migrations/0003_candidate_identity_pipeline.sql`, connect to `hiremolzhi_db` as `postgres`, and execute the whole script. It leaves existing resumes non-searchable until their Qdrant payloads are refreshed.

Then, from the `backend/` directory with the project virtual environment active, preview the data changes (read-only):

```powershell
python -m scripts.backfill_candidate_identity --reindex
```

Apply to a three-resume sample and reindex its points: 

```powershell
python -m scripts.backfill_candidate_identity --apply --limit 3 --reindex
```

After confirming the sample, process all existing rows in batches of 200: 

```powershell
python -m scripts.backfill_candidate_identity --apply --reindex
```

The script prints counts only. Reindexing uses deterministic Qdrant point IDs and is safe to repeat. Start/restart the API and Celery worker after the schema migration. The on-demand `GET /api/admin/reconciliation` report is counts-only and requires `ADMIN_RECONCILIATION_TOKEN` in the root `.env`, sent as the `X-Admin-Token` header.

## Structured extraction migration (Phase 2)

Install the new backend dependencies in the backend virtual environment with `python -m pip install -e .`. Before starting the updated API, apply `backend/migrations/0004_structured_resume_extraction.sql` in pgAdmin while connected to `hiremolzhi_db` as the PostgreSQL owner. It is additive; it does not rewrite or reprocess existing resumes. The root `.env` needs a valid `GEMINI_API_KEY`; `GEMINI_MODEL` selects the extraction model, `GEMINI_CHAT_MODEL` selects grounded chat generation, with `GEMINI_CHAT_FALLBACK_MODEL` used if that model is temporarily overloaded; `GEMINI_REVIEW_MODEL` and `GEMINI_EMBEDDING_MODEL` configure review and semantic indexing. All AI extraction, chat generation, and Gemini semantic embeddings use the Gemini API. Do not put the key in frontend configuration or share it in chat. Gemini embeddings use a new Qdrant collection. After installing dependencies and adding the key, run `python -m scripts.reindex` from `backend`; it reuses stored resume text and structured fields in batches and does not call Gemini to extract old resumes again.

Run the normal API and worker commands after the migration. To enable the nightly retry/reconciliation scheduler, run Celery Beat separately alongside the worker:

```powershell
python -m celery -A app.worker.celery_app beat --loglevel=INFO
```

The on-demand `POST /api/admin/reconciliation/retry` endpoint uses the same admin token and queues at most 200 failed/stale resumes per run, with three scheduled/manual retries per resume. `DELETE /api/admin/resumes/{resume_id}` removes both Qdrant point sets and the stored file after the resume row is deleted. Scanned PDFs remain unsupported until OCR is added; they are shown separately so HR can upload a digital copy.

## Production limits

This repository has no authenticated user or tenant context. The local search path is restricted to rows with no tenant assignment; adding a tenant ID to Qdrant is supported, but production access by tenant cannot be enabled safely until the production portal supplies an authenticated tenant identity. The default Qdrant backend is embedded local storage, which does not support payload indexes; set `QDRANT_URL` to a secured Qdrant server for production-scale filtered retrieval. The synthetic regression suite checks name resolution over 10,000 in-memory candidate records, but this is not a throughput benchmark for 10,000 PDF extractions or a production-readiness certification.
