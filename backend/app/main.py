import asyncio
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone

from fastapi import FastAPI
from sqlalchemy import select
from fastapi.middleware.cors import CORSMiddleware

from app import models  # noqa: F401 - registers ORM models with SQLAlchemy metadata
from app.config import get_settings
from app.conversations import router as conversations_router
from app.database import Base, engine
from app.search import router as search_router
from app.models import Resume
from app.database import SessionLocal
from app.tasks import extract_resume
from app.job_matching import router as job_matching_router
from app.reconciliation import router as reconciliation_router
from app.uploads import router as uploads_router

settings = get_settings()


def _recover_stale_uploads() -> list[str]:
    """Reset queued and abandoned uploads and return IDs for startup dispatch."""
    cutoff = datetime.now(timezone.utc) - timedelta(minutes=5)
    stale = Resume.status.in_(("processing", "indexing"))
    if settings.celery_enabled:
        stale = stale & (Resume.updated_at < cutoff)
    with SessionLocal() as db:
        rows = db.scalars(select(Resume).where(
            Resume.retry_count < 3,
            ((Resume.status == "queued") | stale),
        ).order_by(Resume.updated_at)).all()
        resume_ids = [row.id for row in rows]
        for row in rows:
            row.status = "queued"
            row.searchable = False
            row.error_message = None
            row.retry_count += 1
            row.text_extracted_status = "done" if row.extracted_text else "pending"
            row.fields_extracted_status = "pending"
            row.embedded_status = "pending"
            row.qdrant_synced_status = "pending"
        db.commit()
    return resume_ids


@asynccontextmanager
async def lifespan(_: FastAPI):
    Base.metadata.create_all(bind=engine)
    resume_ids = await asyncio.to_thread(_recover_stale_uploads)
    for resume_id in resume_ids:
        if settings.celery_enabled:
            try:
                extract_resume.delay(resume_id)
                continue
            except Exception:
                pass
        asyncio.create_task(asyncio.to_thread(extract_resume.run, resume_id))
    yield

app = FastAPI(title=settings.app_name, version="0.1.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=list(dict.fromkeys([
        settings.frontend_origin,
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ])),
    allow_credentials=True,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization"],
)
app.include_router(uploads_router)
app.include_router(conversations_router)
app.include_router(search_router)
app.include_router(job_matching_router)
app.include_router(reconciliation_router)


@app.get("/")
async def root() -> dict[str, str]:
    return {"status": "ok", "service": "hiremolize-api", "health": "/api/health", "docs": "/docs"}


@app.get("/api/health")
async def health() -> dict[str, str]:
    return {"status": "ok", "service": "hiremolize-api"}
