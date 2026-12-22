import hashlib
import logging
import re
from pathlib import Path
from uuid import uuid4

from fastapi import APIRouter, BackgroundTasks, Depends, File, HTTPException, Query, UploadFile, status
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.config import get_settings
from app.database import get_db
from app.models import Resume, UploadBatch
from app.tasks import extract_resume

router = APIRouter(prefix="/api/upload-batches", tags=["resume uploads"])
logger = logging.getLogger(__name__)
ALLOWED_EXTENSIONS = {".pdf", ".doc", ".docx", ".odt", ".rtf", ".txt", ".md", ".html", ".htm"}


@router.post("", status_code=status.HTTP_201_CREATED)
def create_upload_batch(db: Session = Depends(get_db)) -> dict[str, str]:
    batch = UploadBatch()
    db.add(batch)
    db.commit()
    return {"batch_id": batch.id, "status": "created"}


@router.post("/{batch_id}/files", status_code=status.HTTP_202_ACCEPTED)
async def upload_files(
    batch_id: str,
    background_tasks: BackgroundTasks,
    files: list[UploadFile] = File(...),
    db: Session = Depends(get_db),
) -> dict[str, object]:
    settings = get_settings()
    batch = db.get(UploadBatch, batch_id)
    if batch is None:
        raise HTTPException(status_code=404, detail="Upload batch not found")
    if not files or len(files) > settings.upload_chunk_limit:
        raise HTTPException(status_code=400, detail=f"Upload between 1 and {settings.upload_chunk_limit} files per request")

    destination = settings.resolved_upload_dir
    destination.mkdir(parents=True, exist_ok=True)
    accepted: list[str] = []
    duplicates: list[str] = []
    duplicate_matches: list[dict[str, str]] = []
    rejected: list[dict[str, str]] = []

    for upload in files:
        original_name = Path(upload.filename or "resume").name
        suffix = Path(original_name).suffix.lower()
        safe_name = re.sub(r"[^A-Za-z0-9._-]", "_", original_name)[:255]
        if suffix not in ALLOWED_EXTENSIONS:
            rejected.append({"filename": safe_name, "reason": "Supported resume formats: PDF, DOC, DOCX, ODT, RTF, TXT, Markdown, and HTML."})
            await upload.close()
            continue

        data = await upload.read(settings.max_upload_bytes + 1)
        await upload.close()
        if not data or len(data) > settings.max_upload_bytes:
            rejected.append({"filename": safe_name, "reason": "File is empty or exceeds the 15 MB limit."})
            continue

        digest = hashlib.sha256(data).hexdigest()
        existing_filename = db.scalar(select(Resume.original_filename).where(Resume.sha256 == digest, Resume.tenant_id.is_(None)))
        if existing_filename:
            duplicates.append(safe_name)
            duplicate_matches.append({"filename": safe_name, "existing_filename": existing_filename})
            continue
        resume_id = str(uuid4())
        storage_key = f"{resume_id}{suffix}"
        target = (destination / storage_key).resolve()
        if destination not in target.parents:
            rejected.append({"filename": safe_name, "reason": "Invalid storage path."})
            continue
        target.write_bytes(data)
        resume = Resume(
            id=resume_id,
            candidate_id=str(uuid4()),
            tenant_id=None,
            batch_id=batch_id,
            original_filename=safe_name,
            content_type=upload.content_type or "application/octet-stream",
            sha256=digest,
            storage_key=storage_key,
            file_size=len(data),
            status="queued",
        )
        db.add(resume)
        try:
            db.commit()
        except IntegrityError:
            db.rollback()
            target.unlink(missing_ok=True)
            duplicates.append(safe_name)
            existing_filename = db.scalar(select(Resume.original_filename).where(Resume.sha256 == digest, Resume.tenant_id.is_(None)))
            duplicate_matches.append({"filename": safe_name, "existing_filename": existing_filename or "an existing resume with identical file contents"})
            continue
        except Exception:
            db.rollback()
            target.unlink(missing_ok=True)
            rejected.append({"filename": safe_name, "reason": "Could not save the resume record. Retry this file."})
            continue
        accepted.append(resume_id)

    queued: list[str] = []
    queue_errors: list[str] = []
    inline_fallbacks: list[str] = []
    for resume_id in accepted:
        if not settings.celery_enabled:
            background_tasks.add_task(extract_resume.run, resume_id)
            queued.append(resume_id)
            inline_fallbacks.append(resume_id)
            continue
        try:
            extract_resume.delay(resume_id)
            queued.append(resume_id)
        except Exception as exc:
            # Keep local development usable without Redis/Celery. FastAPI runs
            # extraction after returning the response, using the same task code.
            logger.warning("Celery unavailable; processing resume in API background: %s", resume_id)
            if background_tasks is not None:
                background_tasks.add_task(extract_resume.run, resume_id)
                queued.append(resume_id)
                inline_fallbacks.append(resume_id)
            else:
                queue_errors.append(resume_id)
                resume = db.get(Resume, resume_id)
                if resume is not None:
                    resume.status = "queue_error"
                    resume.error_message = "Could not queue or start background processing. Retry this file."
    batch.received_count += len(files)
    batch.duplicate_count += len(duplicates)
    batch.rejected_count += len(rejected)
    db.commit()

    return {
        "batch_id": batch_id,
        "accepted": queued,
        "duplicates": duplicates,
        "duplicate_matches": duplicate_matches,
        "rejected": rejected,
        "queue_errors": queue_errors,
        "inline_fallbacks": len(inline_fallbacks),
    }


@router.post("/{batch_id}/files/{resume_id}/retry", status_code=status.HTTP_202_ACCEPTED)
def retry_resume(batch_id: str, resume_id: str, background_tasks: BackgroundTasks, db: Session = Depends(get_db)) -> dict[str, str]:
    resume = db.scalar(select(Resume).where(Resume.id == resume_id, Resume.batch_id == batch_id))
    if resume is None:
        raise HTTPException(status_code=404, detail="Resume not found in this upload batch")
    if resume.status not in {"failed", "queue_error", "extracted"}:
        raise HTTPException(status_code=409, detail="Only failed or previously extracted resumes can be retried")
    if resume.retry_count >= 3:
        raise HTTPException(status_code=409, detail="This resume reached the retry limit; review the file and its extraction status.")
    resume.retry_count += 1
    resume.status = "queued"
    resume.error_message = None
    db.commit()
    if not get_settings().celery_enabled:
        background_tasks.add_task(extract_resume.run, resume.id)
        return {"resume_id": resume.id, "status": "queued", "processing_mode": "api_background_fallback"}
    try:
        extract_resume.delay(resume.id)
    except Exception as exc:
        logger.warning("Celery unavailable; retrying resume in API background: %s", resume.id)
        background_tasks.add_task(extract_resume.run, resume.id)
        return {"resume_id": resume.id, "status": "queued", "processing_mode": "api_background_fallback"}
    return {"resume_id": resume.id, "status": "queued", "processing_mode": "celery"}


@router.get("/{batch_id}")
def get_batch_status(
    batch_id: str,
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
) -> dict[str, object]:
    batch = db.get(UploadBatch, batch_id)
    if batch is None:
        raise HTTPException(status_code=404, detail="Upload batch not found")
    rows = db.execute(
        select(Resume.status, func.count(Resume.id))
        .where(Resume.batch_id == batch_id)
        .group_by(Resume.status)
    ).all()
    counts = {state: count for state, count in rows}
    accepted_total = sum(counts.values())
    page = db.scalars(
        select(Resume)
        .where(Resume.batch_id == batch_id)
        .order_by(Resume.created_at, Resume.id)
        .offset(offset)
        .limit(limit)
    ).all()
    return {
        "batch_id": batch_id,
        "total_received": batch.received_count,
        "accepted_files": accepted_total,
        "queued": counts.get("queued", 0),
        "processing": counts.get("processing", 0),
        "indexing": counts.get("indexing", 0),
        "indexed": counts.get("indexed", 0),
        "extracted": counts.get("extracted", 0) + counts.get("indexing", 0) + counts.get("indexed", 0),
        "failed": counts.get("failed", 0) + counts.get("queue_error", 0),
        "unsupported_scanned": counts.get("unsupported_scanned", 0),
        "needs_review": db.scalar(select(func.count(Resume.id)).where(
            Resume.batch_id == batch_id, Resume.needs_review.is_(True)
        )) or 0,
        "duplicates": batch.duplicate_count,
        "rejected": batch.rejected_count,
        "ready_for_search": counts.get("indexed", 0),
        "status_counts": counts,
        "files": [
            {
                "resume_id": resume.id,
                "filename": resume.original_filename,
                "status": resume.status,
                "error": resume.error_message,
                "extraction_status": resume.extraction_status,
                "needs_review": resume.needs_review,
            }
            for resume in page
        ],
        "limit": limit,
        "offset": offset,
    }
