from collections import Counter
import hmac
from datetime import datetime, timedelta, timezone
from pathlib import Path
import re

from fastapi import APIRouter, Depends, Header, HTTPException
from sqlalchemy import distinct, func, select
from sqlalchemy.orm import Session

from app.config import get_settings
from app.database import get_db
from app.models import Candidate, Resume
from app.search import field_evidence
from app.vector_store import audit_qdrant_identity, delete_resume_points
from app.tasks import retry_recoverable_resumes

router = APIRouter(prefix="/api/admin", tags=["reconciliation"] )
def require_reconciliation_admin(x_admin_token: str | None = Header(default=None)) -> None:
    expected = get_settings().admin_reconciliation_token
    if not expected:
        raise HTTPException(status_code=503, detail="Reconciliation report is disabled until an admin token is configured.")
    if not x_admin_token or not hmac.compare_digest(x_admin_token, expected):
        raise HTTPException(status_code=403, detail="Admin token is invalid.")


FIELD_CHECKS = {
    "skills": (re.compile(r"\bskills?\b", re.I), "skills"),
    "education": (re.compile(r"\b(?:education|degree|university|college)\b", re.I), "education and qualifications"),
    "employment": (re.compile(r"\b(?:experience|employment|worked|company)\b", re.I), "experience"),
    "certifications": (re.compile(r"\b(?:certifications?|certificates?|license|training)\b", re.I), "certifications"),
}


@router.get("/reconciliation")
def reconciliation_report(
    db: Session = Depends(get_db),
    _: None = Depends(require_reconciliation_admin),
) -> dict[str, object]:
    """Counts-only integrity report for the local POC; no resume content is returned."""
    settings = get_settings()
    statement = select(
        Resume.id, Resume.candidate_id, Resume.tenant_id, Resume.storage_key,
        Resume.status, Resume.searchable, Resume.candidate_name, Resume.name_normalized,
        Resume.sha256, Resume.extracted_text, Resume.updated_at,
        Resume.text_extracted_status, Resume.fields_extracted_status,
        Resume.embedded_status, Resume.qdrant_synced_status,
        Resume.extraction_status, Resume.extraction_flags,
    )
    rows = db.execute(statement).yield_per(256)
    records = []
    status_counts: Counter[str] = Counter()
    missing_name = 0
    missing_fields: Counter[str] = Counter()
    stuck = 0
    pending_stages: Counter[str] = Counter()
    extraction_flags: Counter[str] = Counter()
    now = datetime.now(timezone.utc)
    for row in rows:
        records.append(row)
        status_counts[row.status] += 1
        for flag in row.extraction_flags or []:
            extraction_flags[str(flag)] += 1
        missing_name += int(not (row.candidate_name or "").strip())
        for field_name, (pattern, label) in FIELD_CHECKS.items():
            missing_fields[field_name] += int(not field_evidence(row.extracted_text or "", pattern, label))
        updated_at = row.updated_at
        if updated_at and updated_at.tzinfo is None:
            updated_at = updated_at.replace(tzinfo=timezone.utc)
        if row.status in {"processing", "indexing"} and updated_at and updated_at < now - timedelta(minutes=30):
            stuck += 1
        for stage in ("text_extracted", "fields_extracted", "embedded", "qdrant_synced"):
            if getattr(row, f"{stage}_status") != "done":
                pending_stages[stage] += 1

    storage_dir = settings.resolved_upload_dir
    storage_files = {path.name for path in storage_dir.rglob("*") if path.is_file()} if storage_dir.exists() else set()
    db_storage_keys = {row.storage_key for row in records}
    missing_file_count = sum(row.storage_key not in storage_files for row in records)
    orphan_file_count = len(storage_files - db_storage_keys)
    hashes = Counter(row.sha256 for row in records)
    names = Counter((row.name_normalized or "").casefold() for row in records if row.name_normalized)
    expected = {row.id: (row.candidate_id, row.tenant_id, bool(row.searchable)) for row in records}
    qdrant = audit_qdrant_identity(expected)
    candidate_count = db.scalar(select(func.count()).select_from(Candidate)) or 0
    duplicate_name_email_groups = db.scalar(
        select(func.count()).select_from(
            select(Candidate.name_normalized)
            .where(Candidate.email.is_not(None), Candidate.name_normalized.is_not(None))
            .group_by(Candidate.name_normalized)
            .having(func.count(distinct(func.lower(Candidate.email))) > 1)
            .subquery()
        )
    ) or 0

    return {
        "resumes_in_database": len(records),
        "candidate_records": candidate_count,
        "resume_files_in_storage": len(storage_files),
        "database_rows_missing_files": missing_file_count,
        "storage_files_without_database_rows": orphan_file_count,
        "searchable_resumes": sum(bool(row.searchable) for row in records),
        "status_counts": dict(status_counts),
        "candidates_missing_name": missing_name,
        "candidates_missing_fields": dict(missing_fields),
        "duplicate_file_hash_groups": sum(count > 1 for count in hashes.values()),
        "duplicate_normalized_name_groups": sum(count > 1 for count in names.values()),
        "stuck_processing_candidates_over_30m": stuck,
        "unfinished_stages": dict(pending_stages),
        "unsupported_scanned": status_counts.get("unsupported_scanned", 0),
        "needs_review": sum(1 for row in records if row.status == "needs_review"
                             or row.extraction_status == "needs_review" or row.needs_review),
        "candidate_name_email_conflict_groups": duplicate_name_email_groups,
        "extraction_flags": dict(extraction_flags),
        "qdrant": qdrant,
        "repair_performed": False,
    }


@router.post("/reconciliation/retry")
def retry_reconciliation(_: None = Depends(require_reconciliation_admin)) -> dict[str, int]:
    """On-demand counts-only retry for recoverable failed/stuck resumes."""
    return retry_recoverable_resumes()


@router.delete("/resumes/{resume_id}")
def delete_resume(resume_id: str, db: Session = Depends(get_db),
                  _: None = Depends(require_reconciliation_admin)) -> dict[str, str]:
    """Delete a resume and its candidate entities/vectors; admin token required."""
    resume = db.get(Resume, resume_id)
    if resume is None:
        raise HTTPException(status_code=404, detail="Resume not found")
    storage_dir = get_settings().resolved_upload_dir.resolve()
    file_path = (storage_dir / resume.storage_key).resolve()
    if storage_dir not in file_path.parents:
        raise HTTPException(status_code=500, detail="Resume storage path is invalid")
    resume.searchable = False
    db.commit()
    try:
        delete_resume_points(resume_id)
    except Exception as exc:
        raise HTTPException(status_code=503, detail="Could not remove resume vectors; retry the deletion.") from exc
    db.delete(resume)
    db.commit()
    file_path.unlink(missing_ok=True)
    return {"resume_id": resume_id, "status": "deleted"}
