from datetime import datetime, timezone
import re
from pathlib import Path

from sqlalchemy import delete, or_, select

from app.candidate_name import (
    candidate_filename_name, candidate_name_aliases, candidate_name_tokens,
    choose_candidate_name, normalize_candidate_name, parse_candidate_name,
)
from app.config import get_settings
from app.database import SessionLocal
from app.extraction import extract_document, extract_structured
from app.models import (Candidate, CandidateCertification, CandidateEducation,
                        CandidateExperience, CandidateProject, CandidateSkill,
                        CompanyAlias, CompanyEntity, SkillAlias, Resume)
from app.vector_store import index_resume
from app.worker import celery_app


def extract_text(path: Path) -> str:
    """Compatibility wrapper retained for existing callers."""
    return extract_document(path).text


def _contact_values(text: str) -> tuple[str | None, str | None]:
    email = next(iter(re.findall(r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}", text)), None)
    phones = [m for m in re.findall(r"(?<!\w)\+?\d[\d ().-]{7,}\d(?!\w)", text)
              if sum(c.isdigit() for c in m) >= 10]
    phone = phones[0].strip() if phones else None
    return email, phone


def _computed_experience_years(items: list[dict]) -> float | None:
    """Merge date intervals so overlapping jobs/internships are not double-counted."""
    from datetime import date
    months = {m.casefold()[:3]: i for i, m in enumerate(
        ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"), 1)}
    def month(value: str | None, end: bool = False) -> int | None:
        if not value: return None
        value = value.strip().casefold()
        if value in {"present", "current", "now"}:
            today = date.today(); return today.year * 12 + today.month - 1
        year_match = re.search(r"(?:19|20)\d{2}", value)
        if not year_match: return None
        year = int(year_match.group())
        word_match = next((n for n in months if re.search(rf"\b{n}[a-z]*\b", value)), None)
        numeric = re.search(r"\b(0?[1-9]|1[0-2])[/-](?:19|20)\d{2}\b", value)
        if word_match: m = months[word_match]
        elif numeric: m = int(numeric.group(1))
        else: m = 12 if end else 1
        return year * 12 + m - 1
    intervals = []
    for item in items:
        if item.get("internship"): continue
        start, end = month(item.get("start_date")), month(item.get("end_date"), True)
        if start is not None and end is not None and end >= start:
            intervals.append((start, end + 1))
    if not intervals: return 0.0 if not items else None
    intervals.sort(); total = 0; left, right = intervals[0]
    for start, end in intervals[1:]:
        if start <= right: right = max(right, end)
        else: total += right - left; left, right = start, end
    total += right - left
    return round(total / 12, 2)


def retry_recoverable_resumes(limit: int = 200) -> dict[str, int]:
    """Queue failed or stale processing rows with a persistent retry cap."""
    from datetime import timedelta
    cutoff = datetime.now(timezone.utc) - timedelta(hours=2)
    with SessionLocal() as db:
        rows = db.scalars(select(Resume).where(
            Resume.retry_count < 3,
            or_(Resume.status.in_(("failed", "queue_error")),
                ((Resume.status.in_(("queued", "processing", "indexing"))) & (Resume.updated_at < cutoff)))
        ).order_by(Resume.updated_at).limit(limit)).all()
        ids = [row.id for row in rows]
        for row in rows:
            row.status = "queued"
            row.searchable = False
            row.error_message = None
            row.retry_count += 1
        db.commit()
    queued = 0
    for resume_id in ids:
        try:
            extract_resume.delay(resume_id)
            queued += 1
        except Exception:
            with SessionLocal() as db:
                row = db.scalar(select(Resume).where(Resume.id == resume_id))
                if row is not None:
                    row.status = "queue_error"
                    row.error_message = "Background worker unavailable during automatic retry."
                    db.commit()
    return {"examined": len(ids), "queued": queued, "queue_errors": len(ids) - queued}


@celery_app.task(name="hiremolize.reconcile_stuck_resumes")
def reconcile_stuck_resumes() -> dict[str, int]:
    return retry_recoverable_resumes()
@celery_app.task(name="hiremolize.extract_resume", autoretry_for=(Exception,), retry_backoff=True, retry_kwargs={"max_retries": 3})
def extract_resume(resume_id: str) -> dict[str, str | int]:
    settings = get_settings()
    stage = "text_extracted"
    with SessionLocal() as db:
        resume = db.scalar(select(Resume).where(Resume.id == resume_id))
        if resume is None:
            return {"resume_id": resume_id, "status": "missing"}
        resume.status = "processing"
        resume.searchable = False
        resume.error_message = None
        resume.stage_errors = {}
        resume.text_extracted_status = "processing"
        resume.fields_extracted_status = "pending"
        resume.embedded_status = "pending"
        resume.qdrant_synced_status = "pending"
        storage_key = resume.storage_key
        filename = resume.original_filename
        candidate_id = resume.candidate_id or resume.id
        tenant_id = resume.tenant_id
        db.commit()

    try:
        document = extract_document(settings.resolved_upload_dir / storage_key)
        text = document.text
        if "unsupported_scanned" in document.flags:
            with SessionLocal() as db:
                resume = db.scalar(select(Resume).where(Resume.id == resume_id))
                if resume is not None:
                    resume.status = "unsupported_scanned"
                    resume.extraction_status = "unsupported_scanned"
                    resume.extraction_method = document.method
                    resume.extraction_page_count = document.page_count
                    resume.extraction_text_length = 0
                    resume.extraction_text_quality = document.quality
                    resume.extraction_flags = document.flags
                    resume.needs_review = True
                    resume.error_message = "This file appears to be scanned or image-only. Upload a text-searchable PDF or DOCX."
                    resume.text_extracted_status = "failed"
                    resume.searchable = False
                    db.commit()
            return {"resume_id": resume_id, "status": "unsupported_scanned"}
        if not text:
            raise ValueError("No selectable resume text was extracted.")
        extracted_at = datetime.now(timezone.utc)
        # Persist parsed source text before making any Gemini calls. The directory
        # can then show useful profile text even if structured extraction is slow
        # or the external model is temporarily unavailable.
        with SessionLocal() as db:
            current = db.scalar(select(Resume).where(Resume.id == resume_id))
            if current is None:
                return {"resume_id": resume_id, "status": "missing"}
            current.extracted_text = text
            current.extraction_method = document.method
            current.extraction_page_count = document.page_count
            current.extraction_text_length = len(text)
            current.extraction_text_quality = document.quality
            current.extraction_flags = document.flags
            current.text_extracted_status = "done"
            current.text_extracted_at = extracted_at
            current.error_message = None
            db.commit()
        stage = "fields_extracted"
        fields, used_model, model_flags = extract_structured(
            text, settings.gemini_bulk_model, settings.gemini_review_model,
            settings.extraction_max_chars_per_call,
        )
        identity = fields.get("candidate", {})
        model_candidate_name = identity.get("full_name")
        filename_name = candidate_filename_name(filename)
        parsed_candidate_name = parse_candidate_name(text, filename)
        candidate_name, candidate_name_conflict = choose_candidate_name(
            model_candidate_name, parsed_candidate_name, filename,
            fallback_name=f"Needs review {resume_id[:8]}",
        )
        extracted_name = bool(
            (model_candidate_name and model_candidate_name.strip())
            or (parsed_candidate_name and normalize_candidate_name(parsed_candidate_name) != normalize_candidate_name(filename_name))
        )
        normalized_name = normalize_candidate_name(candidate_name)
        tokens = candidate_name_tokens(candidate_name)
        email, phone = _contact_values(text)
        review_flags = list(dict.fromkeys(document.flags + model_flags))
        if candidate_name_conflict:
            review_flags.append("candidate_name_conflict")
        needs_review = (not extracted_name) or bool(review_flags)
        exp_years = _computed_experience_years(fields["experience"]["items"])
        fields["experience"]["total_experience_years_computed"] = exp_years
        extracted_fields: dict[str, str] = {}
        for label, section in (("Experience", "experience"), ("Education", "education"),
                               ("Skills", "skills"), ("Projects", "projects"),
                               ("Certifications", "certifications")):
            evidence = [x.get("evidence_text") for x in fields[section]["items"] if x.get("evidence_text")]
            if evidence: extracted_fields[label] = "\n".join(dict.fromkeys(evidence))

        with SessionLocal() as db:
            resume = db.scalar(select(Resume).where(Resume.id == resume_id))
            if resume is None:
                return {"resume_id": resume_id, "status": "missing"}
            resume.extracted_text = text
            resume.extracted_fields = extracted_fields
            resume.extraction_method = document.method
            resume.extraction_page_count = document.page_count
            resume.extraction_text_length = len(text)
            resume.extraction_text_quality = document.quality
            resume.extraction_status = "needs_review" if needs_review else "done"
            resume.extraction_flags = review_flags
            resume.candidate_name = candidate_name
            resume.name_normalized = normalized_name
            resume.name_tokens = tokens
            resume.name_aliases = candidate_name_aliases(candidate_name, filename, text)
            resume.needs_review = needs_review
            resume.candidate_id = candidate_id
            resume.text_extracted_status = "done"
            resume.text_extracted_at = extracted_at
            resume.fields_extracted_status = "done"
            resume.fields_extracted_at = extracted_at
            resume.status = "indexing"
            resume.error_message = None
            resume.stage_errors = {}
            db.merge(Candidate(
                id=candidate_id, tenant_id=tenant_id, resume_id=resume.id,
                file_hash=resume.sha256, full_name=candidate_name,
                name_normalized=normalized_name or "", name_tokens=tokens,
                name_aliases=candidate_name_aliases(candidate_name, filename, text),
                source_filename=filename, location=identity.get("location"),
                email=email, phone=phone, needs_review=needs_review,
                extraction_model=used_model, prompt_version=fields.get("prompt_version"),
                total_experience_years=exp_years,
                stated_total_experience=fields["experience"].get("stated_total_experience"),
            ))
            entity_models = {
                "experience": CandidateExperience, "education": CandidateEducation,
                "skills": CandidateSkill, "projects": CandidateProject,
                "certifications": CandidateCertification,
            }
            for section, entity_model in entity_models.items():
                db.execute(delete(entity_model).where(entity_model.candidate_id == candidate_id))
                for item in fields[section]["items"]:
                    data = dict(item)
                    evidence = data.pop("evidence_text", None)
                    confidence = data.pop("confidence", "low")
                    column_names = {
                        "experience": ("company_name", "company_name_normalized", "job_title", "start_date", "end_date", "location", "responsibilities", "internship"),
                        "education": ("level", "institution_name", "board_or_university", "degree", "specialization", "graduation_year", "cgpa_value", "cgpa_scale", "percentage_value", "marks_obtained", "marks_maximum", "original_text_value"),
                        "skills": ("original_text", "normalized_name", "category"),
                        "projects": ("project_name", "description", "technologies", "role", "domain"),
                        "certifications": ("certificate_name", "issuing_organization", "date", "credential_id"),
                    }[section]
                    typed = {key: data.get(key) for key in column_names}
                    if section == "experience" and data.get("company_name"):
                        alias_key = normalize_candidate_name(data["company_name"])
                        alias = db.get(CompanyAlias, alias_key)
                        company = db.get(CompanyEntity, alias.entity_id) if alias else None
                        typed["company_name_normalized"] = company.canonical_name if company else data["company_name"]
                    if section == "skills" and data.get("original_text"):
                        alias_key = normalize_candidate_name(data["original_text"])
                        skill_alias = db.get(SkillAlias, alias_key)
                        if skill_alias:
                            typed["normalized_name"] = skill_alias.normalized_name
                            data["normalized_name"] = skill_alias.normalized_name
                    db.add(entity_model(candidate_id=candidate_id, tenant_id=tenant_id,
                                        payload=data, evidence_text=evidence, **typed,
                                        confidence=confidence))
            db.flush()
            db.commit()

        stage = "embedded"
        def mark_embedded() -> None:
            nonlocal stage
            stage = "qdrant_synced"
            with SessionLocal() as db:
                current = db.scalar(select(Resume).where(Resume.id == resume_id))
                if current is not None:
                    current.embedded_status = "done"
                    current.embedded_at = datetime.now(timezone.utc)
                    db.commit()

        with SessionLocal() as db:
            current = db.scalar(select(Resume).where(Resume.id == resume_id))
            if current is not None:
                current.embedded_status = "processing"
                current.qdrant_synced_status = "pending"
                db.commit()
        chunk_count = index_resume(
            resume_id, filename, text, candidate_name=candidate_name,
            candidate_id=candidate_id, tenant_id=tenant_id, on_embedded=mark_embedded,
            structured=fields,
        )
        indexed_at = datetime.now(timezone.utc)
        with SessionLocal() as db:
            resume = db.scalar(select(Resume).where(Resume.id == resume_id))
            if resume is None:
                return {"resume_id": resume_id, "status": "missing"}
            resume.embedded_status = "done"
            resume.embedded_at = resume.embedded_at or indexed_at
            resume.qdrant_synced_status = "done"
            resume.qdrant_synced_at = indexed_at
            resume.status = "indexed"
            resume.searchable = all((
                resume.text_extracted_status == "done",
                resume.fields_extracted_status == "done",
                resume.embedded_status == "done",
                resume.qdrant_synced_status == "done",
            ))
            resume.error_message = None
            resume.stage_errors = {}
            db.commit()
        return {"resume_id": resume_id, "status": "indexed", "chunks": chunk_count}
    except Exception:
        with SessionLocal() as db:
            resume = db.scalar(select(Resume).where(Resume.id == resume_id))
            if resume is not None:
                resume.status = "failed"
                resume.searchable = False
                resume.error_message = "Resume processing failed. Retry processing or inspect the server error log."
                resume.stage_errors = {**(resume.stage_errors or {}), stage: "failed"}
                if stage == "text_extracted":
                    resume.text_extracted_status = "failed"
                elif stage == "embedded":
                    resume.embedded_status = "failed"
                elif stage == "qdrant_synced":
                    resume.qdrant_synced_status = "failed"
                elif stage == "fields_extracted":
                    resume.fields_extracted_status = "failed"
                db.commit()
        raise
