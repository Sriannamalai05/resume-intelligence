"""Rebuild search vectors from stored resume text and structured fields."""

import argparse

from sqlalchemy import select

from app.database import SessionLocal
from app.models import (
    Candidate,
    CandidateCertification,
    CandidateEducation,
    CandidateExperience,
    CandidateProject,
    CandidateSkill,
    Resume,
)
from app.vector_store import index_resume

ENTITY_SECTIONS = (
    ("experience", CandidateExperience),
    ("education", CandidateEducation),
    ("skills", CandidateSkill),
    ("projects", CandidateProject),
    ("certifications", CandidateCertification),
)


def _structured_for_batch(db, resumes: list[Resume]) -> dict[str, dict]:
    candidate_ids = [resume.candidate_id or resume.id for resume in resumes]
    by_candidate: dict[str, dict] = {
        candidate_id: {section: {"items": []} for section, _ in ENTITY_SECTIONS}
        for candidate_id in candidate_ids
    }
    for section, entity_model in ENTITY_SECTIONS:
        rows = db.scalars(
            select(entity_model).where(entity_model.candidate_id.in_(candidate_ids))
        ).all()
        for row in rows:
            item = dict(row.payload or {})
            for column in entity_model.__table__.columns:
                if column.name not in {"id", "candidate_id", "tenant_id", "payload", "evidence_text", "confidence"}:
                    item[column.name] = getattr(row, column.name)
            item["evidence_text"] = row.evidence_text
            item["confidence"] = row.confidence
            by_candidate[row.candidate_id][section]["items"].append(item)
    return by_candidate


def main() -> None:
    parser = argparse.ArgumentParser(description="Reindex stored resumes into the current search collections.")
    parser.add_argument("--batch-size", type=int, default=100)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    if args.batch_size < 1 or (args.limit is not None and args.limit < 1):
        parser.error("--batch-size and --limit must be positive")

    indexed = failed = 0
    last_id = ""
    while args.limit is None or indexed + failed < args.limit:
        take = args.batch_size
        if args.limit is not None:
            take = min(take, args.limit - indexed - failed)
        with SessionLocal() as db:
            resumes = db.scalars(
                select(Resume)
                .where(
                    Resume.id > last_id,
                    Resume.status == "indexed",
                    Resume.searchable.is_(True),
                    Resume.extracted_text.is_not(None),
                )
                .order_by(Resume.id)
                .limit(take)
            ).all()
            if not resumes:
                break
            structured_by_candidate = _structured_for_batch(db, resumes)
            candidate_ids = [resume.candidate_id or resume.id for resume in resumes]
            candidates = db.scalars(select(Candidate).where(Candidate.id.in_(candidate_ids))).all()
            candidate_by_id = {candidate.id: candidate for candidate in candidates}
            for resume in resumes:
                last_id = resume.id
                candidate_id = resume.candidate_id or resume.id
                candidate = candidate_by_id.get(candidate_id)
                try:
                    index_resume(
                        resume.id,
                        resume.original_filename,
                        resume.extracted_text or "",
                        candidate_name=(candidate.full_name if candidate else resume.candidate_name),
                        candidate_id=candidate_id,
                        tenant_id=resume.tenant_id,
                        structured=structured_by_candidate.get(candidate_id, {}),
                    )
                    indexed += 1
                except Exception:
                    # Keep processing the rest of the batch; report only counts so
                    # resume text, names, and provider error contents stay private.
                    failed += 1
        print(f"processed: {indexed + failed} | indexed: {indexed} | failed: {failed}")

    print(f"reindex complete | indexed: {indexed} | failed: {failed}")


if __name__ == "__main__":
    main()
