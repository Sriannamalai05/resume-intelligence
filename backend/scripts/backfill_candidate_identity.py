from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone

from sqlalchemy import select

from app.candidate_name import (
    candidate_filename_name,
    candidate_name_aliases,
    choose_candidate_name,
    candidate_name_tokens,
    normalize_candidate_name,
    parse_candidate_name,
)
from app.database import SessionLocal
from app.models import Resume
from app.vector_store import index_resume


def run(dry_run: bool, limit: int | None, reindex: bool) -> None:
    counters = Counter()
    if dry_run:
        # Preview against the pre-migration schema without selecting unavailable new columns.
        with SessionLocal() as db:
            query = select(
                Resume.id, Resume.candidate_name, Resume.original_filename,
                Resume.extracted_text, Resume.status,
            ).order_by(Resume.id).execution_options(yield_per=200)
            if limit:
                query = query.limit(limit)
            for resume_id, existing_name, filename, text, status in db.execute(query):
                counters["examined"] += 1
                parsed = parse_candidate_name(text or "", filename)
                filename_name = candidate_filename_name(filename)
                name, conflict = choose_candidate_name(
                    existing_name, parsed, filename, f"Needs review {resume_id[:8]}"
                )
                extracted_name = bool(
                    parsed and normalize_candidate_name(parsed) != normalize_candidate_name(filename_name)
                )
                counters["identity_changes"] += int(existing_name != name or not normalize_candidate_name(existing_name))
                counters["name_conflicts"] += int(conflict)
                counters["needs_review"] += int(conflict or not (extracted_name or existing_name))
                counters["would_reindex"] += int(reindex and status == "indexed" and bool(text))
        print("mode: dry-run")
        print("reindex:", reindex)
        for key in sorted(counters):
            print(f"{key}: {counters[key]}")
        return

    processed = 0
    last_id = ""
    while limit is None or processed < limit:
        batch_size = 200 if limit is None else min(200, limit - processed)
        with SessionLocal() as db:
            rows = db.scalars(
                select(Resume).where(Resume.id > last_id).order_by(Resume.id).limit(batch_size)
            ).all()
            if not rows:
                break
            for resume in rows:
                existing_name = resume.candidate_name
                parsed = parse_candidate_name(resume.extracted_text or "", resume.original_filename)
                filename_name = candidate_filename_name(resume.original_filename)
                name, name_conflict = choose_candidate_name(
                    existing_name, parsed, resume.original_filename, f"Needs review {resume.id[:8]}"
                )
                extracted_name = bool(
                    parsed and normalize_candidate_name(parsed) != normalize_candidate_name(filename_name)
                )
                old_values = (resume.candidate_id, resume.name_normalized, resume.name_tokens, resume.name_aliases)
                normalized = normalize_candidate_name(name)
                tokens = candidate_name_tokens(name)
                aliases = candidate_name_aliases(name, resume.original_filename, resume.extracted_text or "")
                for alias in (existing_name, parsed if extracted_name else None):
                    if alias and normalize_candidate_name(alias) != normalized:
                        aliases = list(dict.fromkeys([*aliases, alias]))
                resume.candidate_id = resume.candidate_id or resume.id
                resume.candidate_name = name
                resume.name_normalized = normalized
                resume.name_tokens = tokens
                resume.name_aliases = aliases
                resume.needs_review = bool(name_conflict or not (extracted_name or existing_name))
                counters["needs_review"] += int(resume.needs_review)
                counters["name_conflicts"] += int(name_conflict)
                counters["identity_changed"] += int(old_values != (resume.candidate_id, normalized, tokens, aliases))
                if resume.extracted_text:
                    from app.search import FIELD_RULES, field_evidence
                    completed_at = datetime.now(timezone.utc)
                    resume.text_extracted_at = resume.text_extracted_at or completed_at
                    resume.fields_extracted_at = resume.fields_extracted_at or completed_at
                    resume.extracted_fields = {
                        label: evidence
                        for label, _, _, pattern in FIELD_RULES
                        if (evidence := field_evidence(resume.extracted_text, pattern, label))
                    }
                    resume.text_extracted_status = "done"
                    resume.fields_extracted_status = "done"
                if reindex and resume.extracted_text:
                    try:
                        count = index_resume(
                            resume.id, resume.original_filename, resume.extracted_text,
                            candidate_name=name, candidate_id=resume.candidate_id,
                            tenant_id=resume.tenant_id,
                        )
                        resume.embedded_status = "done"
                        resume.qdrant_synced_status = "done"
                        resume.embedded_at = resume.embedded_at or datetime.now(timezone.utc)
                        resume.qdrant_synced_at = datetime.now(timezone.utc)
                        resume.searchable = bool(
                            resume.text_extracted_status == "done"
                            and resume.fields_extracted_status == "done"
                        )
                        resume.status = "indexed" if resume.searchable else resume.status
                        resume.stage_errors = {}
                        counters["reindexed"] += 1
                        counters["points_written"] += count
                    except Exception:
                        resume.embedded_status = "failed"
                        resume.qdrant_synced_status = "failed"
                        resume.searchable = False
                        resume.stage_errors = {**(resume.stage_errors or {}), "qdrant_synced": "failed"}
                        resume.status = "failed"
                        counters["reindex_failed"] += 1
                last_id = resume.id
            db.commit()
            processed += len(rows)
    counters["examined"] = processed
    print("mode: apply")
    print("reindex:", reindex)
    for key in sorted(counters):
        print(f"{key}: {counters[key]}")


def main() -> None:
    parser = argparse.ArgumentParser(description='Backfill candidate identity and optionally reindex Qdrant points.')
    parser.add_argument('--apply', action='store_true', help='write changes; omit for a read-only dry run')
    parser.add_argument('--limit', type=int, default=None, help='limit the sample size')
    parser.add_argument('--reindex', action='store_true', help='recreate Qdrant payloads and vectors')
    args = parser.parse_args()
    run(dry_run=not args.apply, limit=args.limit, reindex=args.reindex)


if __name__ == '__main__':
    main()
