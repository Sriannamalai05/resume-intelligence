from sqlalchemy import select

from app.candidate_name import parse_candidate_name
from app.database import SessionLocal
from app.models import Resume


def main() -> None:
    updated = 0
    with SessionLocal() as db:
        resumes = db.scalars(select(Resume).where(Resume.candidate_name.is_(None))).all()
        for resume in resumes:
            name = parse_candidate_name(resume.extracted_text or "", resume.original_filename)
            if name:
                resume.candidate_name = name
                updated += 1
        db.commit()
    print(f"Backfilled candidate names for {updated} resumes. Names are not printed.")


if __name__ == "__main__":
    main()
