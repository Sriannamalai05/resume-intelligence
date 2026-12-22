import logging
from difflib import SequenceMatcher
from pathlib import Path
import re
from datetime import date
from urllib.parse import urlsplit, urlunsplit

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, field_validator
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.config import get_settings
from app.database import get_db
from app.candidate_name import candidate_filename_name, candidate_name_tokens, normalize_candidate_name, redact_contact_details
from app.models import (
    Candidate, CandidateCertification, CandidateEducation, CandidateExperience,
    CandidateProject, CandidateSkill, ConversationMessage, Resume,
)
from app.gemini_chat import GeminiChatError, generate_grounded_answer
from app.vector_store import delete_resume_points, search_chunks

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api", tags=["candidate search"])

RESUME_BRIEF_PATTERN = re.compile(
    r"\b(?:summari[sz](?:e|ing)|resume\s+brief|resume\s+summary|"
    r"summary\s+of\s+(?:the\s+)?resume|explain\s+(?:(?:this|the|.+?)\s+)?resume|"
    r"brief\s+(?:(?:this|the|.+?)\s+)?resume|summary|brief)\b",
    re.I,
)
LINKEDIN_REQUEST_PATTERN = re.compile(r"\b(?:linkedin|linked\s*in|linkdin|linkdln|linkedln)\b", re.I)


def requests_linkedin_profile(query: str) -> bool:
    return bool(LINKEDIN_REQUEST_PATTERN.search(query or ""))


def requests_resume_brief(query: str) -> bool:
    query = query or ""
    if requests_linkedin_profile(query):
        return False
    if re.search(
        r"\b(?:summary|brief)\s+of\s+(?:the\s+)?(?:skills?|projects?|experience|"
        r"education|certifications?|qualifications?)\b",
        query,
        re.I,
    ):
        return False
    return bool(RESUME_BRIEF_PATTERN.search(query))


def _brief_text(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, (list, tuple)):
        return ", ".join(str(item).strip() for item in value if item is not None and str(item).strip())
    return str(value).strip()


def build_resume_brief(db: Session, resume: Resume) -> dict[str, object] | None:
    """Build a display-ready brief from structured records, then resume evidence."""
    candidate = db.scalar(select(Candidate).where(
        Candidate.resume_id == resume.id, Candidate.tenant_id.is_(None)
    ))
    def records(model):
        if candidate is None:
            return []
        return db.scalars(select(model).where(
            model.candidate_id == candidate.id, model.tenant_id.is_(None)
        )).all()

    experience_rows = records(CandidateExperience)
    education_rows = records(CandidateEducation)
    skill_rows = records(CandidateSkill)
    project_rows = records(CandidateProject)
    certification_rows = records(CandidateCertification)

    experience = [{
        "role": row.job_title,
        "company": row.company_name,
        "dates": " – ".join(value for value in (row.start_date, row.end_date) if value) or None,
        "location": row.location,
        "responsibilities": _brief_text(row.responsibilities),
        "evidence": row.evidence_text,
        "confidence": row.confidence,
    } for row in experience_rows]
    education = [{
        "degree": row.degree or row.level,
        "specialization": row.specialization,
        "institution": row.institution_name,
        "university": row.board_or_university,
        "year": row.graduation_year,
        "result": row.original_text_value or (
            f"{row.cgpa_value:g}/{row.cgpa_scale:g}" if row.cgpa_value is not None and row.cgpa_scale else
            f"{row.percentage_value:g}%" if row.percentage_value is not None else None
        ),
        "evidence": row.evidence_text,
        "confidence": row.confidence,
    } for row in education_rows]
    skills = [{
        "skill": row.original_text or row.normalized_name,
        "category": row.category,
        "evidence": row.evidence_text,
        "confidence": row.confidence,
    } for row in skill_rows]
    cleaned_skills = []
    for item in skills:
        cleaned = clean_skill_evidence(str(item.get("skill") or ""))
        if cleaned:
            item["skill"] = cleaned
            cleaned_skills.append(item)
    skills = cleaned_skills
    projects = [{
        "project": row.project_name,
        "role": row.role,
        "details": row.description,
        "tools": _brief_text(row.technologies),
        "evidence": row.evidence_text,
        "confidence": row.confidence,
    } for row in project_rows]
    certifications = [{
        "certificate": row.certificate_name,
        "issuer": row.issuing_organization,
        "date": row.date,
        "evidence": row.evidence_text,
        "confidence": row.confidence,
    } for row in certification_rows]

    # Layouts and extractor versions vary. When a typed section is missing,
    # retain the section evidence already saved during extraction, then fall
    # back to the full extracted text using the same field-specific parsers
    # as candidate Q&A. This never asks the language model to invent facts.
    stored = resume.extracted_fields or {}
    source_text = resume.extracted_text or ""

    def fallback_evidence(label: str, parser_label: str) -> str | None:
        # Always compare saved extraction with the original text. Older indexed
        # resumes may have partial structured fields; merging the deterministic
        # section evidence here makes brief answers improve without a per-file
        # manual code change or requiring the record to be re-uploaded.
        pieces = [_brief_text(stored.get(label))]
        if source_text:
            pattern = FIELD_SECTION_PATTERNS.get(parser_label) or re.compile(r"(?!)")
            parsed = field_evidence(source_text, pattern, parser_label)
            if parsed:
                pieces.append(parsed)
        unique = list(dict.fromkeys(piece for piece in pieces if piece))
        return "\n".join(unique) or None

    fallback = {
        "Experience": fallback_evidence("Experience", "experience"),
        "Education": fallback_evidence("Education", "education and qualifications"),
        "Skills": fallback_evidence("Skills", "skills"),
        "Projects": fallback_evidence("Projects", "projects"),
        "Certifications": fallback_evidence("Certifications", "certifications"),
    }
    def append_evidence_rows(rows, evidence, make_row):
        """Preserve section evidence even when typed extraction is incomplete."""
        if not evidence:
            return rows
        snippets = [part.strip(" \t•*-\r") for part in re.split(r"\n|\s*[|·]\s*", evidence) if part.strip(" \t•*-\r")]
        existing = [re.sub(r"[^a-z0-9]+", " ", _brief_text(row.get("evidence")).casefold()).strip() for row in rows]
        for snippet in snippets:
            normalized = re.sub(r"[^a-z0-9]+", " ", snippet.casefold()).strip()
            if len(normalized) < 10 or any(normalized in item or item in normalized for item in existing if item):
                continue
            rows.append(make_row(snippet))
            existing.append(normalized)
        return rows

    experience = append_evidence_rows(experience, fallback["Experience"], lambda item: {
        "role": None, "company": None, "dates": None, "location": None,
        "responsibilities": item, "evidence": item, "confidence": None})
    education = append_evidence_rows(education, fallback["Education"], lambda item: {
        "degree": None, "specialization": None, "institution": None, "university": None,
        "year": None, "result": None, "evidence": item, "confidence": None})
    skills = append_evidence_rows(skills, fallback["Skills"], lambda item: {
        "skill": item, "category": None, "evidence": item, "confidence": None})
    projects = append_evidence_rows(projects, fallback["Projects"], lambda item: {
        "project": None, "role": None, "details": item, "tools": None,
        "evidence": item, "confidence": None})
    certifications = append_evidence_rows(certifications, fallback["Certifications"], lambda item: {
        "certificate": item, "issuer": None, "date": None,
        "evidence": item, "confidence": None})

    experience_years = candidate.total_experience_years if candidate else None
    experience_label = candidate.stated_total_experience if candidate else None
    if not experience_label and experience_years is not None and experience_rows:
        experience_label = f"{experience_years:g} years (computed from listed dates)"
    most_recent = experience[0] if experience else {}
    # Older or incomplete structured extractions can still contain a clearly
    # stated job title in the source resume. Use that evidence in the profile
    # instead of displaying the generic extractor label or "Not stated".
    if not most_recent.get("role") and source_text:
        recovered_titles = job_title_evidence(source_text)
        recovered_experience = experience_evidence(source_text)
        if recovered_titles:
            recovered_role = recovered_titles.split(" · ", 1)[0]
            if experience:
                experience[0]["role"] = recovered_role
                if not experience[0].get("evidence"):
                    experience[0]["evidence"] = recovered_experience or recovered_role
            else:
                experience.append({
                    "role": recovered_role, "company": None, "dates": None,
                    "location": None, "responsibilities": None,
                    "evidence": recovered_experience or recovered_role,
                    "confidence": None,
                })
            most_recent = experience[0]
    profile = [
        {"label": "Candidate", "value": (candidate.full_name if candidate else None) or resume.candidate_name or candidate_filename_name(resume.original_filename)},
        {"label": "Most recent listed role", "value": most_recent.get("role")},
        {"label": "Location", "value": (candidate.location if candidate else None) or most_recent.get("location")},
        {"label": "Total experience", "value": experience_label},
    ]
    overview_parts = []
    if experience:
        role_company = " at ".join(value for value in (most_recent.get("role"), most_recent.get("company")) if value)
        overview_parts.append(f"The resume lists {len(experience)} work experience entr{'y' if len(experience) == 1 else 'ies'}" + (f", including {role_company}." if role_company else "."))
    if skills:
        skill_names = [item["skill"] for item in skills if item.get("skill")]
        if skill_names:
            overview_parts.append(f"It lists {len(skill_names)} skills, including {', '.join(skill_names[:5])}." )
    if projects:
        overview_parts.append(f"It includes {len(projects)} project entr{'y' if len(projects) == 1 else 'ies'}." )
    return {
        "candidate_name": (candidate.full_name if candidate else None) or resume.candidate_name or candidate_filename_name(resume.original_filename) or "Candidate",
        "overview": " ".join(overview_parts) or "Structured resume details are limited; see the extracted sections below.",
        "profile": profile,
        "experience": experience,
        "skills": skills,
        "projects": projects,
        "certifications": certifications,
        "education": education,
        "needs_review": bool((candidate.needs_review if candidate else False) or resume.needs_review),
        "extraction_flags": list(resume.extraction_flags or []),
    }

GITHUB_URL_PATTERN = re.compile(r"""(?:(?:https?://)?(?:www\.)?github\.com)/[^\s<>{}"']+""", re.I)


LINKEDIN_URL_PATTERN = re.compile(r"(?:(?:https?://)?(?:www\.)?linkedin\.com)/[^\s<>{}\"']+", re.I)
LINKEDIN_PLACEHOLDER_SLUGS = {
    "yourprofile", "yourname", "yourusername", "username", "linkedinprofile",
    "profileurl", "yourlinkedin", "yourlinkedinprofile", "example", "sample",
    "firstname", "lastname", "firstnamelastname", "yourlink",
}


def is_linkedin_placeholder(value: str) -> bool:
    """Return true for template URLs that must not be presented as real profiles."""
    candidate = value.strip().rstrip(".,;:!?)]}")
    if not candidate.lower().startswith(("https://", "http://")):
        candidate = "https://" + candidate
    try:
        parsed = urlsplit(candidate)
    except ValueError:
        return False
    if parsed.netloc.casefold() not in {"linkedin.com", "www.linkedin.com"}:
        return False
    segments = [segment.casefold() for segment in parsed.path.split("/") if segment]
    if len(segments) < 2 or segments[0] != "in":
        return False
    slug = re.sub(r"[^a-z0-9]", "", segments[1])
    return slug in LINKEDIN_PLACEHOLDER_SLUGS


def extract_github_links(text: str) -> list[str]:
    """Extract only HTTPS links whose actual host is github.com."""
    links: list[str] = []
    seen: set[str] = set()
    for raw in GITHUB_URL_PATTERN.findall(text or ""):
        candidate = raw.rstrip(".,;:!?)]}")
        if not candidate.lower().startswith(("https://", "http://")):
            candidate = "https://" + candidate
        try:
            parsed = urlsplit(candidate)
        except ValueError:
            continue
        if parsed.scheme.lower() not in {"http", "https"} or parsed.netloc.casefold() not in {"github.com", "www.github.com"}:
            continue
        segments = [segment for segment in parsed.path.split("/") if segment]
        if not segments or not re.fullmatch(r"[A-Za-z0-9-]{1,39}", segments[0]):
            continue
        safe_url = urlunsplit(("https", "github.com", parsed.path.rstrip("/"), parsed.query, parsed.fragment))
        if safe_url not in seen:
            seen.add(safe_url)
            links.append(safe_url)
    return links


def extract_linkedin_links(text: str) -> list[str]:
    """Extract and canonicalize candidate profile URLs, not arbitrary LinkedIn pages."""
    links: list[str] = []
    seen: set[str] = set()
    for raw in LINKEDIN_URL_PATTERN.findall(text or ""):
        candidate = raw.rstrip(".,;:!?)]}")
        if not candidate.lower().startswith(("https://", "http://")):
            candidate = "https://" + candidate
        if is_linkedin_placeholder(candidate):
            continue
        try:
            parsed = urlsplit(candidate)
        except ValueError:
            continue
        if parsed.scheme.lower() not in {"http", "https"} or parsed.netloc.casefold() not in {"linkedin.com", "www.linkedin.com"}:
            continue
        segments = [segment for segment in parsed.path.split("/") if segment]
        if len(segments) < 2 or segments[0].casefold() != "in":
            continue
        slug = segments[1]
        if not re.fullmatch(r"[A-Za-z0-9-]{2,100}", slug):
            continue
        if is_linkedin_placeholder(f"https://www.linkedin.com/in/{slug}"):
            continue
        # PDF text and clickable annotations often encode the same profile with
        # different tracking parameters, capitalization, or trailing paths.
        # Canonicalize to one stable profile URL so the UI never shows duplicates.
        safe_url = f"https://www.linkedin.com/in/{slug}/"
        dedupe_key = slug.casefold()
        if dedupe_key not in seen:
            seen.add(dedupe_key)
            links.append(safe_url)
    return links


def candidate_display_name(name: str | None, filename: str) -> str:
    """Prefer a clean candidate name over filename labels stored by older uploads."""
    if name:
        cleaned = candidate_filename_name(f"{name}.pdf")
        if cleaned and re.search(r"\b(?:resume|cv|profile|final|copy)\b", name, re.I):
            return cleaned
        return name
    return candidate_filename_name(filename) or filename or "Candidate"


def extract_pdf_links(path: Path) -> dict[str, list[str]]:
    """Read clickable GitHub and LinkedIn targets embedded in PDF annotations."""
    if path.suffix.casefold() != ".pdf":
        return {"github": [], "linkedin": []}
    try:
        import fitz

        links = {"github": [], "linkedin": []}
        with fitz.open(path) as document:
            for page in document:
                for annotation in page.get_links():
                    uri = annotation.get("uri")
                    if uri:
                        links["github"].extend(extract_github_links(str(uri)))
                        links["linkedin"].extend(extract_linkedin_links(str(uri)))
        return {platform: list(dict.fromkeys(urls)) for platform, urls in links.items()}
    except Exception:
        logger.warning("Could not read embedded PDF hyperlinks")
        return []


@router.get("/candidates")
def list_candidates(
    limit: int = Query(default=50, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
) -> dict[str, object]:
    total = db.scalar(select(func.count(Resume.id))) or 0
    resumes = db.scalars(
        select(Resume).order_by(Resume.created_at.desc(), Resume.id.desc()).offset(offset).limit(limit)
    ).all()
    return {
        "total": total,
        "limit": limit,
        "offset": offset,
        "candidates": [
            {
                "resume_id": resume.id,
                "filename": resume.original_filename,
                "status": resume.status,
                "uploaded_at": resume.created_at,
                "file_size": resume.file_size,
                "preview": (resume.extracted_text or "")[:320],
                "needs_review": resume.needs_review,
                "extraction_status": resume.extraction_status,
                "extraction_flags": resume.extraction_flags or [],
            }
            for resume in resumes
        ],
    }


@router.delete("/candidates/{resume_id}")
def delete_candidate(resume_id: str, db: Session = Depends(get_db)) -> dict[str, str]:
    """Delete one candidate resume, its source file, and its search vectors."""
    resume = db.get(Resume, resume_id)
    if resume is None:
        raise HTTPException(status_code=404, detail="Candidate resume not found")
    if resume.status in {"queued", "processing", "indexing"}:
        raise HTTPException(status_code=409, detail="Wait until resume processing finishes before deleting it.")
    upload_dir = get_settings().resolved_upload_dir.resolve()
    file_path = (upload_dir / resume.storage_key).resolve()
    if upload_dir not in file_path.parents:
        raise HTTPException(status_code=500, detail="Resume storage path is invalid")
    resume.searchable = False
    db.commit()
    try:
        delete_resume_points(resume_id)
    except Exception as exc:
        raise HTTPException(status_code=503, detail="Could not remove resume search data; retry the deletion.") from exc
    db.delete(resume)
    db.commit()
    file_path.unlink(missing_ok=True)
    return {"resume_id": resume_id, "status": "deleted"}


@router.get("/candidates/{resume_id}")
def get_candidate(resume_id: str, db: Session = Depends(get_db)) -> dict[str, object]:
    resume = db.get(Resume, resume_id)
    if resume is None:
        raise HTTPException(status_code=404, detail="Candidate resume not found")
    return {
        "resume_id": resume.id,
        "filename": resume.original_filename,
        "status": resume.status,
        "uploaded_at": resume.created_at,
        "file_size": resume.file_size,
        "profile_text": resume.extracted_text or "",
        "error": resume.error_message,
        "needs_review": resume.needs_review,
        "extraction_status": resume.extraction_status,
        "extraction_flags": resume.extraction_flags or [],
    }


@router.get("/candidates/{resume_id}/resume")
def get_candidate_resume(
    resume_id: str, download: bool = False, db: Session = Depends(get_db)
) -> FileResponse:
    resume = db.get(Resume, resume_id)
    if resume is None:
        raise HTTPException(status_code=404, detail="Candidate resume not found")
    upload_dir = get_settings().resolved_upload_dir.resolve()
    resume_path = (upload_dir / resume.storage_key).resolve()
    if upload_dir not in resume_path.parents:
        raise HTTPException(status_code=404, detail="Resume file not found")
    if not resume_path.is_file():
        raise HTTPException(status_code=404, detail="Resume file is not available on this server")
    disposition = "attachment" if download else "inline"
    return FileResponse(
        resume_path,
        media_type=resume.content_type,
        headers={"Content-Disposition": f'{disposition}; filename="{resume.original_filename}"'},
    )


class SearchRequest(BaseModel):
    query: str = Field(min_length=2, max_length=2000)
    limit: int = Field(default=8, ge=1, le=20)
    candidate_resume_id: str | None = None
    conversation_id: str | None = None

    @field_validator("query")
    @classmethod
    def strip_query(cls, value: str) -> str:
        value = value.strip()
        if len(value) < 2:
            raise ValueError("Enter at least two non-space characters.")
        return value


def requests_single_candidate(query: str) -> bool:
    normalized = query.lower()
    return bool(
        re.search(r"\b(?:one|single)\s+(?:candidate|resume|profile)\b", normalized)
        or re.search(r"\b(?:just|only)\s+(?:one|a|single)\s+(?:candidate|resume|profile)\b", normalized)
        or re.search(r"\b(?:candidate|resume|profile)\s+only\b", normalized)
    )


def requested_candidate_reference(query: str) -> str | None:
    """Recognize UUID candidate/resume IDs and candidate links pasted into chat."""
    match = re.search(
        r"(?:/candidates/|\b(?:candidate|resume)(?:\s+id)?\s*[:=]?\s*)"
        r"([0-9a-f]{8}-[0-9a-f]{4}-[1-8][0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12})",
        query,
        re.I,
    )
    return match.group(1).lower() if match else None


def requested_candidate_name(query: str) -> str | None:
    # Social-profile requests are commonly phrased informally, for example
    # “Aryan Devaragari give her github id”. Remove request/field words and
    # keep the remaining name tokens, independent of their word order.
    if re.search(r"\b(?:github|git\s*hub|gitub)\b", query, re.I):
        profile_request_words = CANDIDATE_QUERY_STOPWORDS | {
            "github", "git", "hub", "gitub", "id", "ids", "url", "urls",
            "link", "links", "profile", "profiles", "repository", "repositories",
            "account", "accounts", "username", "usernames", "handle", "handles",
            "her", "his", "their", "it", "u", "please", "candidate", "applicant",
            "linkedin", "linked", "in",
        }
        name_tokens = [
            token for token in re.findall(r"[A-Za-z0-9]+", query)
            if token.casefold() not in profile_request_words
        ]
        if len(name_tokens) >= 2:
            return " ".join(name_tokens)

    # Resolve named LinkedIn requests even when HR misspells the platform name.
    if requests_linkedin_profile(query):
        profile_request_words = CANDIDATE_QUERY_STOPWORDS | {
            "linkedin", "linked", "linkdin", "linkdln", "linkedln", "in",
            "id", "ids", "url", "urls", "link", "links", "profile", "profiles",
            "account", "accounts", "username", "usernames", "handle", "handles",
            "her", "his", "their", "it", "please", "candidate", "applicant",
        }
        name_tokens = [
            token for token in re.findall(r"[A-Za-z0-9]+", query)
            if token.casefold() not in profile_request_words
        ]
        if len(name_tokens) >= 2:
            return " ".join(name_tokens)

    # Candidate names may be typed from a filename (underscores) before an
    # informal question, for example “Sukanya_Bhattacharjee how company she
    # worked?”. Resolve the leading name before parsing the requested field.
    leading_name_question = re.match(
        r"^\s*(?P<name>[A-Za-z0-9][A-Za-z0-9._'’\-]*(?:\s+[A-Za-z0-9][A-Za-z0-9._'’\-]*){0,3})\s+"
        r"(?=(?:how|what|which|where|who|list|show|give|tell)\b)",
        query,
        re.I,
    )
    if leading_name_question and re.search(
        r"\b(?:skills?|projects?|experience|education|qualifications?|certifications?|"
        r"companies?|employers?|worked|roles?|job titles?|github|linkedin|summary|resume)\b",
        query[leading_name_question.end():],
        re.I,
    ):
        phrase = leading_name_question.group("name").strip(" .,!?:;_")
        phrase = re.sub(r"[_]+", " ", phrase)
        phrase = re.sub(r"\.(?:pdf|docx?|txt)$", "", phrase, flags=re.I)
        name_tokens = re.findall(r"[A-Za-z0-9]+", phrase)
        if (len(name_tokens) >= 2
                and not any(token.casefold() in CANDIDATE_QUERY_STOPWORDS for token in name_tokens)):
            return " ".join(name_tokens)

    # Pronoun references such as “I want to see his resume” refer to the
    # immediately selected candidate; they are not a candidate name.
    if re.search(r"\b(?:his|her|their|my|our|mine|ours|this|that|it|candidate(?:['’]s)?)\s+(?:resume|profile)\b", query, re.I):
        return None
    patterns = (
        r"\b(?:summari[sz](?:e|ing)|resume\s+brief|resume\s+summary)\s+(?:the\s+)?resume\s+(?:for|of)\s+(.+?)[?.!,]*$",
        r"\b(?:summari[sz](?:e|ing)|brief|explain)\s+(.+?)\s+(?:resume|profile)\b",
        r"\b(?:resume|profile)\s+(?:summary|brief)\s+(?:for|of)\s+(.+?)[?.!,]*$",
        r"\b(.+?)['’]s\s+(?:resume|profile)\b",
        r"\b(?:resume|profile)\s+(?:for|of|named)\s+(.+?)(?:\s+(?:resume|profile|details?|only|please))?[?.!,]*$",
        r"\b(?:show(?:ing)?|open(?:ing)?|get(?:ting)?|find|view(?:ing)?|watch(?:ing)?|see|download(?:ing)?|display|fetch|retrieve|send(?:ing)?)\s+(?:me\s+)?(?:the\s+)?(.+?)\s+(?:resume|profile)\b",
        r"\b(?:candidate|applicant)\s+(.+?)\s+(?:resume|profile)\b",
        r"^\s*(?:the\s+)?(.+?)\s+(?:resume|profile)(?:\s+(?:summary|brief|details?|only|please))?[?.!,]*\s*$",
        r"\b(?:named|called)\s+(.+?)[?.!,]*$",
    )
    # Capture a standalone name followed by a requested resume field so an
    # unmatched explicit person is never allowed to fall back to global search.
    field_first = re.search(
        r"^\s*(?:what|which|list|show|tell(?:\s+me)?|give(?:\s+me)?)\s+"
        r"(?:(?:are|is)\s+)?(?:the\s+)?"
        r"(?:skills?|tools?|projects?|experience|education|qualifications?|certifications?|certificates?|"
        r"companies?|employers?|cgpa|gpa|marks?|job titles?|"
        r"(?:github|git\s*hub|gitub)(?:\s+(?:ids?|urls?|links?|profile|repositories?|account|username|handle))?|repositories?)\s+"
        r"(?:(?:does|do|did|has|have|can|is|are)\s+)?(?P<name>.+?)"
        r"(?:\s+(?:know|knows|have|has|work|works|worked|is|are))?[?.!,]*\s*$",
        query,
        re.I,
    )
    if field_first:
        phrase = field_first.group("name").strip(" .,!?:;")
        if (len(normalize_for_match(phrase)) >= 3
                and not re.search(r"\b(?:any|anyone|somebody|someone|who|which|what|worked|work|candidate|candidates|applicant|applicants|people)\b", phrase, re.I)):
            return phrase

    explicit_field = re.search(
        r"^\s*(.+?)\s+(?:skills?|projects?|experience|education|qualifications?|"
        r"certifications?|certificates?|tools?|companies?|employers?|cgpa|gpa|marks?|job titles?|summaries?|briefs?|"
        r"(?:github|git\s*hub|gitub)(?:\s+(?:ids?|urls?|links?|profile|repositories?|account|username|handle))?|repositories?)"
        r"[?.!,]*\s*$",
        query,
        re.I,
    )
    reserved_starts = {
        "all", "find", "search", "compare", "which", "what", "who", "show",
        "list", "give", "tell", "candidates", "candidate", "applicants", "applicant",
        "how", "many", "does", "did", "has", "have", "any", "anyone", "someone", "somebody", "people", "worked", "work",
    }
    if explicit_field:
        phrase = explicit_field.group(1).strip(" .,!?:;")
        if re.search(r"\b(?:any|anyone|somebody|someone|who|which|what|worked|work|candidate|candidates|applicant|applicants|people)\b", phrase, re.I):
            return None
        first_word = re.findall(r"[A-Za-z]+", phrase)
        name_parts = []
        for word in first_word:
            parts = re.findall(r"[A-Z]?[a-z]+|[A-Z](?=[A-Z]?[a-z]|$)|[A-Z]+", word)
            name_parts.extend(parts or [word])
        # A single field term prefix such as "Python skills" is a broad skills
        # search, not a candidate name. Require a multi-part person name here.
        if first_word and len(name_parts) >= 2 and first_word[0].casefold() not in reserved_starts and len(normalize_for_match(phrase)) >= 3:
            return phrase

    normalized = " ".join(query.split())
    action_forms = {
        "give": "give", "gave": "give", "giving": "give",
        "send": "send", "sent": "send", "sending": "send",
        "download": "download", "downloaded": "download", "downloading": "download",
        "open": "open", "opened": "open", "opening": "open",
        "show": "show", "showed": "show", "showing": "show",
        "share": "share", "shared": "share", "sharing": "share",
        "view": "view", "viewed": "view", "viewing": "view",
        "see": "see", "seeing": "see", "seen": "see", "saw": "see",
        "watch": "watch", "watched": "watch", "watching": "watch",
        "get": "get", "got": "get", "getting": "get",
        "fetch": "fetch", "fetching": "fetch",
        "retrieve": "retrieve", "retrieved": "retrieve", "retrieving": "retrieve",
        "attach": "attach", "attached": "attach", "attaching": "attach",
        "provide": "provide", "provided": "provide", "providing": "provide",
    }
    action_variants = tuple(action_forms)
    normalized = re.sub(
        r"\b[A-Za-z]+\b",
        lambda match: action_forms.get(match.group(0).casefold()) or next((
            action_forms[variant] for variant in action_variants
            if len(match.group(0)) >= 4
            and SequenceMatcher(None, match.group(0).casefold(), variant).ratio() >= 0.82
        ), match.group(0)),
        normalized,
    )
    normalized = re.sub(
        r"^(?:(?:please\s+)?(?:(?:can|could|would)\s+you|"
        r"(?:i|we)\s+(?:want|need|wish)\s+to|i\s+would\s+like\s+to|"
        r"help\s+me\s+to)\s+)+",
        "", normalized, flags=re.I,
    )
    for pattern in patterns:
        match = re.search(pattern, normalized, re.I)
        if match:
            name = match.group(1).strip(" .,!?:;")
            name = re.sub(r"['’]s$", "", name).strip()
            name = re.sub(r"^(?:candidate|applicant)\s+", "", name, flags=re.I)
            name = re.sub(r"^(?:summari[sz](?:e|ing)|summary|brief|explain)\s+", "", name, flags=re.I).strip()
            name = re.sub(r"^(?:give|send|download|open|show|get|fetch|share|view|attach|provide)\s+(?:me\s+)?", "", name, flags=re.I).strip()
            generic = re.sub(
                r"^(?:(?:give|send(?:ing)?|download(?:ing)?|open(?:ing)?|show(?:ing)?|get(?:ting)?|fetch|retrieve|share|view(?:ing)?|watch(?:ing)?|see|attach|provide)\s+)?"
                r"(?:me\s+)?(?:(?:the|this|that)\s+)?",
                "", name, flags=re.I,
            ).strip().casefold()
            if generic not in {"candidate", "applicant", "resume", "cv", "profile", "his", "her", "their", "my", "our", "this", "that", "it"} and len(normalize_for_match(generic)) >= 3:
                return name
    return None


def normalize_for_match(value: str) -> str:
    return re.sub(r"[^a-z0-9]", "", value.lower())


CANDIDATE_QUERY_STOPWORDS = {
    "what", "which", "who", "does", "did", "is", "was", "has", "have",
    "the", "me", "show", "find", "give", "list", "tell", "please", "about",
    "experience", "employment", "worked", "work", "company", "companies",
    "employer", "employers", "previous", "project", "projects", "skill",
    "skills", "education", "qualification", "qualifications", "certification",
    "certifications", "certificate", "certificates", "marks", "mark", "cgpa",
    "gpa", "grade", "grades", "score", "scores", "class", "resume", "profile",
    "candidate", "candidates", "with", "from", "at", "in", "on", "for", "of",
    "their", "his", "her", "my", "our", "mine", "ours", "and", "or", "a", "an", "to", "do", "any",
    "i", "we", "you", "want", "would", "like", "need", "wish", "can", "could", "please",
    "download", "downloaded", "downloading", "open", "opened", "opening", "show", "showed", "showing",
    "view", "viewed", "viewing", "see", "seeing", "seen", "saw", "watch", "watched", "watching",
    "get", "got", "getting", "send", "sent", "sending", "share", "shared", "sharing",
    "fetch", "fetching", "retrieve", "retrieved", "retrieving", "attach", "attached", "attaching",
    "provide", "provided", "providing", "give", "gave", "giving", "want", "wanna", "wants",
    "summary", "summaries", "brief", "briefs",
    "github", "git", "hub", "gitub", "id", "ids", "url", "urls", "link", "links",
    "repository", "repositories", "username", "usernames", "handle", "handles", "account", "accounts",
}


def _candidate_identity_tokens(value: str | None) -> set[str]:
    return {token for token in candidate_name_tokens(value) if len(token) >= 1}


def candidate_name_matches_query(query: str, resumes: list[object]) -> list[object]:
    """Resolve candidate identity from stored names and aliases, never resume text."""
    query_tokens: set[str] = set()
    raw_tokens = re.findall(r"[A-Za-z0-9]+", query)
    single_letter_run: list[str] = []
    for token in raw_tokens + [""]:
        if len(token) == 1 and token.isalpha():
            single_letter_run.append(token)
            continue
        if len(single_letter_run) >= 3:
            packed = "".join(single_letter_run)
            parts = re.findall(r"[A-Z]?[a-z]+|[A-Z](?=[A-Z]?[a-z]|$)|[A-Z]+", packed)
            for part in parts or [packed]:
                value = part.casefold()
                if value not in CANDIDATE_QUERY_STOPWORDS:
                    query_tokens.add(value)
        single_letter_run.clear()
        parts = re.findall(r"[A-Z]?[a-z]+|[A-Z](?=[A-Z]?[a-z]|$)|[A-Z]+", token)
        for part in parts or [token]:
            value = part.casefold()
            if len(value) >= 2 and value not in CANDIDATE_QUERY_STOPWORDS:
                query_tokens.add(value)
    if not query_tokens:
        return []

    by_resume: dict[int, set[str]] = {}
    for resume in resumes:
        identity = getattr(resume, "candidate_name", None) or candidate_filename_name(
            getattr(resume, "original_filename", "")
        )
        tokens = _candidate_identity_tokens(identity)
        stored_tokens = getattr(resume, "name_tokens", None) or []
        tokens.update(str(token).casefold() for token in stored_tokens if token)
        aliases = getattr(resume, "name_aliases", None) or []
        for alias in aliases:
            tokens.update(_candidate_identity_tokens(str(alias)))
        filename = getattr(resume, "original_filename", "")
        tokens.update(_candidate_identity_tokens(candidate_filename_name(filename)))
        by_resume[id(resume)] = tokens

    exact = [resume for resume in resumes if by_resume[id(resume)] == query_tokens]
    if exact:
        return exact
    minimum = 2 if len(query_tokens) >= 2 else 1
    return [resume for resume in resumes if len(by_resume[id(resume)] & query_tokens) >= minimum]


def candidate_name_suggestions(query: str, candidates: list[object], limit: int = 3) -> list[str]:
    """Return confirmation suggestions only; never use them as retrieval scope."""
    query_key = normalize_candidate_name(query)
    if len(query_key) < 4:
        return []
    ranked: list[tuple[float, str, str]] = []
    seen: set[str] = set()
    for candidate in candidates:
        label = getattr(candidate, "candidate_name", None) or candidate_filename_name(
            getattr(candidate, "original_filename", "")
        )
        key = normalize_candidate_name(label)
        candidate_id = str(getattr(candidate, "candidate_id", None) or getattr(candidate, "id", ""))
        if not key or candidate_id in seen:
            continue
        seen.add(candidate_id)
        score = SequenceMatcher(None, query_key, key).ratio()
        if score >= 0.42:
            ranked.append((score, label, getattr(candidate, "original_filename", "")))
    ranked.sort(key=lambda item: item[0], reverse=True)
    return [f"{name} ({filename})" if filename else name for _, name, filename in ranked[:limit]]


def is_multi_candidate_search(query: str) -> bool:
    normalized = " ".join(query.casefold().split())
    return bool(re.search(
        r"\b(?:which|find|search|list|show|identify|who)\s+(?:all\s+)?(?:the\s+)?"
        r"(?:candidates?|applicants?|resumes?|people)\b|\bcompare\b|"
        r"\b(?:candidates?|applicants?)\s+(?:with|who|having)\b|"
        r"\bwho\s+(?:has|have|knows?|worked)\b|"
        r"\b(?:anyone|any\s+one|someone|somebody|any\s+candidate|any\s+applicant)\b.{0,120}\b(?:work(?:ed|ing)?|has|have|did|with|matching|matches)\b",
        normalized,
    ))


def multi_candidate_skill_focus(query: str) -> str | None:
    """Return the skill being asked about in a cross-candidate skill question."""
    query = re.sub(r"\s+", " ", query or "").strip(" ?.!;:")
    skill = re.search(r"\bskills?\b", query, re.I)
    if not skill:
        return None
    before = query[:skill.start()]
    after = query[skill.end():]
    after_match = re.match(r"\s+(?:in|for|like|such as)\s+(.+)", after, re.I)
    focus = after_match.group(1) if after_match else before
    focus = re.sub(
        r"^(?:(?:which|what|show|list|find|tell me|give me)\s+)*(?:(?:all|the)\s+)?"
        r"(?:candidates?|applicants?|people|resumes?)?\s*(?:(?:that|who)\s+)?"
        r"(?:(?:has|have|with|knows?|know|having|does|do)\s+)*(?:any\s+)?",
        "", focus, flags=re.I,
    )
    focus = re.sub(r"\b(?:candidate|applicant|people|resume|skill|skills)\b", " ", focus, flags=re.I)
    focus = re.sub(r"\s+", " ", focus).strip(" ?.!;:, -")
    if not focus or normalize_for_match(focus) in {"all", "any", "technical", "professional", "relevant", "core"}:
        return None
    return focus


def focused_skill_evidence(evidence: str, focus: str) -> str:
    """Keep only source-backed skill items relevant to the requested skill/category."""
    normalized_focus = normalize_for_match(focus)
    database_query = bool(re.search(r"\b(?:database|databases|db|sql)\b", normalized_focus))
    database_terms = re.compile(
        r"\b(?:database|databases|sql|mysql|postgres(?:ql)?|mongo(?:db)?|nosql|sqlite|"
        r"oracle|redis|cassandra|mariadb|dynamodb|firestore|couchdb|elastic(?:search)?)\b", re.I
    )
    aliases = {
        "javascript": ("javascript", "js"), "typescript": ("typescript", "ts"),
        "node js": ("node js", "nodejs"), "react": ("react", "react js", "reactjs"),
        "machine learning": ("machine learning", "ml"),
        "artificial intelligence": ("artificial intelligence", "ai"),
    }
    focus_variants = aliases.get(normalized_focus, (normalized_focus,))

    def matches(value: str) -> bool:
        normalized = normalize_for_match(value)
        if database_query:
            return bool(database_terms.search(value))
        return any(
            normalized == normalize_for_match(variant)
            or bool(re.search(rf"(?<![a-z0-9]){re.escape(variant.casefold())}(?![a-z0-9])", value.casefold()))
            for variant in focus_variants if normalize_for_match(variant)
        )

    selected: list[str] = []
    for group in re.split(r"\s*\|\s*", clean_skill_evidence(evidence)):
        if not group.strip():
            continue
        label, separator, raw_items = group.partition(":")
        items = [item.strip(" •-*–—:;,. ") for item in re.split(r"[,;]", raw_items if separator else group)]
        if database_query and separator and re.search(r"\b(?:databases?|db)\b", label, re.I):
            selected.extend(item for item in items if item)
        else:
            selected.extend(item for item in items if item and matches(item))
    return "; ".join(dict.fromkeys(selected))


def is_candidate_followup(query: str) -> bool:
    return bool(re.search(r"\b(?:he|his|him|she|her|hers|they|their|this candidate|that candidate)\b", query, re.I))


def is_bare_field_followup(query: str) -> bool:
    """Allow chat memory for a field-only follow-up, never an unrelated new query."""
    return bool(re.fullmatch(
        r"\s*(?:(?:and|also|what about|how about)\s+)?"
        r"(?:(?:how many years(?: of)?\s+)?(?:work\s+)?"
        r"(?:experience|projects?|skills?|education|qualifications?|certifications?|"
        r"certificates?|tools?|companies?|employers?|cgpa|gpa|marks?|job titles?|"
        r"(?:github|git\s*hub|gitub)(?:\s+(?:ids?|urls?|links?|profile|repositories?|account|username|handle))?|repositories?))"
        r"[?.!, ]*\s*",
        query,
        re.I,
    ))


def fuzzy_candidate_matches(db: Session, name: str) -> list[object]:
    """Use pg_trgm only as a conservative fallback for misspelled names."""
    if not db.bind or db.bind.dialect.name != "postgresql":
        return []
    normalized = normalize_candidate_name(name)
    if len(normalized) < 5:
        return []
    similarity = func.similarity(Resume.name_normalized, normalized)
    return list(db.scalars(
        select(Resume)
        .where(
            Resume.tenant_id.is_(None),
            Resume.name_normalized.op("%")(normalized),
            similarity >= 0.72,
        )
        .order_by(similarity.desc())
        .limit(4)
    ).all())


FIELD_RULES = (
    (
        "10th and 12th marks",
        "class 10 10th secondary school SSC class 12 12th higher secondary HSC marks grades percentages scores",
        re.compile(
            r"(?=.*\b(?:10th|class\s*(?:10|x)|ssc|secondary school|matriculation)\b)"
            r"(?=.*\b(?:12th|class\s*(?:12|xii)|hsc|higher secondary|intermediate)\b)",
            re.I,
        ),
        re.compile(
            r"\b(?:10th|class\s*(?:10|x)|ssc|secondary school|matriculation|"
            r"12th|class\s*(?:12|xii)|hsc|higher secondary|intermediate|marks?|percentage|grade|score)\b",
            re.I,
        ),
    ),
    (
        "job titles",
        "employment history job title role position held",
        re.compile(r"\b(?:job\s+titles?|position\s+titles?|previous\s+job\s+title|former\s+role)\b", re.I),
        re.compile(r"\b(?:title|role|position|job)\b", re.I),
    ),
    (
        "10th marks",
        "class 10 10th secondary school SSC marks grade percentage score",
        re.compile(r"\b(?:10th|class\s*(?:10|x)|ssc|secondary school|matriculation)\b", re.I),
        re.compile(r"\b(?:10th|class\s*(?:10|x)|ssc|secondary school|matriculation|marks?|percentage|grade|score)\b", re.I),
    ),
    (
        "12th marks",
        "class 12 12th higher secondary school HSC marks grade percentage score intermediate",
        re.compile(r"\b(?:12th|class\s*(?:12|xii)|hsc|higher secondary|intermediate)\b", re.I),
        re.compile(r"\b(?:12th|class\s*(?:12|xii)|hsc|higher secondary|intermediate|marks?|percentage|grade|score)\b", re.I),
    ),
    (
        "CGPA / GPA",
        "CGPA GPA cumulative grade point average academic score",
        re.compile(r"\b(?:cgpa|gpa|grade point average)\b", re.I),
        re.compile(r"\b(?:cgpa|gpa|grade point average)\b", re.I),
    ),
    (
        "marks and percentages",
        "academic marks grades percentages exam scores",
        re.compile(r"\b(?:marks?|percentage|grades?|exam score|academic score)\b", re.I),
        re.compile(r"\b(?:marks?|percentage|grades?|exam score|academic score)\b", re.I),
    ),
    (
        "GitHub links",
        "GitHub profile repository repositories GitHub URL github.com",
        re.compile(r"\b(?:github|git\s*hub|gitub|repository links?)\b", re.I),
        GITHUB_URL_PATTERN,
    ),
    (
        "certifications",
        "certificates certifications licenses credentials training courses",
        re.compile(r"\b(?:certificates?|certifications?|licensed?|credentials?|training courses?)\b", re.I),
        re.compile(r"\b(?:certificates?|certifications?|licensed?|credentials?|training courses?)\b", re.I),
    ),
    (
        "projects",
        "projects portfolio capstone project title project work",
        re.compile(r"\b(?:projects?|portfolio|capstone)\b", re.I),
        re.compile(r"\b(?:projects?|portfolio|capstone|project title)\b", re.I),
    ),
    (
        "previous companies",
        "employment history previous employers companies worked at professional experience internships",
        re.compile(r"\b(?:companies|company|employers?|worked\s+(?:at|for)|employment history|organizations?|organisations?)\b", re.I),
        re.compile(r"\b(?:companies|company|employers?|worked\s+(?:at|for)|employment|professional experience|work experience|organizations?|organisations?)\b", re.I),
    ),
    (
        "experience",
        "work experience employment history job roles responsibilities career history",
        re.compile(r"\b(?:experience|employment history|work history|career history|roles? held|job history)\b", re.I),
        re.compile(r"\b(?:experience|employment|worked|position|role|job|internship)\b", re.I),
    ),
    (
        "education and qualifications",
        "education academic qualifications degrees college university school bachelor master diploma",
        re.compile(r"\b(?:education|academic|qualifications?|degrees?|college|university|school|bachelor|master|diploma)\b", re.I),
        re.compile(r"\b(?:education|academic|qualifications?|degrees?|college|university|school|bachelor|master|diploma|B\.?Tech|B\.?Sc|M\.?Sc|MCA|MBA)\b", re.I),
    ),
    (
        "tools",
        "software tools platforms applications technologies explicitly listed in the resume",
        re.compile(r"\b(?:tools?|software|platforms?|applications?)\b", re.I),
        re.compile(r"\b(?:tools?|software|platforms?|applications?)\b", re.I),
    ),
    (
        "skills",
        "skills technical skills programming languages technologies frameworks tools expertise",
        re.compile(r"\b(?:skills?|programming languages|technologies|frameworks|tools|expertise|proficient|libraries)\b", re.I),
        re.compile(r"\b(?:skills?|programming languages|technologies|frameworks|tools|expertise|proficient|libraries)\b", re.I),
    ),
)

SECTION_BOUNDARY = re.compile(
    r"(?<=[.!?;])\s+|(?=\b(?:EDUCATION|ACADEMIC|QUALIFICATIONS?|SKILLS|TECHNICAL SKILLS|PROJECTS?|CERTIFICATIONS?|EXPERIENCE|EMPLOYMENT|INTERNSHIPS?)\b)",
    re.I,
)


def detect_requested_field(query: str) -> tuple[str, str, re.Pattern[str]] | None:
    # Duration questions need the experience parser even when they say only
    # "years" and never use the word "experience".
    if asks_experience_duration(query):
        return (
            "experience",
            "work experience employment history job roles responsibilities career history",
            re.compile(r"\b(?:experience|employment|worked|position|role|job|internship)\b", re.I),
        )
    for label, search_hint, detector, evidence_pattern in FIELD_RULES:
        if detector.search(query):
            return label, search_hint, evidence_pattern
    return None


EXPERIENCE_ROLE_PATTERN = re.compile(
    r"\b(?:(?:senior|junior|lead|principal|associate|assistant|staff)\s+)*(?:(?:software|data|frontend|front-end|backend|back-end|full[\s-]?stack|web|mobile|machine learning|qa|quality|product|project|business|systems|network|devops|cloud|security|ui|ux)\s+){0,2}(?:engineer|developer|analyst|manager|consultant|intern|designer|architect|scientist|administrator|specialist|coordinator|executive|technician|officer|accountant|researcher|associate)\b",
    re.I,
)
EXPERIENCE_DATE_PATTERN = re.compile(
    r"\b(?:(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s+)?"
    r"(?:['’]\s*)?(?:(?:19|20)\d{2}|\d{2})\s*(?:[-–—]|to)\s*"
    r"(?:(?:present|current|now)|(?:(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s+)?"
    r"(?:['’]\s*)?(?:(?:19|20)\d{2}|\d{2}))\b",
    re.I,
)
EXPERIENCE_SECTION_START = re.compile(
    r"\b(?:PROFESSIONAL\s+EXPERIENCE|WORK\s+EXPERIENCE|EMPLOYMENT\s+HISTORY|WORK\s+HISTORY|CAREER\s+HISTORY|INTERNSHIP\s+EXPERIENCE|EXPERIENCE|INTERNSHIPS?)\b",
    re.I,
)
NON_EXPERIENCE_SECTION = re.compile(
    r"\b(?:EDUCATION|ACADEMIC\s+QUALIFICATIONS?|SKILLS|TECHNICAL\s+SKILLS|PROJECTS?|CERTIFICATIONS?|CERTIFICATES|ACHIEVEMENTS|PUBLICATIONS|LANGUAGES|REFERENCES|AWARDS|EXPERIENCE|EMPLOYMENT\s+HISTORY|WORK\s+HISTORY|PROFESSIONAL\s+SUMMARY|SUMMARY|OBJECTIVE|PERSONAL\s+PROFILE)\b"
)
FIELD_SECTION_PATTERNS = {
    "education and qualifications": re.compile(r"\b(?:EDUCATION|ACADEMIC\s+QUALIFICATIONS?|EDUCATIONAL\s+BACKGROUND|QUALIFICATIONS)\b"),
    "skills": re.compile(
        r"\b(?:TECHNICAL|CORE|PROFESSIONAL|RELEVANT|KEY)\s+SKILLS?\b|\bSKILLS?\s+(?:SUMMARY|AND\s+ABILITIES)\b|"
        r"\b(?:CORE|TECHNICAL|PROFESSIONAL)\s+COMPETENCIES\b|\bAREAS\s+OF\s+EXPERTISE\b|"
        r"\bTECHNICAL\s+(?:EXPERTISE|PROFICIENCIES)\b|\b(?:IT|SOFTWARE|COMPUTER)\s+SKILLS\b|"
        r"\bTOOLS\s+AND\s+TECHNOLOGIES\b|\bTECHNOLOGY\s+STACK\b|\bPROGRAMMING\s+LANGUAGES\b|"
        r"\bFRAMEWORKS?\s+AND\s+LIBRARIES\b|\bDATABASE\s+SKILLS\b|"
        r"\bCLOUD\s+AND\s+DEVOPS\s+SKILLS\b|\bDATA\s+ANALYSIS\s+SKILLS\b|"
        r"\bMACHINE\s+LEARNING\s+SKILLS\b|\bSOFT\s+SKILLS\b|\bINTERPERSONAL\s+SKILLS\b|"
        r"\bFUNCTIONAL\s+SKILLS\b|\bDOMAIN\s+EXPERTISE\b|\bSKILLS\b|\bTECHNOLOGIES\b|\bTOOLS\b", re.I),
    "projects": re.compile(r"\b(?:PROJECTS?|PROJECT\s+EXPERIENCE|SELECTED\s+PROJECTS|ACADEMIC\s+PROJECTS)\b"),
    "certifications": re.compile(r"\b(?:CERTIFICATIONS?|CERTIFICATES|LICENSES|TRAINING)\b"),
}


def section_evidence(text: str, heading_pattern: re.Pattern[str]) -> str:
    normalized = " ".join(text.split())
    heading = heading_pattern.search(normalized)
    if not heading:
        return ""
    end_match = NON_EXPERIENCE_SECTION.search(normalized, heading.end())
    end = end_match.start() if end_match else len(normalized)
    return normalized[heading.end():end].strip(" •-–—:;,. ")


def previous_companies_evidence(text: str) -> str:
    """Extract employer/title pairs from PDFs whose columns were read out of order."""
    lines = [" ".join(line.split()).strip(" •-–—:;,. ") for line in text.splitlines()]
    lines = [line for line in lines if line]
    # Parse employer names adjacent to dated roles. PDF extraction may interleave
    # a sidebar (skills/languages) between the role, employer, and dates.
    section_start = next(
        (i for i, line in enumerate(lines) if re.fullmatch(
            r"(?:(?:PROFESSIONAL|WORK|EMPLOYMENT|CAREER)\s+)?EXPERIENCE|"
            r"WORK\s+HISTORY|EMPLOYMENT\s+HISTORY",
            line, re.I,
        )),
        0,
    )
    work_lines = lines[section_start:]
    employer_cue = re.compile(
        r"\b(?:partners?|associates?|agency|architects?|architecture|studio|studios|"
        r"company|companies|corporation|corp\.?|inc\.?|llc|ltd\.?|limited|group|"
        r"technologies|technology|solutions|systems|services|school|university|college|"
        r"institute|foundation|consulting|consultants|media|bank|hospital)\b|^for\s+",
        re.I,
    )
    sidebar_noise = re.compile(
        r"^(?:soft skills|technical skills|skills|languages|education|projects?|"
        r"communication|creativity|attention to detail|management|organisation|"
        r"leadership|collaboration|english|bengali|hindi|marathi)$",
        re.I,
    )
    role_headings = []
    for index, line in enumerate(work_lines):
        letters = re.sub(r"[^A-Za-z]", "", line)
        uppercase_ratio = sum(char.isupper() for char in letters) / len(letters) if letters else 0
        role_like = bool(
            re.search(
                r"\b(?:ARCHITECT|DESIGNER|JOURNALIST|STRATEGIST|SPECIALIST|ENGINEER|DEVELOPER|"
                r"ANALYST|MANAGER|CONSULTANT|INTERN|EDITOR|WRITER|ASSOCIATE|EXECUTIVE|SCIENTIST)S?\b",
                line,
                re.I,
            )
        )
        if len(letters) >= 4 and uppercase_ratio >= 0.8 and len(line) <= 125 and role_like:
            role_headings.append(index)
    parsed_entries: list[tuple[str, str]] = []
    for date_index, line in enumerate(work_lines):
        if not EXPERIENCE_DATE_PATTERN.search(line):
            continue
        role_index = next((i for i in reversed(role_headings)
                           if i < date_index and date_index - i <= 40), None)
        if role_index is None:
            continue
        role = work_lines[role_index]
        employer_index = next((i for i in range(role_index + 1, date_index)
                               if employer_cue.search(work_lines[i]) and len(work_lines[i]) <= 220
                               and not EXPERIENCE_DATE_PATTERN.search(work_lines[i])
                               and not sidebar_noise.fullmatch(work_lines[i])), None)
        if employer_index is None:
            continue
        employer_line = work_lines[employer_index].strip(" •-–—:;,. ")
        if re.match(r"^partners?\s*[-:–—]", employer_line, re.I):
            employer = "Partner organizations (multiple listed)"
        else:
            employer = re.sub(r"^(?:for|at)\s+", "", employer_line, flags=re.I)
        if len(employer) > 260:
            employer = employer[:257].rsplit(" ", 1)[0] + "..."
        key = (normalize_for_match(employer), normalize_for_match(role))
        if key[0] and key not in {
            (normalize_for_match(existing[0]), normalize_for_match(existing[1]))
            for existing in parsed_entries
        }:
            parsed_entries.append((employer, role))
    if parsed_entries:
        return " · ".join(f"{company} — {role}" for company, role in parsed_entries)

    section_start = next(
        (i for i, line in enumerate(lines) if EXPERIENCE_SECTION_START.search(line)), 0
    )
    section_end = next(
        (i for i in range(section_start + 1, len(lines))
         if re.fullmatch(r"(?:EDUCATION|ACADEMIC QUALIFICATIONS?|PROJECTS?|CERTIFICATIONS?)", lines[i], re.I)),
        len(lines),
    )
    work_lines = lines[section_start:section_end]
    role_pairs: list[tuple[str, str]] = []
    generic = re.compile(
        r"^(?:professional experience|work experience|employment history|experience|"
        r"summary|skills|key skills|projects?|education|certifications?)$", re.I
    )
    for index, line in enumerate(work_lines):
        if len(line) > 140 or re.search(r"[,;.!?]", line) or not EXPERIENCE_ROLE_PATTERN.search(line):
            continue
        previous = work_lines[index - 1] if index else ""
        if (
            not previous or len(previous) > 90 or generic.fullmatch(previous)
            or re.search(r"[@•|]|https?://|\d{2,}", previous)
            or re.search(r"[.!?]", previous)
        ):
            continue
        pair = (previous, line)
        if pair not in role_pairs:
            role_pairs.append(pair)

    dates = [match.group(0) for match in EXPERIENCE_DATE_PATTERN.finditer(" ".join(work_lines))]
    if role_pairs:
        return " · ".join(
            f"{company} — {title}" + (f" ({dates[index]})" if index < len(dates) else "")
            for index, (company, title) in enumerate(role_pairs)
        )
    return ""


def structured_company_evidence(db: Session, resume_id: str, source_text: str) -> str:
    """Use extracted employer records only when the employer is present in source evidence."""
    candidate = db.scalar(select(Candidate).where(
        Candidate.resume_id == resume_id, Candidate.tenant_id.is_(None)
    ))
    if candidate is None:
        return ""
    rows = db.scalars(select(CandidateExperience).where(
        CandidateExperience.candidate_id == candidate.id,
        CandidateExperience.tenant_id.is_(None),
    )).all()
    source_key = normalize_for_match(source_text)
    evidence: list[str] = []
    for row in rows:
        company = " ".join((row.company_name or "").split()).strip(" •-–—:;,. ")
        if not company or normalize_for_match(company) not in source_key:
            continue
        details = [company]
        if row.job_title:
            details.append(row.job_title.strip())
        dates = " – ".join(value.strip() for value in (row.start_date, row.end_date) if value and value.strip())
        item = " — ".join(details)
        if dates:
            item += f" ({dates})"
        if item.casefold() not in {value.casefold() for value in evidence}:
            evidence.append(item)
    return " · ".join(evidence)


def all_company_evidence(db: Session, resume_id: str, source_text: str) -> str:
    """Combine verified structured employers with every employer parsed from the source."""
    parts = [
        structured_company_evidence(db, resume_id, source_text),
        previous_companies_evidence(source_text),
    ]
    combined: list[str] = []
    seen: set[str] = set()
    for part in parts:
        for entry in part.split(" · "):
            entry = entry.strip()
            company = entry.split(" — ", 1)[0].strip()
            key = normalize_for_match(company)
            if entry and key not in seen:
                seen.add(key)
                combined.append(entry)
    return " · ".join(combined)


def project_evidence(text: str) -> str:
    """Recover project title/technology lines when PDF text layout separates headings."""
    heading_evidence = section_evidence(text, FIELD_SECTION_PATTERNS["projects"])
    if heading_evidence:
        return heading_evidence[:2400]

    lines = [" ".join(line.split()).strip() for line in text.splitlines()]
    marker = re.compile(r"\b(?:tech(?:nology)?\s+stack|tools?\s+used|technologies\s+used)\s*:", re.I)
    recovered: list[str] = []
    for index, line in enumerate(lines):
        if not marker.search(line):
            continue
        block = [line.strip(" •-–—:;,. ")]
        next_index = index + 1
        while next_index < len(lines) and not lines[next_index].strip():
            next_index += 1
        if next_index < len(lines):
            following = lines[next_index].strip()
            if len(following) <= 240 and not following.startswith(("•", "-", "EDUCATION", "CERTIFICATIONS")) and not marker.search(following):
                block.append(following)
        excerpt = " ".join(part for part in block if part)
        if len(excerpt) >= 30 and excerpt not in recovered:
            recovered.append(excerpt)
    return " · ".join(recovered) if recovered else heading_evidence[:2400]


def structured_skill_evidence(db: Session, resume_id: str, source_text: str) -> str:
    """Recover only stored skill rows whose skill and evidence occur in this resume."""
    candidate = db.scalar(select(Candidate).where(
        Candidate.resume_id == resume_id, Candidate.tenant_id.is_(None)
    ))
    if candidate is None:
        return ""
    rows = db.scalars(select(CandidateSkill).where(
        CandidateSkill.candidate_id == candidate.id, CandidateSkill.tenant_id.is_(None)
    )).all()
    groups: dict[str, list[str]] = {}

    def occurs(value: str) -> bool:
        if not value.strip():
            return False
        if len(normalize_for_match(value)) <= 2:
            return bool(re.search(rf"(?<![A-Za-z0-9]){re.escape(value.strip())}(?![A-Za-z0-9])", source_text, re.I))
        return normalize_for_match(value) in normalize_for_match(source_text)

    for row in rows:
        skill = " ".join((row.original_text or row.normalized_name or "").split()).strip(" •-–—:;,. ")
        evidence = " ".join((row.evidence_text or "").split()).strip(" •-–—:;,. ")
        if not skill or not evidence or not _skill_evidence_is_real(skill) or not occurs(skill) or not occurs(evidence):
            continue
        category = " ".join((row.category or "Skills").split()).strip(" •-–—:;,. ") or "Skills"
        values = groups.setdefault(category, [])
        if normalize_for_match(skill) not in {normalize_for_match(item) for item in values}:
            values.append(skill)
    return " | ".join(f"{category}: {', '.join(values)}" for category, values in groups.items())


def structured_project_evidence(db: Session, resume_id: str, source_text: str) -> str:
    """Recover verified project records when PDF layout defeats plain-text parsing."""
    candidate = db.scalar(select(Candidate).where(
        Candidate.resume_id == resume_id, Candidate.tenant_id.is_(None)
    ))
    if candidate is None:
        return ""
    rows = db.scalars(select(CandidateProject).where(
        CandidateProject.candidate_id == candidate.id,
        CandidateProject.tenant_id.is_(None),
    )).all()
    source_key = normalize_for_match(source_text)
    evidence: list[str] = []
    for row in rows:
        name = " ".join((row.project_name or "").split()).strip(" •-–—:;,. ")
        source_excerpt = " ".join((row.evidence_text or "").split()).strip(" •-–—:;,. ")
        # A structured field can be stale or imperfect. Only surface it when its
        # title or source excerpt can be verified in this exact resume's text.
        verified_name = bool(name and normalize_for_match(name) in source_key)
        verified_excerpt = bool(source_excerpt and normalize_for_match(source_excerpt) in source_key)
        if not verified_name and not verified_excerpt:
            continue
        parts = [name] if verified_name else []
        if row.role and normalize_for_match(row.role) in source_key:
            parts.append(row.role.strip())
        if source_excerpt and verified_excerpt and normalize_for_match(source_excerpt) not in normalize_for_match(" ".join(parts)):
            parts.append(source_excerpt)
        elif row.description and normalize_for_match(row.description) in source_key:
            parts.append(row.description.strip())
        technologies = [
            str(value).strip() for value in (row.technologies or [])
            if str(value).strip() and normalize_for_match(str(value)) in source_key
        ]
        if technologies:
            parts.append("Technologies: " + ", ".join(dict.fromkeys(technologies)))
        item = " — ".join(dict.fromkeys(part for part in parts if part))
        if item and item.casefold() not in {value.casefold() for value in evidence}:
            evidence.append(item)
    return " · ".join(evidence)[:2400]


def experience_evidence(text: str) -> str:
    """Return employment evidence only; never substitute skills or project lists."""
    lines = [line.strip() for line in text.splitlines()]
    section_heading = re.compile(
        r"^(?:PROFESSIONAL\s+|WORK\s+|EMPLOYMENT\s+|CAREER\s+|INTERNSHIP\s+)*(?:EXPERIENCE|HISTORY)|INTERNSHIPS?|PROFESSIONAL\s+BACKGROUND$",
        re.I,
    )
    section_start = next(
        (index for index, line in enumerate(lines) if section_heading.fullmatch(line.strip(" :|•-–—"))),
        None,
    )
    if section_start is not None:
        other_heading = re.compile(
            r"^(?:EDUCATION|ACADEMIC\s+QUALIFICATIONS?|EDUCATIONAL\s+BACKGROUND|QUALIFICATIONS|"
            r"PROJECTS?|PROJECT\s+EXPERIENCE|SELECTED\s+PROJECTS|ACADEMIC\s+PROJECTS|"
            r"CERTIFICATIONS?|CERTIFICATES|LICENSES|TRAINING|ACHIEVEMENTS|PUBLICATIONS|LANGUAGES|"
            r"REFERENCES|AWARDS|SUMMARY|PROFESSIONAL\s+SUMMARY|OBJECTIVE|PERSONAL\s+PROFILE)$",
            re.I,
        )
        section_end = next(
            (index for index in range(section_start + 1, len(lines))
             if other_heading.fullmatch(lines[index].strip(" :|•-–—"))
             or FIELD_SECTION_PATTERNS["skills"].fullmatch(lines[index].strip(" :|•-–—"))),
            len(lines),
        )
        evidence = " ".join(" ".join(line.split()) for line in lines[section_start + 1:section_end]).strip(" •-–—:;,. ")
        return evidence[:3000]

    # Without an explicit employment heading, require a dated role. A mention of
    # "experience" in a skills statement or a project description is insufficient.
    normalized = " ".join(text.split())
    dated_roles = [
        match for match in EXPERIENCE_ROLE_PATTERN.finditer(normalized)
        if EXPERIENCE_DATE_PATTERN.search(normalized[match.start():match.start() + 220])
    ]
    if not dated_roles:
        return ""
    start = dated_roles[0].start()
    end_match = NON_EXPERIENCE_SECTION.search(normalized, start)
    end = end_match.start() if end_match else len(normalized)
    return normalized[start:end].strip(" •-–—:;,. ")[:3000]



def experience_duration_evidence(text: str) -> str:
    """Calculate approximate total months from dates in the employment section."""
    employment_text = experience_evidence(text)
    if employment_text:
        text = employment_text
    month_number = {
        "jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6,
        "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12,
    }
    month_name = r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?"
    year = r"(?:['’]\s*)?(?:19\d{2}|20\d{2}|\d{2})"
    date_range = re.compile(
        rf"(?P<sm>{month_name})?\s*(?P<sy>{year})\s*(?:[-–—]|to)\s*"
        rf"(?:(?P<present>present|current|now)|(?P<em>{month_name})?\s*(?P<ey>{year}))",
        re.I,
    )

    def year_number(value: str) -> int:
        digits = re.sub(r"[^0-9]", "", value)
        number = int(digits)
        if len(digits) == 2:
            return 2000 + number if number < 80 else 1900 + number
        return number

    current = date.today()
    ranges: list[tuple[int, int]] = []
    approximate = False
    for match in date_range.finditer(text):
        start_month_text = match.group("sm")
        start_month = month_number.get((start_month_text or "jan")[:3].lower(), 1)
        start = year_number(match.group("sy")) * 12 + start_month - 1
        if not start_month_text:
            approximate = True
        if match.group("present"):
            # Treat the current month as worked through its end.
            end = current.year * 12 + current.month
        else:
            end_month_text = match.group("em")
            # Month-level end dates include that final month. A year-only endpoint
            # stays anchored to January so we do not invent an entire extra year.
            end_month = month_number.get((end_month_text or "jan")[:3].lower(), 1)
            end = year_number(match.group("ey")) * 12 + end_month - 1
            if end_month_text:
                end += 1
            else:
                approximate = True
        if end > start:
            ranges.append((start, end))

    if not ranges:
        return ""
    ranges.sort()
    merged: list[list[int]] = []
    for start, end in ranges:
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    total_months = sum(end - start for start, end in merged)
    # A malformed PDF date or an unrelated date range must never become an
    # implausible career total. Leave the total unstated when ranges exceed a
    # conservative working-life bound; individual employment entries remain available.
    if total_months > 50 * 12:
        return ""
    years, months = divmod(total_months, 12)
    duration = f"{years} year{'s' if years != 1 else ''}"
    if months:
        duration += f" {months} month{'s' if months != 1 else ''}"
    if approximate:
        return (
            f"Approximate total from the resume's non-overlapping date ranges: about {years} year"
            f"{'s' if years != 1 else ''} (about {total_months} months); the resume gives year-level dates, "
            "so the exact months are not stated."
        )
    return f"Approximate total from the resume's non-overlapping month/year date ranges: {duration} ({total_months} months)."


def asks_experience_duration(query: str) -> bool:
    """Recognize duration questions across informal grammar and common typos."""
    normalized = re.sub(r"\bexperiance\b", "experience", query or "", flags=re.I)
    asks_duration = re.search(
        r"\b(?:how\s+(?:many|much|long)|total|number\s+of|(?:years?|months?)\s+of|duration)\b",
        normalized, re.I,
    )
    mentions_work = re.search(
        r"\b(?:years?|yrs?|months?|duration|long|time|experience|employment|worked?|working|career|tenure)\b",
        normalized, re.I,
    )
    return bool(asks_duration and mentions_work)


def asks_company_count(query: str) -> bool:
    return bool(re.search(
        r"\b(?:how\s+many|number\s+of|count\s+of)\b.{0,50}\b(?:companies|company|employers?)\b",
        query,
        re.I,
    ))

def job_title_evidence(text: str) -> str:
    employment = experience_evidence(text)
    titles: list[str] = []
    for match in EXPERIENCE_ROLE_PATTERN.finditer(employment):
        title = match.group().strip()
        if title and title.casefold() not in {value.casefold() for value in titles}:
            titles.append(title)
    return " · ".join(titles)



def certification_evidence(text: str) -> str:
    """Collect credentials from explicit sections and recover out-of-order PDF lists."""
    lines = [" ".join(line.split()).strip(" •-*–—:;,. ") for line in text.splitlines()]
    normalized = [re.sub(r"[^A-Z0-9]", "", line.upper()) for line in lines]
    certification_headings = {"CERTIFICATION", "CERTIFICATIONS", "CERTIFICATE", "CERTIFICATES", "LICENSES", "TRAINING"}
    section_stops = {
        "EDUCATION", "ACADEMICQUALIFICATIONS", "SKILLS", "KEYSKILLS", "RELEVANTTECHNICALSKILLS",
        "EXPERIENCE", "PROFESSIONALEXPERIENCE", "WORKEXPERIENCE", "INTERNSHIPEXPERIENCE",
        "PROJECTS", "KEYDATASCIENCEPROJECTS", "ACHIEVEMENTS", "SUMMARY", "PROFESSIONALSUMMARY", "LANGUAGES",
    }
    credential_line = re.compile(
        r"\b(?:certificates?|certifications?|certified|boot ?camp|license|credential|"
        r"coursera|upgrad|udemy|nptel|internshala|infosys\s+springboard|aws\s+skill\s+builder|"
        r"skill\s+builder|linkedin\s+learning|edx|pluralsight|simplilearn|great\s+learning|"
        r"skillshare|google\s+analytics|excelerate)\b",
        re.I,
    )
    section_credential_line = re.compile(
        r"\b(?:certificates?|certifications?|certified|boot ?camp|speciali[sz]ation|license|credential|"
        r"coursera|upgrad|udemy|nptel|internshala|infosys\s+springboard|aws\s+skill\s+builder|"
        r"skill\s+builder|linkedin\s+learning|edx|pluralsight|simplilearn|great\s+learning|"
        r"skillshare|google\s+analytics|excelerate|ai?cte)\b",
        re.I,
    )
    explicit_section: list[str] = []
    for index, heading in enumerate(normalized):
        if heading not in certification_headings:
            continue
        for position in range(index + 1, len(lines)):
            if normalized[position] in section_stops:
                break
            value = lines[position]
            # The section heading establishes the credential context. Resume entries
            # commonly list only a provider or course title (without saying
            # “certificate”), so retain readable lines until the next section.
            if (value and re.search(r"[A-Za-z0-9]", value)
                    and not re.search(r"higher secondary certificate", value, re.I)):
                explicit_section.append(value)

    candidates = explicit_section + [
        line for index, line in enumerate(lines)
        if line and normalized[index] not in certification_headings
        and not re.search(r"higher secondary certificate", line, re.I)
        and not re.search(r"infosys\s+springboard", line, re.I)
        and (
            not re.search(r"speciali[sz]ation", line, re.I)
            or re.search(r"coursera|upgrad|udemy|nptel|internshala|aws\s+skill\s+builder|edx|pluralsight", line, re.I)
        )
        and credential_line.search(line)
    ]
    unique: list[str] = []
    for item in candidates:
        if item.casefold() not in {value.casefold() for value in unique}:
            unique.append(item)
    return " · ".join(unique)

def skills_evidence(text: str) -> str:
    """Recover complete skill lists despite reordered or inconsistently labelled PDF text."""
    lines = [" ".join(line.split()).strip() for line in text.splitlines()]
    category = re.compile(
        r"^(?:[•*\-]\s*)?(?P<label>gen(?:erative)?\s*ai(?:\s*&\s*llms?)?\s+tools?|"
        r"ai\s+systems|content\s+evaluation|data\s+tools|productivity\s+tools|soft\s+skills|"
        r"technical\s+skills|key\s+skills|core\s+skills|professional\s+skills|relevant\s+technical\s+skills|relevant\s+skills|"
        r"skills\s+summary|professional\s+competencies|core\s+competencies|technical\s+competencies|"
        r"skills\s+and\s+abilities|programming\s+languages|frameworks?\s+and\s+libraries|"
        r"database\s+skills|cloud\s+and\s+devops\s+skills|data\s+analysis\s+skills|"
        r"machine\s+learning\s+skills|soft\s+skills|interpersonal\s+skills|functional\s+skills|"
        r"technical\s+expertise|areas\s+of\s+expertise|domain\s+expertise|technical\s+proficiencies|"
        r"it\s+skills|software\s+skills|computer\s+skills|tools\s+and\s+technologies|"
        r"technology\s+stack|technologies|ai/ml\s+libraries|ml/ai|deep\s+learning|"
        r"languages|frameworks?(?:\s*&\s*libraries)?|libraries|natural\s+language\s+processing|"
        r"nlp\s*&\s*llms?|generative\s+ai(?:\s*&\s*llms?)?|backend\s*&\s*apis|databases|"
        r"tools?(?:\s*&\s*devops)?|core\s+concepts|deployment|visuali[sz]ation|programming|skills?)"
        r"\s*:\s*(?P<items>.+)$",
        re.I,
    )
    categorized: list[str] = []
    for line in lines:
        match = category.match(line)
        if not match:
            continue
        entry = f"{' '.join(match.group('label').split())}: {match.group('items').strip(' •-–—:;,. ')}"
        if entry.casefold() not in {value.casefold() for value in categorized}:
            categorized.append(entry)
    categorized_evidence = " | ".join(categorized)

    def combine_skill_evidence(*parts: str) -> str:
        combined: list[str] = []
        seen: set[str] = set()
        for part in parts:
            for item in part.split(" | "):
                item = item.strip(" •-*–—:;,. ")
                key = normalize_for_match(item)
                if item and key not in seen:
                    combined.append(item)
                    seen.add(key)
        return " | ".join(combined)

    def compact_heading(value: str) -> str:
        # PDF extraction sometimes inserts a space between every heading letter.
        return re.sub(r"[^A-Z0-9]", "", value.upper())

    skill_headings = {
        "SKILLS", "KEYSKILLS", "TECHNICALSKILLS", "CORESKILLS",
        "PROFESSIONALSKILLS", "RELEVANTSKILLS", "SKILLSSUMMARY", "CORECOMPETENCIES",
        "TECHNICALCOMPETENCIES", "AREASOFEXPERTISE", "TECHNICALEXPERTISE",
        "PROFESSIONALCOMPETENCIES", "SKILLSANDABILITIES", "TECHNICALPROFICIENCIES",
        "ITSKILLS", "SOFTWARESKILLS", "COMPUTERSKILLS", "TOOLSANDTECHNOLOGIES",
        "TECHNOLOGIES", "TECHNOLOGYSTACK", "PROGRAMMINGLANGUAGES", "FRAMEWORKSANDLIBRARIES",
        "DATABASESKILLS", "CLOUDANDDEVOPSSKILLS", "DATAANALYSISSKILLS",
        "MACHINELEARNINGSKILLS", "SOFTSKILLS", "INTERPERSONALSKILLS", "FUNCTIONALSKILLS",
        "DOMAINEXPERTISE", "RELEVANTTECHNICALSKILLS",
    }
    section_stops = {
        "EDUCATION", "ACADEMICQUALIFICATIONS", "EXPERIENCE", "PROFESSIONALEXPERIENCE", "WORKEXPERIENCE",
        "INTERNSHIPEXPERIENCE", "PROJECTS", "KEYDATASCIENCEPROJECTS", "CERTIFICATIONS", "CERTIFICATES",
        "ACHIEVEMENTS", "SUMMARY", "PROFESSIONALSUMMARY", "OBJECTIVE", "PUBLICATIONS", "LANGUAGES",
        "HOBBIES", "CONTACT", "CONTACTME", "CONTACTDETAILS", "PERSONALINFORMATION",
    }
    for index, line in enumerate(lines):
        if compact_heading(line) not in skill_headings:
            continue
        has_following_content = False
        for following in lines[index + 1:]:
            compact = compact_heading(following)
            if compact in section_stops:
                break
            if following and not re.fullmatch(r"[•*\-\s]*", following):
                has_following_content = True
                break
        if has_following_content:
            continue
        preceding: list[str] = []
        started_list = False
        for before in reversed(lines[max(0, index - 6):index]):
            compact = compact_heading(before)
            if compact in section_stops or re.search(r"\b(?:PES|MES|CBSE|PCMB|PU|university|college|school)\b|%", before, re.I):
                break
            if not before:
                if started_list:
                    break
                continue
            if before.count(",") >= 2:
                started_list = True
                preceding.append(before)
            elif started_list and len(before) <= 100 and not re.search(r"[.!?]", before):
                preceding.append(before)
            elif not started_list and len(before) <= 70 and not re.search(r"[!?]", before):
                preceding.append(before)
            else:
                break
        if started_list:
            preceding.reverse()
            return combine_skill_evidence(categorized_evidence, " ".join(preceding))

    for index, line in enumerate(lines):
        if compact_heading(line) not in skill_headings:
            continue
        section: list[str] = []
        for following in lines[index + 1:]:
            compact = compact_heading(following)
            if compact in section_stops:
                break
            if following and not re.fullmatch(r"[•*\-\s]*", following):
                section.append(following.strip(" •-*–—:;,. "))
        if section and not any(re.search(r"\b(?:engineer|developer|analyst|manager|intern)\s*:", value, re.I) for value in section):
            return combine_skill_evidence(categorized_evidence, " | ".join(section))

    # Some PDF extractors place the section heading and all category bullets on
    # one long line (for example, “Core Skills • Languages: Python • Tools: SQL”).
    # Recover that section before the dated-job fallback can mistake a role title
    # for the candidate's skills.
    inline_heading = re.search(
        r"(?:\brelevant\s+technical\s+skills?|(?:technical|core|professional|relevant|key)\s+skills?|skills?\s+(?:summary|and\s+abilities)|"
        r"(?:core|technical|professional)\s+competencies|areas\s+of\s+expertise|technical\s+expertise|"
        r"technical\s+proficiencies|it\s+skills|software\s+skills|computer\s+skills|"
        r"tools\s+and\s+technologies|technologies|technology\s+stack|programming\s+languages|"
        r"frameworks?\s+and\s+libraries|database\s+skills|cloud\s+and\s+devops\s+skills|"
        r"data\s+analysis\s+skills|machine\s+learning\s+skills|soft\s+skills|"
        r"interpersonal\s+skills|functional\s+skills|domain\s+expertise)\b(?=\s*(?:[:•·|]|[-–—]\s))",
        text,
        re.I,
    )
    if inline_heading:
        inline_skills = text[inline_heading.end():]
        next_section = NON_EXPERIENCE_SECTION.search(inline_skills)
        if next_section:
            inline_skills = inline_skills[:next_section.start()]
        groups = [
            item.strip(" •●▪-*–—:;,. ")
            for item in re.split(r"\s*[•●▪]\s*|\s*\|\s*", inline_skills)
            if item.strip(" •●▪-*–—:;,. ")
        ]
        if groups:
            return combine_skill_evidence(categorized_evidence, " | ".join(groups))

    # Some resumes have a plain, one-skill-per-line list before the first dated job,
    # while their SKILLS heading was moved to the end of the PDF text stream.
    first_date = EXPERIENCE_DATE_PATTERN.search("\n".join(lines))
    if first_date:
        prefix = "\n".join(lines)[:first_date.start()]
        # An unlabeled list before the first job date is often an education
        # block (schools, boards, scores), not a skills section.
        if re.search(r"\b(?:education|academic\s+qualifications?|schooling)\b", prefix, re.I):
            return categorized_evidence
        terms = []
        excluded = re.compile(
            r"\b(?:linkedin|resume|curriculum vitae|email|phone|mobile|address|"
            r"achievement|runner up|university|college|school|bengaluru|india|cbse|icse|"
            r"personal information|technical expertise|can contribute|opportunities where|"
            r"results driven|proven track record|years of experience|seeking a|looking for|"
            r"professional summary|career objective)\b",
            re.I,
        )
        for line_index, raw in enumerate(prefix.splitlines()):
            item = raw.strip(" •-*–—:;,. ")
            if (
                line_index == 0 or not item or len(item) > 65 or re.search(r"[@|%]", item)
                or re.search(r"[!?]|\.(?:\s|$)", item) or re.search(r"\d{4,}", item)
                or ":" in item or excluded.search(item)
            ):
                continue
            if item.casefold() not in {value.casefold() for value in terms}:
                terms.append(item)
        if terms:
            return " | ".join(terms)
    return categorized_evidence

_NON_SKILL_EXACT = {
    "experience", "work experience", "professional experience", "employment history",
    "education", "projects", "certifications", "certificates", "achievements",
    "summary", "professional summary", "profile", "objective", "skills", "technical skills",
    "ai/ml engineer", "ai ml engineer", "machine learning engineer", "software engineer",
    "software developer", "data analyst", "data scientist", "intern", "internship",
    "professional skills", "relevant skills", "skills summary", "professional competencies",
    "technical competencies", "skills and abilities", "technical expertise", "it skills",
    "software skills", "computer skills", "tools and technologies", "technology stack",
    "programming languages", "frameworks and libraries", "database skills", "cloud and devops skills",
    "data analysis skills", "machine learning skills", "soft skills", "interpersonal skills",
    "functional skills", "domain expertise", "areas of expertise", "technical proficiencies",
}
_ROLE_ONLY_SKILL = re.compile(
    r"^(?:(?:ai\s*/?\s*ml|machine\s+learning|software|senior|junior|associate|data)\s+)?"
    r"(?:engineer|developer|analyst|scientist|manager|consultant|intern|specialist|architect)$",
    re.I,
)
_SKILL_CATEGORY_LABELS = {
    "skills", "technical skills", "key skills", "relevant technical skills", "programming languages",
    "languages", "languages & frameworks", "ai/ml libraries", "deep learning", "frameworks", "frameworks & libraries",
    "libraries", "backend & apis", "databases", "tools", "tools & devops", "tools & frameworks",
    "tools & design", "tools & platforms", "ai & data platforms", "content & seo", "marketing & research",
    "core concepts",
    "technologies", "programming", "soft skills", "generative ai tools", "areas of expertise",
    "technical proficiencies", "core competencies", "deployment", "visualization", "cloud platforms",
    "cloud services", "operating systems", "version control", "ci/cd tools", "languages & frameworks",
    "professional skills", "relevant skills", "skills summary", "professional competencies",
    "technical competencies", "skills and abilities", "technical expertise", "it skills",
    "software skills", "computer skills", "tools and technologies", "technology stack",
    "frameworks and libraries", "database skills", "cloud and devops skills", "data analysis skills",
    "machine learning skills", "interpersonal skills", "functional skills", "domain expertise",
}


_SKILL_DATE_NOISE = re.compile(
    r"^(?:(?:(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|"
    r"jul(?:y)?|aug(?:ust)?|sep(?:tember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\s+)?"
    r"(?:19|20)\d{2}(?:\s*(?:[-–—]|to)\s*(?:(?:(?:jan(?:uary)?|feb(?:ruary)?|"
    r"mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:tember)?|"
    r"oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\s+)?(?:19|20)\d{2}|present|current))?"
    r"|(?:0?[1-9]|1[0-2])[/](?:19|20)\d{2})$",
    re.I,
)


def _skill_evidence_is_real(value: str) -> bool:
    normalized = re.sub(r"[^a-z0-9+#]+", " ", value.casefold()).strip()
    if (not normalized or normalized in _NON_SKILL_EXACT
            or _ROLE_ONLY_SKILL.fullmatch(value.strip())
            or _SKILL_DATE_NOISE.fullmatch(value.strip())):
        return False
    if re.fullmatch(r"(?:experience|education|projects?|certifications?|summary|profile|objective)", normalized):
        return False
    return True


def clean_skill_evidence(value: str) -> str:
    """Keep source-backed skill terms, group categories, and remove duplicate entries."""
    non_skill_section = re.compile(
        r"(?:^|[;|•●▪]\s*)(?:INTERNSHIPS?|INTERNSHIP\s+EXPERIENCE|"
        r"WORK\s+EXPERIENCE|PROFESSIONAL\s+EXPERIENCE|EMPLOYMENT\s+HISTORY|"
        r"PROJECTS?|PROJECT\s+EXPERIENCE|EDUCATION|ACADEMIC\s+QUALIFICATIONS?|"
        r"CERTIFICATIONS?|CERTIFICATES|EXTRACURRICULAR\s+ACTIVITIES|"
        r"VOLUNTEERING(?:\s+EXPERIENCE)?|ACHIEVEMENTS|PUBLICATIONS|LINKS|"
        r"REFERENCES|PERSONAL\s+DETAILS|PERSONAL\s+INFORMATION|CONTACT(?:\s+ME|\s+DETAILS|\s+INFORMATION)?)"
        r"(?:\s*[:：]\s*[^;|•●▪]*)?",
        re.I,
    )
    value = value.replace("\r\n", "\n").replace("\r", "\n").replace("\n", " | ")
    boundary = non_skill_section.search(value)
    if boundary:
        value = value[:boundary.start()]

    category_aliases = {
        "skills", "technical skills", "key skills", "core skills", "professional skills",
        "relevant skills", "relevant technical skills", "skills summary", "skills and abilities",
        "programming languages", "languages", "languages & frameworks", "frameworks",
        "frameworks & libraries", "libraries", "databases", "database", "backend", "backend & apis",
        "frontend", "front-end", "back-end", "ai/ml", "ai/ml libraries", "ml/ai", "deep learning",
        "nlp & llms", "generative ai", "generative ai tools", "ai systems", "ai & data platforms",
        "data science / ml", "data tools", "technologies", "technology stack", "tools",
        "tools & devops", "tools & design", "tools & frameworks", "tools & platforms",
        "tools and technologies", "platforms", "cloud platforms", "cloud services",
        "aws services", "infrastructure as code", "ci/cd tools", "containers & orchestration",
        "operating systems", "web servers", "monitoring & logging", "scripting", "version control",
        "core concepts", "soft skills", "interpersonal skills", "functional skills",
        "domain expertise", "areas of expertise", "technical expertise", "technical proficiencies",
        "core competencies", "technical competencies", "professional competencies",
        "content & seo", "marketing & research", "data analysis skills", "machine learning skills",
        "cloud and devops skills", "database skills", "programming", "version control",
        "design tools", "content tools", "monitoring and troubleshoot tools", "webservices",
    }
    category_keys = {re.sub(r"[^a-z0-9]+", " ", label.casefold()).strip() for label in category_aliases}
    category_groups: dict[str, list[str]] = {}
    ungrouped: list[str] = []
    seen: set[str] = set()
    current_category: str | None = None

    def add_items(items: str, category: str | None) -> None:
        target = category_groups.setdefault(category, []) if category else ungrouped
        for raw_item in re.split(r"[,;]+", items):
            item = raw_item.strip(" •-*–—:;,. ")
            # A profile sentence can be returned by an extractor as one “skill”.
            # Preserve a short skill phrase before an explanatory infinitive,
            # while rejecting the prose clauses that follow it.
            skill_prefix = re.match(
                r"^(?P<skill>[\w+#./&-]+(?:\s+[\w+#./&-]+){0,3})\s+to\s+"
                r"(?:create|build|deliver|develop|design|engage|enhance|improve|provide|support|drive|manage|produce|help)\b",
                item, re.I,
            )
            if skill_prefix:
                item = skill_prefix.group("skill")
            if re.match(
                r"^(?:and\s+)?(?:builds?|creates?|enhances?|engages?|improves?|drives?|"
                r"delivers?|develops?|provides?|supports?|demonstrates?|achieves?)\b",
                item, re.I,
            ):
                continue
            key = re.sub(r"[^a-z0-9+#]+", " ", item.casefold()).strip()
            if not item or key in seen or not _skill_evidence_is_real(item):
                continue
            seen.add(key)
            target.append(item)

    for raw_part in value.split("|"):
        part = raw_part.strip(" •-*–—:;,. ")
        if not part:
            continue
        if ":" in part:
            label, items = part.split(":", 1)
            label = label.strip()
            label_key = re.sub(r"[^a-z0-9]+", " ", label.casefold()).strip()
            if label_key in category_keys:
                current_category = label
                add_items(items, current_category)
                continue
        else:
            loose_category = re.match(
                r"^(?P<label>AI\s*/\s*ML\s+Libraries|AI\s*&\s*Data\s+Platforms|"
                r"NLP\s*&\s*LLMs?|Deep\s+Learning|Core\s+Concepts|"
                r"Languages(?:\s*&\s*Frameworks?)?|Programming(?:\s+Languages)?|"
                r"Databases|Frameworks?|Libraries|Platforms?|Cloud\s+Platforms|Cloud\s+Services|"
                r"AWS\s+Services|Infrastructure\s+as\s+Code|CI/CD\s+Tools|"
                r"Containers\s*&\s*Orchestration|Operating\s+Systems|Web\s+Servers|"
                r"Monitoring\s*&\s*Logging|Version\s+Control|Scripting|"
                r"Tools?(?:\s*&\s*(?:DevOps|Design|Frameworks?|Platforms?))?|"
                r"Soft\s+Skills|Interpersonal\s+Skills|Functional\s+Skills|"
                r"Content\s*&\s*SEO|Marketing\s*&\s*Research)\s+(?P<items>.+)$",
                part, re.I,
            )
            if loose_category:
                current_category = loose_category.group("label")
                add_items(loose_category.group("items"), current_category)
                continue
            compact = re.sub(r"[^a-z0-9]+", " ", part.casefold()).strip()
            if compact in category_keys:
                current_category = part
                continue
        add_items(part, current_category)

    cleaned = [f"{label}: {', '.join(items)}" for label, items in category_groups.items() if items]
    cleaned.extend(ungrouped)
    return " | ".join(cleaned)


def tools_evidence(text: str) -> str:
    """Return explicitly labeled software/tools and direct tool-list phrases."""
    lines = [" ".join(line.split()).strip() for line in text.splitlines()]
    evidence: list[str] = []
    labeled_tools = re.compile(
        r"(?:^|[|•●▪])\s*(?:tools?(?:\s*(?:&|and)\s*(?:frameworks?|devops|technologies?))?|"
        r"software(?:\s+and\s+tools)?|platforms?|technology\s+stack)\s*[:：-]\s*"
        r"([^;|•●▪]+)",
        re.I,
    )
    mentioned_tools = re.compile(
        r"\b(?:tools?|software|platforms?)\s+(?:such\s+as|including|like)\s+([^.;\n|•●▪]+)",
        re.I,
    )
    for source in lines + [" ".join(lines)]:
        for pattern in (labeled_tools, mentioned_tools):
            for match in pattern.finditer(source):
                value = match.group(1).strip(" .,!?:;–—-")
                if value and normalize_for_match(value) not in {normalize_for_match(item) for item in evidence}:
                    evidence.append(value)
    return " · ".join(evidence)


def field_evidence(text: str, pattern: re.Pattern[str], field_label: str | None = None) -> str:
    if field_label == "job titles":
        return job_title_evidence(text)
    if field_label == "experience":
        evidence = experience_evidence(text)[:3000]
        # Date ranges may be laid out in a separate PDF column or section. Use
        # the full extracted resume for duration, then attach it to the role-only
        # excerpt so the deterministic answer path can calculate the total.
        duration = experience_duration_evidence(text)
        return f"{evidence} | {duration}" if evidence and duration else evidence
    if field_label == "previous companies":
        return previous_companies_evidence(text)[:2400]
    if field_label == "projects":
        return project_evidence(text)[:2400]
    if field_label == "skills":
        return clean_skill_evidence(skills_evidence(text))[:3000]
    if field_label == "tools":
        return tools_evidence(text)[:2400]
    if field_label == "certifications":
        return certification_evidence(text)[:2400]
    section_pattern = FIELD_SECTION_PATTERNS.get(field_label or "")
    if section_pattern:
        section = section_evidence(text, section_pattern)
        if section:
            return section
    parts = [part.strip(" •-–—") for part in SECTION_BOUNDARY.split(text)]
    matching = [part for part in parts if part and pattern.search(part)]
    return " ".join(matching)


@router.post("/search")
def search_candidates(request: SearchRequest, db: Session = Depends(get_db)) -> dict[str, object]:
    requested_field = detect_requested_field(request.query)
    resume_brief_requested = requests_resume_brief(request.query)
    candidate_name = requested_candidate_name(request.query)
    candidate_reference = requested_candidate_reference(request.query)
    previous_lookup_failed = False
    previous_state_ambiguous = False
    if (
        not request.candidate_resume_id and not candidate_name and not candidate_reference
        and request.conversation_id
        and (is_candidate_followup(request.query) or is_bare_field_followup(request.query) or resume_brief_requested)
    ):
        prior = db.scalar(
            select(ConversationMessage.context_data)
            .where(ConversationMessage.conversation_id == request.conversation_id, ConversationMessage.role == "assistant")
            .order_by(ConversationMessage.sequence.desc())
            .limit(1)
        ) or {}
        previous_lookup_failed = bool(prior.get("candidateNotFound"))
        previous_state_ambiguous = bool(prior.get("candidateAmbiguous"))
        previous_ids = list(dict.fromkeys(
            ([prior.get("candidateResumeId")] if prior.get("candidateResumeId") else [])
            + list(prior.get("candidateResumeIds") or [])
        ))
        if not previous_lookup_failed and not previous_state_ambiguous and len(previous_ids) == 1:
            request.candidate_resume_id = str(previous_ids[0])
        elif len(previous_ids) > 1:
            previous_state_ambiguous = True
    candidate_not_found = False
    candidate_ambiguous = False
    candidate_not_searchable = False
    candidate_scope = request.candidate_resume_id
    expected_candidate_id = None
    expected_tenant_id = None
    candidate_rows = db.execute(
        select(
            Resume.id, Resume.candidate_id, Resume.tenant_id, Resume.original_filename,
            Resume.candidate_name, Resume.name_normalized, Resume.name_tokens,
            Resume.name_aliases, Resume.status, Resume.searchable,
        ).where(Resume.tenant_id.is_(None))
    ).all()
    if candidate_reference:
        candidate_matches = [row for row in candidate_rows if row.id == candidate_reference or row.candidate_id == candidate_reference]
        if not candidate_matches:
            candidate_not_found = True
    elif is_multi_candidate_search(request.query):
        # Broad project/field questions search resume evidence across candidates;
        # words from a project title must never be mistaken for a person name.
        candidate_matches = []
    else:
        candidate_matches = candidate_name_matches_query(candidate_name or request.query, candidate_rows)
        if not candidate_matches and candidate_name:
            candidate_matches = fuzzy_candidate_matches(db, candidate_name)

    selected = None
    if candidate_scope:
        selected = db.scalar(select(Resume).where(Resume.id == candidate_scope, Resume.tenant_id.is_(None)))
        explicit_name = requested_candidate_name(request.query)
        explicit_matches = candidate_name_matches_query(explicit_name, candidate_rows) if explicit_name else []
        # The query itself may name a different person and also contain a pronoun
        # (for example, “Leming Zhang, show his resume”). Resolve that name against
        # indexed identities before allowing conversation memory to keep an old ID.
        if not explicit_name and candidate_matches:
            named_alternatives = [row for row in candidate_matches if selected is None or row.id != selected.id]
            if named_alternatives:
                candidate_scope = None
                expected_candidate_id = None
                expected_tenant_id = None
                selected = None
                if len(named_alternatives) == 1:
                    explicit_matches = named_alternatives
                    explicit_name = (
                        named_alternatives[0].candidate_name
                        or candidate_filename_name(named_alternatives[0].original_filename)
                    )
                else:
                    candidate_ambiguous = True
                    candidate_matches = named_alternatives
        if candidate_ambiguous:
            pass
        elif explicit_name and (selected is None or not any(row.id == selected.id for row in explicit_matches)):
            # An explicit name in the current message is a new target, even if
            # chat memory supplied a stale or no-longer-valid resume ID.
            candidate_scope = None
            selected = None
            expected_candidate_id = None
            expected_tenant_id = None
            candidate_not_found = False
            candidate_not_searchable = False
            if len(explicit_matches) == 1:
                matched = explicit_matches[0]
                selected = db.scalar(
                    select(Resume).where(Resume.id == matched.id, Resume.tenant_id.is_(None))
                )
                if selected is None:
                    candidate_not_found = True
                else:
                    candidate_scope = selected.id
            elif len(explicit_matches) > 1:
                candidate_ambiguous = True
                candidate_matches = explicit_matches
                candidate_name = explicit_name
            else:
                candidate_not_found = True
                candidate_name = explicit_name
        elif selected is None:
            candidate_not_found = True
            candidate_scope = None

        if selected is not None and candidate_scope:
            candidate_name = selected.candidate_name or candidate_filename_name(selected.original_filename)
            expected_candidate_id = selected.candidate_id
            expected_tenant_id = selected.tenant_id
            if selected.status != "indexed" or not selected.searchable:
                candidate_not_searchable = True
    elif len(candidate_matches) == 1:
        matched_candidate = candidate_matches[0]
        candidate_scope = matched_candidate.id
        candidate_name = matched_candidate.candidate_name or candidate_filename_name(matched_candidate.original_filename)
        expected_candidate_id = matched_candidate.candidate_id
        expected_tenant_id = matched_candidate.tenant_id
        if matched_candidate.status != "indexed" or not matched_candidate.searchable:
            candidate_not_searchable = True
    elif len(candidate_matches) > 1:
        candidate_ambiguous = True
    elif candidate_name:
        candidate_not_found = True

    candidate_specific = bool(
        (requested_field and not is_multi_candidate_search(request.query))
        or is_candidate_followup(request.query)
        or resume_brief_requested
        or requests_linkedin_profile(request.query)
    )
    needs_candidate_clarification = bool(
        candidate_specific and not candidate_scope and not candidate_not_found and not candidate_ambiguous
        or (candidate_specific and (previous_lookup_failed or previous_state_ambiguous))
    )
    search_query = (
        f"{requested_field[1]} {request.query.strip()}" if requested_field else request.query.strip()
    )
    try:
        if candidate_not_found or candidate_ambiguous or candidate_not_searchable or needs_candidate_clarification:
            hits = []
        elif requested_field and candidate_scope:
            # Candidate-specific field questions must use only that resume's
            # extracted text. Avoid a global vector lookup that can mix profiles.
            hits = []
        elif (
            requested_field and requested_field[0] == "skills"
            and is_multi_candidate_search(request.query)
            and multi_candidate_skill_focus(request.query)
        ):
            # The exact cross-candidate skill lookup below scans indexed resumes
            # directly, so it must not depend on vector-search ranking/recall.
            hits = []
        else:
            hits = search_chunks(
                search_query,
                limit=max(request.limit, 20) if requested_field else request.limit,
                resume_id=candidate_scope,
                candidate_id=expected_candidate_id,
                tenant_id=expected_tenant_id,
            )
    except Exception as exc:
        logger.exception("Resume search failed")
        raise HTTPException(
            status_code=503,
            detail="Resume search is not ready. Check the Gemini API key, BGE-M3 model, and Qdrant storage.",
        ) from exc

    logger.debug(
        "Candidate retrieval IDs: intended_resume_id=%s retrieved_resume_ids=%s",
        candidate_scope,
        sorted({str(hit.get("resume_id")) for hit in hits if hit.get("resume_id")}),
    )
    resume_ids = {hit["resume_id"] for hit in hits if hit["resume_id"]}
    indexed_ids = set(
        db.scalars(select(Resume.id).where(Resume.id.in_(resume_ids), Resume.status == "indexed", Resume.searchable.is_(True), Resume.tenant_id.is_(None)))
    ) if resume_ids else set()
    results = [
        {**hit, "text": redact_contact_details(str(hit.get("text") or ""))}
        for hit in hits if hit["resume_id"] in indexed_ids
    ]
    candidate_guard_failed = False
    if candidate_scope:
        mismatches = sorted({str(hit.get("resume_id") or "unknown") for hit in results
                             if str(hit.get("resume_id")) != str(candidate_scope)
                             or (expected_candidate_id and hit.get("candidate_id") != expected_candidate_id)
                             or hit.get("tenant_id") != expected_tenant_id})
        if mismatches:
            logger.error(
                "Candidate identity guard blocked results: intended_resume_id=%s mismatched_resume_ids=%s",
                candidate_scope, mismatches,
            )
            results = []
            candidate_guard_failed = True
        else:
            results = [hit for hit in results if str(hit.get("resume_id")) == str(candidate_scope)]
    logger.debug(
        "Candidate context IDs: intended_resume_id=%s context_resume_ids=%s",
        candidate_scope,
        sorted({str(hit.get("resume_id")) for hit in results if hit.get("resume_id")}),
    )
    candidate_name_by_id = {}
    for row in candidate_rows:
        candidate_name_by_id[row.id] = candidate_display_name(row.candidate_name, row.original_filename)
    resume_text_by_id = {}
    if requested_field and resume_ids:
        resume_text_by_id = dict(db.execute(
            select(Resume.id, Resume.extracted_text)
            .where(Resume.id.in_(resume_ids), Resume.status == "indexed", Resume.searchable.is_(True), Resume.tenant_id.is_(None))
        ).all())
    if requested_field:
        field_label, _, evidence_pattern = requested_field
        field_results = []
        if candidate_guard_failed:
            field_results = []
        elif candidate_scope and not candidate_not_found and not candidate_ambiguous:
            scoped_resume = db.scalar(
                select(Resume).where(Resume.id == candidate_scope, Resume.status == "indexed", Resume.searchable.is_(True), Resume.tenant_id.is_(None))
            )
            if scoped_resume is not None:
                source_text = scoped_resume.extracted_text or ""
                resume_text_by_id[str(scoped_resume.id)] = source_text
                stored_excerpt = (scoped_resume.extracted_fields or {}).get(field_label)
                # The structured extractor can retain only one category (for example,
                # "Languages") from a multi-category skills section. For skills,
                # rebuild the complete answer from this candidate's full resume text.
                source_excerpt = (
                    all_company_evidence(db, scoped_resume.id, source_text)
                    if field_label == "previous companies" else
                    structured_project_evidence(db, scoped_resume.id, source_text)
                    if field_label == "projects" else ""
                )
                if field_label == "skills":
                    parsed_skills = field_evidence(source_text, evidence_pattern, field_label)
                    stored_skills = structured_skill_evidence(db, scoped_resume.id, source_text)
                    source_excerpt = parsed_skills or clean_skill_evidence(stored_skills)
                else:
                    source_excerpt = source_excerpt or field_evidence(source_text, evidence_pattern, field_label)
                strict_sections = {
                    "experience", "skills", "tools", "projects", "education and qualifications",
                    "certifications", "previous companies", "job titles",
                }
                excerpt = source_excerpt or (stored_excerpt if field_label not in strict_sections else "")
                label = candidate_name_by_id.get(candidate_scope) or candidate_filename_name(scoped_resume.original_filename)
                if excerpt:
                    evidence_text = excerpt
                    evidence_kind = field_label
                elif source_text.strip() and field_label not in {
                    "experience", "skills", "tools", "projects", "education and qualifications",
                    "certifications", "previous companies", "job titles",
                }:
                    # For other fields allow a grounded full-resume fallback. Skills
                    # require explicit evidence; a role title is not a skill list.
                    evidence_text = f"Full resume text for requested field ({field_label}):\n{source_text[:12000]}"
                    evidence_kind = "full_resume_fallback"
                else:
                    evidence_text = ""
                    evidence_kind = field_label
                if evidence_text:
                    field_results.append({
                        "resume_id": scoped_resume.id,
                        "filename": scoped_resume.original_filename,
                        "text": redact_contact_details(f"[Candidate: {label}] {evidence_text}"),
                        "field": evidence_kind,
                        "score": 1.0,
                        "chunk_index": 0,
                    })
        elif (
            field_label == "skills"
            and is_multi_candidate_search(request.query)
            and multi_candidate_skill_focus(request.query)
        ):
            # A question such as “which candidate has database skills?” is a
            # directory query, not a request to print whichever full skill
            # lists happened to be nearest in vector space. Scan every indexed
            # resume and return only the requested skill evidence.
            focus = multi_candidate_skill_focus(request.query) or ""
            indexed_resumes = db.scalars(
                select(Resume).where(
                    Resume.tenant_id.is_(None),
                    Resume.status == "indexed",
                    Resume.searchable.is_(True),
                )
            ).all()
            for resume in indexed_resumes:
                source_text = resume.extracted_text or ""
                parsed_skills = field_evidence(source_text, evidence_pattern, field_label)
                stored_skills = structured_skill_evidence(db, str(resume.id), source_text)
                all_skills = parsed_skills or clean_skill_evidence(stored_skills)
                relevant_skills = focused_skill_evidence(all_skills, focus)
                if not relevant_skills:
                    continue
                label = candidate_display_name(resume.candidate_name, resume.original_filename)
                field_results.append({
                    "resume_id": resume.id,
                    "filename": resume.original_filename,
                    "text": redact_contact_details(f"[Candidate: {label}] {relevant_skills}"),
                    "field": "focused_skills",
                    "score": 1.0,
                    "chunk_index": 0,
                })
        else:
            for hit in results:
                full_resume_text = resume_text_by_id.get(str(hit.get("resume_id")), "")
                source_text = full_resume_text or str(hit.get("text") or "")
                resume_key = str(hit.get("resume_id") or "")
                excerpt = (
                    all_company_evidence(db, resume_key, source_text)
                    if field_label == "previous companies" else
                    structured_project_evidence(db, resume_key, source_text)
                    if field_label == "projects" else ""
                )
                if field_label == "skills":
                    parsed_skills = field_evidence(source_text, evidence_pattern, field_label)
                    stored_skills = structured_skill_evidence(db, resume_key, source_text)
                    excerpt = parsed_skills or clean_skill_evidence(stored_skills)
                else:
                    excerpt = excerpt or field_evidence(source_text, evidence_pattern, field_label)
                label = candidate_name_by_id.get(resume_key) or candidate_filename_name(str(hit.get("filename") or "resume"))
                if excerpt:
                    evidence_text = excerpt
                    evidence_kind = field_label
                elif source_text.strip() and field_label not in {
                    "experience", "skills", "projects", "education and qualifications",
                    "certifications", "previous companies", "job titles",
                }:
                    evidence_text = f"Full resume text for requested field ({field_label}):\n{source_text[:12000]}"
                    evidence_kind = "full_resume_fallback"
                else:
                    continue
                field_results.append({**hit, "text": redact_contact_details(f"[Candidate: {label}] {evidence_text}"), "field": evidence_kind})
        unique_results: list[dict[str, object]] = []
        seen_evidence: list[str] = []
        for hit in field_results:
            evidence_key = normalize_for_match(str(hit.get("text") or ""))
            if len(evidence_key) < 30 or any(
                evidence_key in previous or previous in evidence_key
                for previous in seen_evidence
            ):
                continue
            unique_results.append(hit)
            seen_evidence.append(evidence_key)
        results = unique_results
    single_candidate = requests_single_candidate(request.query)
    if (single_candidate or candidate_name) and results:
        ids = {str(hit.get("resume_id")) for hit in results if hit.get("resume_id")}
        if candidate_scope:
            results = [hit for hit in results if str(hit.get("resume_id")) == str(candidate_scope)]
        elif len(ids) > 1:
            candidate_ambiguous = True
            results = []
    answer_error = None
    if candidate_guard_failed:
        answer = "I could not safely verify that all retrieved evidence belongs to the requested candidate. Please retry with the candidate’s full name."
    elif results and requested_field and requested_field[0] == "experience" and asks_experience_duration(request.query):
        duration_answers = []
        seen_candidates: set[str] = set()
        for hit in results:
            resume_key = str(hit.get("resume_id") or "")
            if resume_key in seen_candidates:
                continue
            seen_candidates.add(resume_key)
            resume_text = str(resume_text_by_id.get(resume_key) or "")
            duration = experience_duration_evidence(resume_text)
            label = candidate_name_by_id.get(resume_key) or "The candidate"
            if duration:
                duration_answers.append(f"{label}: {duration}")
            else:
                duration_answers.append(
                    f"The resume does not provide enough reliable employment date ranges to calculate {label}’s total experience."
                )
        answer = " ".join(duration_answers) or "The resume does not provide enough reliable employment date ranges to calculate total experience."
    elif results and requested_field and requested_field[0] == "previous companies":
        company_answers = []
        seen_candidates: set[str] = set()
        for hit in results:
            resume_key = str(hit.get("resume_id") or "")
            if resume_key in seen_candidates:
                continue
            seen_candidates.add(resume_key)
            evidence = str(hit.get("text") or "").split("] ", 1)[-1]
            entries = []
            seen_companies: set[str] = set()
            for raw_entry in evidence.split(" · "):
                entry = raw_entry.strip(" •-–—:;,. ")
                company = entry.split(" — ", 1)[0].strip()
                key = normalize_for_match(company)
                if company and key and key not in seen_companies:
                    seen_companies.add(key)
                    entries.append((company, entry))
            label = candidate_name_by_id.get(resume_key) or "The candidate"
            if not entries:
                company_answers.append(f"I could not identify reliable employer entries in {label}’s resume.")
                continue
            names = "; ".join(company for company, _ in entries)
            if asks_company_count(request.query):
                answer_text = f"{label}’s resume lists {len(entries)} work-history employer/affiliation entries: {names}."
            else:
                answer_text = f"Employer and affiliation entries listed in {label}’s resume: {names}."
            if any(company.casefold().startswith("partner organizations") for company, _ in entries):
                answer_text += " The current role describes multiple partner organizations, not one single employer."
            company_answers.append(answer_text)
        answer = " ".join(company_answers) or "The retrieved resume context does not contain reliable employer information."
    elif (
        results and requested_field and requested_field[0] == "skills"
        and is_multi_candidate_search(request.query)
        and multi_candidate_skill_focus(request.query)
    ):
        focus = multi_candidate_skill_focus(request.query) or "requested skill"
        matching_candidates = []
        for hit in results:
            resume_key = str(hit.get("resume_id") or "")
            name = candidate_name_by_id.get(resume_key) or candidate_filename_name(str(hit.get("filename") or "resume"))
            evidence = str(hit.get("text") or "").split("] ", 1)[-1]
            matching_candidates.append(f"{name} ({evidence})")
        answer = (
            f"Candidates whose resumes mention {focus} skills: " + "; ".join(matching_candidates) + "."
            if matching_candidates else
            f"I could not find indexed resumes with explicit evidence of {focus} skills."
        )
    elif (
        results and requested_field and requested_field[0] in {"certifications", "skills", "tools"}
        and all(hit.get("field") != "full_resume_fallback" for hit in results)
    ):
        # Preserve complete extracted skill and credential lists; generative summaries can omit entries.
        credential_answers = []
        seen_candidates: set[str] = set()
        for hit in results:
            resume_key = str(hit.get("resume_id") or "")
            if resume_key in seen_candidates:
                continue
            seen_candidates.add(resume_key)
            evidence = str(hit.get("text") or "").split("] ", 1)[-1]
            if requested_field[0] == "skills":
                evidence = clean_skill_evidence(evidence)
                separator = r"\s*\|\s*"
            else:
                separator = r"\s*·\s*"
            items = [item.strip() for item in re.split(separator, evidence) if item.strip()]
            if not items:
                continue
            name = candidate_name_by_id.get(resume_key) or "The candidate"
            if requested_field[0] == "certifications":
                item_list = "; ".join(items)
                item_count = len(items)
                credential_answers.append(
                    f"{name}'s resume lists {item_count} credential"
                    f"{'s' if item_count != 1 else ''}: {item_list}."
                )
            elif requested_field[0] == "tools":
                credential_answers.append(f"Tools and platforms explicitly mentioned in {name}'s resume: {'; '.join(items)}.")
            else:
                credential_answers.append(f"{name}'s resume lists these skills: {'; '.join(items)}.")
        answer = " ".join(credential_answers) or "The retrieved resume context does not contain enough information to answer that question."
    elif results:
        try:
            multi_candidate_answer = bool(
                not candidate_scope and not candidate_name
                and (is_multi_candidate_search(request.query) or requested_field)
            )
            answer = generate_grounded_answer(
                request.query.strip(), results, multi_candidate=multi_candidate_answer
            )
        except GeminiChatError as exc:
            logger.warning("Gemini answer generation failed: %s", exc)
            answer = "I found resume evidence, but Gemini could not generate a reply. Check the Gemini API configuration and try again."
            answer_error = "Gemini answer generation failed."
    elif candidate_not_found:
        answer = (
            f"I could not find an indexed resume matching “{candidate_name or request.query}”. "
            "Check the candidate’s name or upload and index the correct resume."
        )
        suggestions = candidate_name_suggestions(candidate_name or request.query, candidate_rows)
        if suggestions:
            answer += " Possible candidates to confirm: " + "; ".join(suggestions) + "."
    elif candidate_not_searchable:
        status_text = selected.status if selected is not None else "pending"
        answer = f"This resume is uploaded but not searchable yet (status: {status_text}). Please retry processing after the worker is available."
    elif candidate_ambiguous:
        options = []
        for resume in candidate_matches:
            label = resume.candidate_name or candidate_filename_name(resume.original_filename) or "Candidate"
            options.append(f"{label} ({resume.original_filename})")
        option_text = "; ".join(dict.fromkeys(options))
        answer = "More than one indexed resume matches. Please include the candidate’s full name."
        if option_text:
            answer += f" Possible matches: {option_text}."
    elif needs_candidate_clarification:
        answer = "Which candidate do you mean? Please provide the candidate’s name or choose one from the candidate directory."
    elif requested_field and candidate_scope and not candidate_not_found:
        logger.warning(
            "Candidate field unavailable; re-extraction may be needed resume_id=%s",
            candidate_scope,
        )
        if requested_field and requested_field[0] == "skills":
            answer = "I could not identify a reliable skills list in this resume. Review the resume’s skills section; job titles and section headings are not skills."
        elif requested_field and requested_field[0] == "experience":
            answer = "I could not find a clearly identified work history or dated job entry in this resume. Skills and project descriptions alone do not confirm employment experience."
        else:
            answer = "I could not find reliable evidence for that section in this resume. Please check the original resume or its extraction status."

    else:
        answer = "The retrieved indexed resume context does not contain enough information to answer that question."

    # Do not let a generated answer turn a template profile URL into a claimed
    # candidate link, even if the placeholder appears in a retrieved passage.
    if re.search(r"\b(?:linkedin|linked\s*in|linkdin)\b", request.query, re.I) and any(
        is_linkedin_placeholder(url) for url in LINKEDIN_URL_PATTERN.findall(answer or "")
    ):
        answer = "The resume contains a LinkedIn placeholder, not a candidate-specific profile URL. No verified LinkedIn profile link was found."

    resume_brief = None
    if resume_brief_requested and candidate_scope and not candidate_not_found and not candidate_ambiguous:
        brief_resume = db.scalar(select(Resume).where(
            Resume.id == candidate_scope, Resume.status == "indexed",
            Resume.searchable.is_(True), Resume.tenant_id.is_(None),
        ))
        if brief_resume is not None:
            resume_brief = build_resume_brief(db, brief_resume)
        if resume_brief is not None:
            answer = (
                f"Here is {resume_brief['candidate_name']}’s resume brief, based on the extracted resume details. "
                "Fields with no extracted value are marked ‘Not stated’; review low-confidence information and flagged extraction issues."
            )

    github_links: list[dict[str, str]] = []
    linkedin_links: list[dict[str, str]] = []
    result_resume_ids = {str(hit.get("resume_id")) for hit in results if hit.get("resume_id")}
    # Candidate-specific questions can resolve a resume even when semantic
    # retrieval returns no chunks (for example, a request for a profile link).
    if candidate_scope and not candidate_not_found and not candidate_ambiguous:
        result_resume_ids.add(str(candidate_scope))
    if result_resume_ids:
        resume_rows = db.execute(
            select(Resume.id, Resume.candidate_name, Resume.original_filename,
                   Resume.extracted_text, Resume.storage_key)
            .where(
                Resume.id.in_(result_resume_ids), Resume.status == "indexed",
                Resume.searchable.is_(True), Resume.tenant_id.is_(None),
            )
        ).all()
        upload_dir = get_settings().resolved_upload_dir.resolve()
        for resume_row in resume_rows:
            candidate_label = candidate_display_name(resume_row.candidate_name, resume_row.original_filename)
            urls = {
                "github": extract_github_links(resume_row.extracted_text or ""),
                "linkedin": extract_linkedin_links(resume_row.extracted_text or ""),
            }
            pdf_path = (upload_dir / resume_row.storage_key).resolve()
            if upload_dir in pdf_path.parents and pdf_path.is_file():
                embedded_urls = extract_pdf_links(pdf_path)
                for platform in urls:
                    urls[platform].extend(embedded_urls[platform])
            github_links.extend(
                {"resume_id": resume_row.id, "candidate_name": candidate_label, "url": url}
                for url in dict.fromkeys(urls["github"])
            )
            linkedin_links.extend(
                {"resume_id": resume_row.id, "candidate_name": candidate_label, "url": url}
                for url in dict.fromkeys(urls["linkedin"])
            )

    if requests_linkedin_profile(request.query) and candidate_scope and not candidate_not_found and not candidate_ambiguous:
        verified_links = [item for item in linkedin_links if str(item.get("resume_id")) == str(candidate_scope)]
        if verified_links:
            label = candidate_name_by_id.get(candidate_scope) or "The candidate"
            answer = f"I found {label}’s LinkedIn profile in the resume."
        else:
            label = candidate_name_by_id.get(candidate_scope) or "the candidate"
            answer = f"I could not find a verified LinkedIn profile link in {label}’s resume."

    return {
        "query": request.query.strip(),
        "answer": answer,
        "answer_error": answer_error,
        "count": len(results),
        "candidate_count": len({hit["resume_id"] for hit in results}),
        "single_candidate": single_candidate or bool(candidate_name),
        "candidate_not_found": candidate_not_found,
        "candidate_ambiguous": candidate_ambiguous,
        "candidate_not_searchable": candidate_not_searchable,
        "needs_candidate_clarification": needs_candidate_clarification,
        "resume_brief_requested": resume_brief_requested,
        "requested_candidate": candidate_name,
        "requested_field": requested_field[0] if requested_field else None,
        "candidate_resume_id": candidate_scope,
        "candidate_resume_filename": next(
            (row.original_filename for row in candidate_rows if row.id == candidate_scope), None
        ),
        "results": results,
        "github_links": github_links,
        "linkedin_links": linkedin_links,
        "resume_brief": resume_brief,
    }
