from __future__ import annotations

import re
from uuid import uuid4

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.database import get_db
from app.models import Candidate, CandidateExperience, CandidateSkill, JobMatchShortlist, Resume
from app.candidate_name import candidate_filename_name, redact_contact_details

router = APIRouter(prefix="/api/job-matches", tags=["job description matching"])

STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "candidate", "candidates",
    "company", "demonstrated", "develop", "developing", "do", "for", "from", "have", "in",
    "including", "is", "job", "knowledge", "must", "of", "on", "or", "our", "preferred",
    "proficient", "provide", "required", "role", "should", "skills", "strong", "the", "their",
    "this", "to", "using", "with", "work", "years", "year", "experience", "ability", "good",
    "excellent", "plus", "nice", "bonus", "desired", "desirable", "responsibilities", "responsibility",
    "minimum", "working", "proficiency", "proficient", "seeking", "looking", "candidate",
}
PREFERRED = re.compile(r"\b(?:preferred|preferably|nice.to.have|desirable|bonus|a plus|optional)\b", re.I)

# Evidence-backed spelling and naming variants for common HR skill criteria.
SKILL_TERM_GROUPS = (
    ("write", "writing", "writer", "writers", "wrote", "written"),
    ("manage", "management", "manager", "managers", "managed", "managing"),
    ("develop", "development", "developer", "developers", "developed", "developing"),
    ("design", "designer", "designers", "designed", "designing"),
    ("analyze", "analyse", "analysis", "analyst", "analytics", "analyzed", "analysed"),
    ("test", "testing", "tester", "testers", "tested"),
    ("communicate", "communication", "communicator", "communicating"),
    ("automate", "automation", "automated", "automating"),
    ("translate", "translation", "translator", "translating"),
    ("plan", "planning", "planner", "planned"),
)
SKILL_TERM_ALIASES = {
    term: group for group in SKILL_TERM_GROUPS for term in group
}
SKILL_PHRASE_GROUPS = (
    ("javascript", "js", "ecmascript"),
    ("typescript", "ts"),
    ("node.js", "nodejs", "node js"),
    ("react", "react.js", "reactjs", "react js"),
    ("vue.js", "vuejs", "vue js"),
    ("postgresql", "postgres", "postgres sql"),
    ("amazon web services", "aws"),
    ("google cloud platform", "gcp"),
    ("search engine optimization", "search engine optimisation", "seo"),
    ("search engine marketing", "sem"),
    ("artificial intelligence", "ai"),
    ("machine learning", "ml"),
    ("natural language processing", "nlp"),
    ("rest api", "restful api"),
    ("continuous integration", "ci"),
    ("continuous integration continuous delivery", "continuous integration continuous deployment", "ci cd", "cicd"),
    ("microsoft excel", "ms excel"),
    ("power bi", "powerbi"),
)

def _phrase_key(value: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", value.casefold()))

SKILL_PHRASE_ALIASES = {
    _phrase_key(alias): group for group in SKILL_PHRASE_GROUPS for alias in group
}


class JobMatchRequest(BaseModel):
    job_title: str = Field(default="Untitled role", min_length=1, max_length=255)
    job_description: str = Field(min_length=30, max_length=20000)


class SaveShortlistRequest(BaseModel):
    shortlist_id: str = Field(min_length=1, max_length=36)
    job_title: str = Field(min_length=1, max_length=255)
    job_description: str = Field(min_length=30, max_length=20000)
    resume_id: str = Field(min_length=1, max_length=36)


def _clean_clause(value: str) -> str:
    value = re.sub(r"^\s*(?:[-*•▪◦]|\d+[.)])\s*", "", value)
    value = re.sub(r"^(?:requirements?|required|qualifications?|must.haves?|nice.to.haves?|preferred)\s*:\s*", "", value, flags=re.I)
    return " ".join(value.split()).strip(" .;,:-–—")


def parse_requirements(description: str) -> list[dict[str, str]]:
    clauses: list[tuple[str, str]] = []
    section_importance: str | None = None
    requirement_heading = re.compile(
        r"^(?:key\s+)?(?:job\s+)?(?:requirements?|required|preferred|qualifications?|must[- ]haves?|"
        r"required\s+skills?|preferred\s+qualifications?|nice[- ]to[- ]haves?|"
        r"(?:technical\s+)?skills?|(?:(?:professional|work)\s+)?experience|education|"
        r"responsibilities|key\s+responsibilities|what\s+you(?:'ll|\s+will)\s+do)\s*:?$",
        re.I,
    )
    excluded_labels = {
        "job title", "position", "company", "company name", "location", "employment type",
        "work type", "job summary", "job description", "department", "salary", "compensation",
        "about the company", "about us", "benefits",
    }
    requirement_cue = re.compile(
        r"\b(?:must|required|requirement|should\s+have|need(?:s)?\s+to|"
        r"proficient\s+in|experience\s+(?:with|in)|knowledge\s+of|"
        r"familiar\s+with|ability\s+to|preferred|qualification|"
        r"ideal\s+candidate|successful\s+candidate)\b|"
        r"\b\d+(?:\.\d+)?\s*(?:-|–|—|to)\s*\d+(?:\.\d+)?\s*(?:years?|yrs?)\b",
        re.I,
    )
    metadata_heading = re.compile(
        r"^(?:job|role|position)\s+(?:details?|information)|"
        r"(?:job\s+title|company(?:\s+name)?|location|city|state|country|"
        r"employment\s+type|work\s+type|workplace|department|salary|compensation)\s*:?$",
        re.I,
    )
    for line in description.splitlines():
        line = re.sub(r"[*_#\x60]+", "", line).strip()
        line = re.sub(r"^\s*(?:[-•▪◦]|\d+[.)])\s*", "", line).strip()
        if not line:
            continue
        heading = line.rstrip(":").strip()
        if requirement_heading.fullmatch(heading):
            section_importance = "preferred" if re.search(r"preferred|nice", heading, re.I) else "required"
            continue
        if metadata_heading.fullmatch(heading):
            section_importance = None
            continue
        label_match = re.match(r"^([\w\s/-]+?)\s*:\s*(.*)$", line)
        if label_match and label_match.group(1).strip().casefold() in excluded_labels:
            section_importance = None
            continue
        if re.fullmatch(
            r"(?:job\s+)?(?:summary|description|overview|about\s+the\s+role|"
            r"key\s+responsibilities|responsibilities|what\s+you(?:'ll|\s+will)\s+do)\s*:?",
            heading, re.I,
        ):
            section_importance = "required" if re.search(r"responsibilit|what\s+you", heading, re.I) else None
            continue
        if re.search(r"\[[^\]]*(?:company|location|salary|insert|placeholder)[^\]]*\]", line, re.I):
            continue
        if re.match(r"^(?:we are looking for|we're looking for|join our|about the company)\b", line, re.I):
            continue
        if section_importance is None and not requirement_cue.search(line):
            continue
        if section_importance is None and requirement_cue.search(line):
            section_importance = "required"
        line = re.sub(
            r"^(?:the\s+)?(?:ideal|successful)\s+candidate\s+(?:should|must|will\s+need\s+to)\s+(?:have\s+|possess\s+)?",
            "",
            line,
            flags=re.I,
        )
        line = re.sub(r"^(?:requirements?|required|qualifications?|must[- ]haves?|preferred)\s*:\s*", "", line, flags=re.I)
        segments = re.split(r"(?<=[.!?;])\s+|;\s*", line)
        for segment in segments:
            if len(re.findall(r"[A-Za-z0-9+#.]+", segment)) > 18 and not requirement_cue.search(segment):
                continue
            importance = "preferred" if PREFERRED.search(segment) or re.match(r"\s*(?:preferred|nice.to.have)\b", segment, re.I) else "required"
            clause = _clean_clause(segment)
            clause = re.sub(r"^(?:and|or|a|an|the)\s+", "", clause, flags=re.I)
            clause_tokens = re.findall(r"[A-Za-z0-9+#.]+", clause)
            if len(clause_tokens) < 2:
                single_skill = (
                    section_importance is not None
                    and len(clause_tokens) == 1
                    and clause_tokens[0].casefold() not in STOP_WORDS
                    and bool(re.fullmatch(r"[A-Za-z][A-Za-z0-9+#./-]*", clause_tokens[0]))
                )
                if not single_skill:
                    continue
            # Split short, list-like lines into independent criteria so HR sees
            # which specific items matched or were missing.
            if len(clause) <= 180 and ("," in clause or re.search(r"\b(?:and|or)\b", clause, re.I)):
                pieces = re.split(r"\s*,\s*|\s+and\s+|\s+or\s+", clause, flags=re.I)
                clean_pieces = [_clean_clause(piece) for piece in pieces]
                if len(clean_pieces) > 1 and all(len(piece) >= 2 for piece in clean_pieces):
                    clauses.extend((piece, importance) for piece in clean_pieces)
                    continue
            clauses.append((clause, importance if importance == "preferred" else (section_importance or "required")))

    result: list[dict[str, str]] = []
    seen: set[str] = set()
    for clause, importance in clauses:
        key = re.sub(r"[^a-z0-9+#]+", "", clause.casefold())
        if not key or key in seen:
            continue
        seen.add(key)
        result.append({"text": clause, "importance": importance})
        if len(result) >= 40:
            break
    return result


def _terms(value: str) -> list[str]:
    terms = []
    for token in re.findall(r"[A-Za-z][A-Za-z0-9+#.-]*|\d+(?:\.\d+)?", value.casefold()):
        token = token.strip(".-")
        if (len(token) > 1 or token in {"c", "r"}) and token not in STOP_WORDS and token not in terms:
            terms.append(token)
    return terms


EXPERIENCE_RANGE_PATTERN = re.compile(
    r"^\s*(?P<minimum>\d+(?:\.\d+)?)\s*(?:-|–|—|to)\s*"
    r"(?P<maximum>\d+(?:\.\d+)?)\s*(?:years?|yrs?)\s*$",
    re.I,
)


def _experience_months(value: str | None) -> int | None:
    if not value or value.casefold().strip() == "not stated in resume":
        return None
    total_months = re.search(r"\(\s*(?:about\s*)?(\d+)\s*months?\s*\)", value, re.I)
    if total_months:
        return int(total_months.group(1))
    years = re.search(r"(\d+(?:\.\d+)?)\s*years?\b", value, re.I)
    months = re.search(r"(\d+)\s*months?\b", value, re.I)
    if years:
        years_value = float(years.group(1))
        if months and years_value.is_integer():
            return int(years_value * 12 + int(months.group(1)))
        return round(years_value * 12)
    return int(months.group(1)) if months else None


def _term_forms(term: str) -> set[str]:
    forms = set(SKILL_TERM_ALIASES.get(term, (term,)))
    forms.add(term)
    if len(term) >= 2 and not any(char in term for char in "+#"):
        if term.endswith("ies") and len(term) > 4:
            forms.add(term[:-3] + "y")
        elif term.endswith("s") and not term.endswith(("ss", "us", "is")):
            forms.add(term[:-1])
        else:
            forms.add(term + "s")
    return forms


def _text_has_phrase(text: str, phrase: str) -> bool:
    pieces = re.findall(r"[a-z0-9]+|[+#]+", phrase.casefold())
    if not pieces:
        return False
    separator = r"[\s./_+-]*"
    pattern = r"(?<![a-z0-9])" + separator.join(re.escape(piece) for piece in pieces) + r"(?![a-z0-9])"
    return bool(re.search(pattern, text, re.I))


def _matching_phrase_aliases(text: str, criterion: str) -> list[str]:
    group = SKILL_PHRASE_ALIASES.get(_phrase_key(criterion))
    if not group:
        return []
    criterion_key = _phrase_key(criterion)
    return [alias for alias in group if _phrase_key(alias) != criterion_key and _text_has_phrase(text, alias)]


def _text_has_term(text: str, term: str) -> bool:
    forms = _term_forms(term)
    for group in SKILL_PHRASE_GROUPS:
        if any(_phrase_key(term) == _phrase_key(alias) for alias in group):
            forms.update(group)
    for form in forms:
        if _text_has_phrase(text, form):
            return True
    return False


def _evidence_excerpt(text: str, matched_terms: list[str], matched_phrases: list[str] | None = None) -> str:
    if not matched_terms:
        return ""
    sentences = [" ".join(part.split()) for part in re.split(r"(?<=[.!?;])\s+|\n+", text) if part.strip()]
    best = max(sentences, key=lambda sentence: sum(_text_has_term(sentence.casefold(), term) for term in matched_terms) + sum(_text_has_phrase(sentence.casefold(), phrase) for phrase in (matched_phrases or [])), default="")
    if not best:
        return ""
    if len(best) > 320:
        best = best[:317].rsplit(" ", 1)[0] + "…"
    return redact_contact_details(best)


def _profile_snapshot(
    resume: Resume,
    candidate: Candidate | None = None,
    experience_rows: list[CandidateExperience] | None = None,
    skill_rows: list[CandidateSkill] | None = None,
) -> dict[str, str]:
    from app.search import experience_duration_evidence, job_title_evidence, previous_companies_evidence

    fields = resume.extracted_fields if isinstance(resume.extracted_fields, dict) else {}
    stored_candidate = candidate
    candidate_fields = fields.get("candidate") or fields.get("identity") or {}
    if not isinstance(candidate_fields, dict):
        candidate_fields = {}
    experience = fields.get("experience") or fields.get("Experience") or {}
    if not isinstance(experience, dict):
        experience = {}
    structured_entries = experience_rows or []
    extracted_entries = experience.get("items") or []
    if not isinstance(extracted_entries, list):
        extracted_entries = []

    def unique_values(key: str) -> list[str]:
        values: list[str] = []
        for entry in structured_entries:
            value = " ".join(str(getattr(entry, key, None) or "").split()).strip(" •-–—:;,. ")
            if value and value.casefold() not in {"not stated", "unknown", "n/a"}:
                if value.casefold() not in {item.casefold() for item in values}:
                    values.append(value)
        for entry in extracted_entries:
            if not isinstance(entry, dict):
                continue
            value = " ".join(str(entry.get(key) or "").split()).strip(" •-–—:;,. ")
            if value and value.casefold() not in {"not stated", "unknown", "n/a"}:
                if value.casefold() not in {item.casefold() for item in values}:
                    values.append(value)
        return values

    companies = unique_values("company_name")
    roles = unique_values("job_title")
    source_text = resume.extracted_text or ""
    parsed_history = previous_companies_evidence(source_text) if source_text else ""
    parsed_companies: list[str] = []
    for entry in parsed_history.split(" · "):
        company, separator, role = entry.partition(" — ")
        company = company.strip(" •-–—:;,. ")
        role = role.strip(" •-–—:;,. ")
        if company and company.casefold() not in {item.casefold() for item in parsed_companies}:
            parsed_companies.append(company)
        if separator and role and role.casefold() not in {item.casefold() for item in roles}:
            roles.append(role)
    if not companies:
        companies = parsed_companies
    if source_text:
        for role in job_title_evidence(source_text).split(" · "):
            role = role.strip(" •-–—:;,. ")
            if role and role.casefold() not in {item.casefold() for item in roles}:
                roles.append(role)
    location = (stored_candidate.location if stored_candidate else None) or candidate_fields.get("location") or next(
        (getattr(entry, "location", None) for entry in structured_entries if getattr(entry, "location", None)),
        None,
    ) or next(
        (entry.get("location") for entry in extracted_entries if isinstance(entry, dict) and entry.get("location")),
        None,
    )
    experience_value = (
        (stored_candidate.stated_total_experience if stored_candidate else None)
        or experience.get("stated_total_experience")
    )
    computed_years = (
        stored_candidate.total_experience_years if stored_candidate else None
    ) or experience.get("total_experience_years_computed")
    if not experience_value and computed_years is not None:
        experience_value = f"{computed_years} years (calculated from listed dates)"
    if not experience_value and source_text:
        experience_value = experience_duration_evidence(source_text) or None
    skill_evidence: list[str] = []
    for row in skill_rows or []:
        skill = " ".join(str(row.original_text or row.normalized_name or "").split()).strip(" •-–—:;,. ")
        evidence = " ".join(str(row.evidence_text or "").split()).strip(" •-–—:;,. ")
        if not skill or not evidence:
            continue
        entry = f"{skill} — {evidence}"
        if entry.casefold() not in {item.casefold() for item in skill_evidence}:
            skill_evidence.append(entry)
    return {
        "location": str(location or "Not stated in resume"),
        "companies": "; ".join(companies) if companies else "Not stated in resume",
        "roles": "; ".join(roles[:3]) if roles else "Not stated in resume",
        "experience": str(experience_value or "Not stated in resume"),
        "_skill_evidence": "\n".join(skill_evidence),
    }


def _profile_snapshots(db: Session, resumes: list[Resume]) -> dict[str, dict[str, str]]:
    if not resumes:
        return {}
    resume_ids = [resume.id for resume in resumes]
    candidate_rows = db.scalars(select(Candidate).where(
        Candidate.resume_id.in_(resume_ids),
        Candidate.tenant_id.is_(None),
    )).all()
    candidates = {row.resume_id: row for row in candidate_rows}
    candidate_ids = [row.id for row in candidate_rows]
    experience_by_candidate: dict[str, list[CandidateExperience]] = {}
    skills_by_candidate: dict[str, list[CandidateSkill]] = {}
    if candidate_ids:
        experience_rows = db.scalars(select(CandidateExperience).where(
            CandidateExperience.candidate_id.in_(candidate_ids),
            CandidateExperience.tenant_id.is_(None),
        )).all()
        for row in experience_rows:
            experience_by_candidate.setdefault(row.candidate_id, []).append(row)
        skill_rows = db.scalars(select(CandidateSkill).where(
            CandidateSkill.candidate_id.in_(candidate_ids),
            CandidateSkill.tenant_id.is_(None),
        )).all()
        for row in skill_rows:
            skills_by_candidate.setdefault(row.candidate_id, []).append(row)
    return {
        resume.id: _profile_snapshot(
            resume,
            candidates.get(resume.id),
            experience_by_candidate.get(candidates[resume.id].id, []) if resume.id in candidates else [],
            skills_by_candidate.get(candidates[resume.id].id, []) if resume.id in candidates else [],
        )
        for resume in resumes
    }


def score_resume(
    resume: Resume,
    requirements: list[dict[str, str]],
    profile: dict[str, str] | None = None,
) -> dict[str, object]:
    text = resume.extracted_text or ""
    profile = profile or _profile_snapshot(resume)
    evidence_text = "\n".join(part for part in (text, profile.get("_skill_evidence", "")) if part)
    normalized = evidence_text.casefold()
    matched: list[dict[str, object]] = []
    missing: list[dict[str, object]] = []
    evidence: list[dict[str, str]] = []
    partial: list[dict[str, object]] = []
    not_found: list[dict[str, object]] = []
    weighted_score = 0.0
    total_weight = 0.0
    for requirement in requirements:
        clause = requirement["text"]
        range_match = EXPERIENCE_RANGE_PATTERN.fullmatch(clause)
        if range_match:
            minimum_months = float(range_match.group("minimum")) * 12
            maximum_months = float(range_match.group("maximum")) * 12
            candidate_months = _experience_months(profile.get("experience"))
            in_range = candidate_months is not None and minimum_months <= candidate_months <= maximum_months
            coverage = 1.0 if in_range else 0.0
            weight = 1.0 if requirement["importance"] == "preferred" else 2.0
            weighted_score += coverage * weight
            total_weight += weight
            status = "matched" if in_range else "not_found"
            if candidate_months is None:
                reason = "The resume does not provide a reliable calculated experience duration to check this range."
            elif in_range:
                reason = "The calculated experience duration falls within this required range."
            else:
                reason = "The calculated experience duration falls outside this required range."
            item = {
                "text": clause,
                "importance": requirement["importance"],
                "coverage": coverage,
                "status": status,
                "reason": reason,
            }
            if candidate_months is not None:
                item["evidence"] = "Calculated from listed employment dates: " + str(profile.get("experience"))
            (matched if in_range else missing).append(item)
            if not in_range:
                not_found.append(item)
            continue
        terms = _terms(clause)
        if not terms:
            continue
        phrase_matches = _matching_phrase_aliases(normalized, clause)
        found = [term for term in terms if _text_has_term(normalized, term)]
        if phrase_matches:
            found = terms
        coverage = len(found) / len(terms)
        weight = 1.0 if requirement["importance"] == "preferred" else 2.0
        weighted_score += coverage * weight
        total_weight += weight
        missing_terms = [term for term in terms if term not in found]
        if coverage >= 0.65:
            status = "matched"
            reason = f"Resume text supports this criterion ({len(found)} of {len(terms)} terms found)."
        elif found:
            status = "partial"
            reason = (
                f"Partial text evidence: {len(found)} of {len(terms)} terms found; "
                f"not found: {', '.join(missing_terms)}."
            )
        else:
            status = "not_found"
            reason = "No matching terms were found in the extracted resume text."
        item = {
            "text": clause,
            "importance": requirement["importance"],
            "coverage": round(coverage, 2),
            "status": status,
            "reason": reason,
        }
        if found:
            item["evidence"] = _evidence_excerpt(evidence_text, found, phrase_matches)
        if coverage >= 0.65:
            matched.append(item)
        else:
            missing.append(item)
            if found:
                partial.append(item)
            else:
                not_found.append(item)
        if found:
            excerpt = _evidence_excerpt(evidence_text, found, phrase_matches)
            if excerpt:
                evidence.append({"requirement": clause, "text": excerpt, "coverage": round(coverage, 2)})

    score = round(100 * weighted_score / total_weight) if total_weight else 0
    required_total = sum(1 for requirement in requirements if requirement["importance"] == "required")
    preferred_total = len(requirements) - required_total
    partial_label = "criterion" if len(partial) == 1 else "criteria"
    score_reason = (
        f"{len(matched)} of {len(requirements)} criteria have strong text evidence; "
        f"{len(partial)} {partial_label} have partial evidence and {len(not_found)} have no matching terms. "
        f"Required criteria count twice as much as preferred criteria."
    )
    uncertainties = []
    if resume.needs_review or resume.extraction_status == "needs_review":
        uncertainties.append("Resume extraction is flagged for review; verify the original document.")
    if resume.extraction_flags:
        uncertainties.extend("Extraction note: " + str(flag).replace("_", " ") for flag in resume.extraction_flags[:5])
    if len(text.strip()) < 300:
        uncertainties.append("Little extracted resume text is available, so this match may be incomplete.")
    return {
        "resume_id": resume.id,
        "candidate_id": resume.candidate_id,
        "candidate_name": resume.candidate_name or candidate_filename_name(resume.original_filename) or "Candidate",
        "filename": resume.original_filename,
        "score": score,
        "matched_requirements": matched,
        "missing_requirements": missing,
        "partial_requirements": partial,
        "not_found_requirements": not_found,
        "score_reason": score_reason,
        "criteria_counts": {
            "matched": len(matched),
            "partial": len(partial),
            "not_found": len(not_found),
            "required": required_total,
            "preferred": preferred_total,
        },
        "profile": {key: value for key, value in profile.items() if not key.startswith("_")},
        "evidence": evidence,
        "uncertainties": list(dict.fromkeys(uncertainties)),
        "status": resume.status,
    }


def _serialized_shortlist(item: JobMatchShortlist, resume: Resume | None) -> dict[str, object]:
    return {
        "id": item.id,
        "shortlist_id": item.shortlist_id,
        "job_title": item.job_title,
        "resume_id": item.resume_id,
        "candidate_name": (resume.candidate_name if resume else None) or (candidate_filename_name(resume.original_filename) if resume else None) or "Candidate",
        "filename": resume.original_filename if resume else "Resume no longer available",
        "score": item.score,
        "matched_requirements": item.matched_requirements or [],
        "missing_requirements": item.missing_requirements or [],
        "evidence": item.evidence or [],
        "uncertainties": item.uncertainties or [],
        "created_at": item.created_at,
    }


def _save_result(db: Session, shortlist_id: str, job_title: str, job_description: str, result: dict[str, object]) -> JobMatchShortlist:
    entry = db.scalar(select(JobMatchShortlist).where(
        JobMatchShortlist.shortlist_id == shortlist_id,
        JobMatchShortlist.resume_id == str(result["resume_id"]),
    ))
    if entry is None:
        entry = JobMatchShortlist(
            shortlist_id=shortlist_id,
            job_title=job_title,
            job_description=job_description,
            resume_id=str(result["resume_id"]),
            score=int(result["score"]),
            matched_requirements=result["matched_requirements"],
            missing_requirements=result["missing_requirements"],
            evidence=result["evidence"],
            uncertainties=result["uncertainties"],
        )
        db.add(entry)
    else:
        entry.job_title = job_title
        entry.job_description = job_description
        entry.score = int(result["score"])
        entry.matched_requirements = result["matched_requirements"]
        entry.missing_requirements = result["missing_requirements"]
        entry.evidence = result["evidence"]
        entry.uncertainties = result["uncertainties"]
    db.commit()
    db.refresh(entry)
    return entry


@router.post("")
def match_job(request: JobMatchRequest, db: Session = Depends(get_db)) -> dict[str, object]:
    requirements = parse_requirements(request.job_description)
    if not requirements:
        raise HTTPException(status_code=422, detail="Add clear job requirements or qualifications to the job description.")

    resumes = list(db.scalars(
        select(Resume)
        .where(Resume.tenant_id.is_(None), Resume.status == "indexed", Resume.searchable.is_(True))
        .order_by(Resume.created_at.desc(), Resume.id)
        .limit(10000)
    ).yield_per(128))
    profiles = _profile_snapshots(db, resumes)
    results = [score_resume(resume, requirements, profiles.get(resume.id)) for resume in resumes]
    results.sort(key=lambda item: (item["score"], len(item["matched_requirements"])), reverse=True)
    shortlist_id = str(uuid4())
    return {
        "shortlist_id": shortlist_id,
        "job_title": request.job_title.strip() or "Untitled role",
        "requirements": requirements,
        "candidate_count": len(results),
        "results": results,
        "scoring_note": "Score uses weighted text coverage plus structured checks for experience ranges. It is not a measure of candidate quality or a hiring decision.",
    }


@router.post("/shortlist")
def save_to_shortlist(request: SaveShortlistRequest, db: Session = Depends(get_db)) -> dict[str, object]:
    resume = db.scalar(select(Resume).where(
        Resume.id == request.resume_id,
        Resume.tenant_id.is_(None),
        Resume.status == "indexed",
        Resume.searchable.is_(True),
    ))
    if resume is None:
        raise HTTPException(status_code=404, detail="Indexed candidate resume not found.")
    requirements = parse_requirements(request.job_description)
    if not requirements:
        raise HTTPException(status_code=422, detail="Add clear job requirements before saving a candidate.")
    profile = _profile_snapshots(db, [resume]).get(resume.id)
    result = score_resume(resume, requirements, profile)
    entry = _save_result(db, request.shortlist_id, request.job_title.strip() or "Untitled role", request.job_description, result)
    return {"saved": True, "candidate": _serialized_shortlist(entry, resume)}


@router.get("/shortlist")
def get_shortlist(db: Session = Depends(get_db)) -> dict[str, object]:
    rows = db.execute(
        select(JobMatchShortlist, Resume)
        .outerjoin(Resume, Resume.id == JobMatchShortlist.resume_id)
        .order_by(JobMatchShortlist.created_at.desc(), JobMatchShortlist.id)
        .limit(500)
    ).all()
    return {"shortlist": [_serialized_shortlist(item, resume) for item, resume in rows]}


@router.delete("/shortlist/{entry_id}")
def remove_from_shortlist(entry_id: str, db: Session = Depends(get_db)) -> dict[str, str]:
    entry = db.get(JobMatchShortlist, entry_id)
    if entry is None:
        raise HTTPException(status_code=404, detail="Shortlist entry not found.")
    db.delete(entry)
    db.commit()
    return {"id": entry_id, "status": "removed"}
