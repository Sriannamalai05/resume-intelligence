import re
from pathlib import Path


_NAME_WORD = re.compile(r"(?:[A-Z][a-z]+|[A-Z]{2,})(?:['-](?:[A-Z][a-z]+|[A-Z]{2,}))*\Z")
_URL = re.compile(r"(?:https?://|www\.|(?:[a-z0-9-]+\.)+[a-z]{2,}\b)", re.I)
_NON_NAME_WORDS = {"analyst", "assistant", "contact", "developer", "education", "engineer", "experience", "intern", "manager", "objective", "profile", "resume", "skills", "software", "summary", "specialist", "associate", "senior", "junior", "content", "data"}


def candidate_filename_name(filename: str) -> str:
    stem = Path(filename).stem
    # Filenames often carry several trailing upload labels, e.g.
    # "B.Lavanya_Resume new" or "Jane_CV_final_2". Remove those labels
    # repeatedly so they do not become part of the candidate's displayed name.
    suffix = re.compile(r"[_\s-]+(?:v?\d+|\(\d+\)|resume|cv|profile|final|copy|new)$", re.I)
    while suffix.search(stem):
        stem = suffix.sub("", stem)
    stem = re.sub(r"^(?:resume|cv|profile)[_\s-]+", "", stem, flags=re.I)
    name = re.sub(r"[_-]+", " ", stem).strip()
    if name.casefold() in {"cv", "resume", "profile", "final", "copy"}:
        return ""
    return name


def _collapse_letter_spaced_name(line: str) -> str:
    """Repair PDF text extraction that inserts a space between every name letter."""
    words = line.split()
    if len(words) < 4 or not all(re.fullmatch(r"[A-Za-z]", word) for word in words):
        return line
    packed = "".join(words)
    parts = re.findall(r"[A-Z]?[a-z]+|[A-Z](?=[A-Z]?[a-z]|$)|[A-Z]+", packed)
    if len(parts) >= 2 and sum(len(part) > 1 for part in parts) >= 2:
        return " ".join(parts)
    return line


def choose_candidate_name(
    existing_name: str | None,
    parsed_name: str | None,
    filename: str,
    fallback_name: str | None = None,
) -> tuple[str, bool]:
    """Prefer a parsed resume name over an existing filename-derived placeholder."""
    filename_name = candidate_filename_name(filename)
    extracted_name = bool(
        parsed_name and normalize_candidate_name(parsed_name) != normalize_candidate_name(filename_name)
    )
    existing_is_filename_fallback = bool(
        existing_name and filename_name
        and normalize_candidate_name(existing_name) == normalize_candidate_name(filename_name)
    )
    conflict = bool(
        extracted_name and existing_name
        and normalize_candidate_name(parsed_name) != normalize_candidate_name(existing_name)
    )
    # A plausible name parsed directly from the resume text is stronger evidence
    # than a filename-derived label or a conflicting model guess.
    if parsed_name and extracted_name:
        return parsed_name, conflict
    return existing_name or parsed_name or filename_name or fallback_name or "", conflict


def parse_candidate_name(text: str, original_filename: str) -> str | None:
    non_empty_lines = [
        _collapse_letter_spaced_name(line.strip())
        for line in text.splitlines()
        if line.strip()
    ]
    filename_name = candidate_filename_name(original_filename)
    filename_tokens = {word.casefold() for word in re.findall(r"[A-Za-z]+", filename_name)}

    def is_name(line: str) -> bool:
        if _URL.search(line) or any(char.isdigit() for char in line) or "@" in line:
            return False
        words = line.split()
        if {word.casefold() for word in words} & _NON_NAME_WORDS:
            return False
        return 2 <= len(words) <= 4 and all(
            _NAME_WORD.fullmatch(word) or re.fullmatch(r"[A-Z]", word)
            for word in words
        )

    # Keep the fast, conventional first-lines check for ordinary PDF extraction.
    for line in non_empty_lines[:5]:
        if is_name(line):
            return line

    # Some multi-column PDFs place the printed name after experience text.
    # Prefer a plausible name line that shares a token with the uploaded filename.
    matches = [
        (len(filename_tokens & {word.casefold() for word in line.split()}), index, line)
        for index, line in enumerate(non_empty_lines[5:], start=5)
        if is_name(line)
    ]
    matches = [match for match in matches if match[0] > 0]
    if matches:
        return max(matches, key=lambda match: (match[0], -match[1]))[2]

    return filename_name or None


_NAME_TITLES = {"mr", "mrs", "ms", "miss", "dr", "prof"}

def candidate_name_tokens(value: str | None) -> list[str]:
    """Split punctuation, initials, and camel-cased names into normalized tokens."""
    if not value:
        return []
    separated = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", value)
    tokens = [token.casefold() for token in re.findall(r"[A-Za-z0-9]+", separated)]
    return [token for token in tokens if token not in _NAME_TITLES]

def normalize_candidate_name(value: str | None) -> str:
    """Order-preserving compact name key; token matching handles reordered names."""
    return "".join(candidate_name_tokens(value))

def candidate_name_aliases(candidate_name: str | None, filename: str, resume_text: str = "") -> list[str]:
    aliases = [candidate_name or "", candidate_filename_name(filename)]
    # Keep email-derived lookup aliases in PostgreSQL only; never pass them to Qdrant/LLM context.
    email_prefixes = re.findall(r"\b([A-Za-z0-9._%+-]+)@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b", resume_text)
    aliases.extend(prefix.replace(".", " ").replace("_", " ").replace("-", " ") for prefix in email_prefixes)
    unique: list[str] = []
    seen: set[str] = set()
    for alias in aliases:
        cleaned = " ".join(alias.split()).strip()
        key = normalize_candidate_name(cleaned)
        if cleaned and key and key not in seen:
            seen.add(key)
            unique.append(cleaned)
    return unique


def redact_contact_details(text: str) -> str:
    """Remove email addresses and phone numbers from vector/LLM context."""
    redacted = re.sub(r"[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}", "[email redacted]", text, flags=re.I)
    phone = re.compile(r"(?<!\d)\+?(?:\d[ ().-]?){9,14}\d(?!\d)")
    return phone.sub("[phone redacted]", redacted)
