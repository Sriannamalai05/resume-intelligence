from app.candidate_name import redact_contact_details

def format_passage(item: dict[str, object]) -> str:
    """Format a retrieved passage exactly as it is shown to the answer model."""
    text = str(item.get("text") or "").strip()
    if not text:
        return ""
    filename = redact_contact_details(str(item.get("filename") or "resume").strip())
    return f"Source: {filename}\nEvidence: {redact_contact_details(text)}"
