from functools import lru_cache
from threading import Lock
from collections.abc import Callable
from uuid import NAMESPACE_URL, uuid5
import hashlib
import re

from filelock import FileLock
from qdrant_client import QdrantClient, models

from app.config import get_settings
from app.candidate_name import candidate_filename_name, redact_contact_details

COLLECTION_NAME = "resume_chunks"
HYBRID_COLLECTION_NAME = "resume_chunks_hybrid_gemini_v3"
EMBEDDING_MODEL_NAME = "BAAI/bge-m3"
VECTOR_SIZE = 1024
HYBRID_VECTOR_SIZE = 1536
CHUNK_SIZE = 1800
CHUNK_OVERLAP = 250
_MODEL_LOCK = Lock()


@lru_cache(maxsize=1)
def _load_embedding_model():
    from FlagEmbedding import BGEM3FlagModel

    return BGEM3FlagModel(EMBEDDING_MODEL_NAME, use_fp16=False, devices=["cpu"])


def _encode(texts: list[str], batch_size: int) -> list[list[float]]:
    model = _load_embedding_model()
    with _MODEL_LOCK:
        encoded = model.encode(
            texts,
            batch_size=batch_size,
            max_length=512,
            return_dense=True,
            return_sparse=False,
            return_colbert_vecs=False,
        )
    return encoded["dense_vecs"].tolist()


@lru_cache(maxsize=1)
def _gemini_client():
    from google import genai

    settings = get_settings()
    if not settings.gemini_api_key:
        raise RuntimeError("GEMINI_API_KEY is not configured for resume embeddings.")
    from google.genai import types
    return genai.Client(
        api_key=settings.gemini_api_key,
        http_options=types.HttpOptions(
            timeout=60000,
            retry_options=types.HttpRetryOptions(attempts=1),
        ),
    )


def _gemini_encode(texts: list[str], task_type: str) -> list[list[float]]:
    from google.genai import types

    settings = get_settings()
    client = _gemini_client()
    vectors: list[list[float]] = []
    # Keep requests bounded during bulk indexing and preserve input order.
    for offset in range(0, len(texts), 32):
        response = client.models.embed_content(
            model=settings.gemini_embedding_model,
            contents=texts[offset:offset + 32],
            config=types.EmbedContentConfig(
                output_dimensionality=HYBRID_VECTOR_SIZE, task_type=task_type
            ),
        )
        embeddings = getattr(response, "embeddings", None) or []
        if len(embeddings) != len(texts[offset:offset + 32]):
            raise ValueError("Gemini returned an unexpected number of resume embeddings.")
        vectors.extend(list(item.values) for item in embeddings)
    return vectors


def _sparse_vector(text: str, *, query: bool = False) -> models.SparseVector:
    terms = re.findall(r"[\w+#.]+", text.casefold(), flags=re.UNICODE)
    counts: dict[int, int] = {}
    for term in terms:
        index = int.from_bytes(hashlib.blake2b(term.encode("utf-8"), digest_size=4).digest(), "big")
        counts[index] = counts.get(index, 0) + 1
    indices = sorted(counts)
    # BM25 term-frequency saturation with length normalization. Qdrant's IDF
    # modifier supplies corpus-level inverse document frequency at query time.
    # 128 is the expected chunk length in tokens for our ~1,800-char chunks.
    k1, b, average_chunk_length = 1.2, 0.75, 128.0
    document_length = max(1, len(terms))
    values = [1.0 if query else (
        counts[i] * (k1 + 1) /
        (counts[i] + k1 * (1 - b + b * document_length / average_chunk_length))
    ) for i in indices]
    return models.SparseVector(indices=indices, values=values)


def _chunks(text: str) -> list[str]:
    normalized = " ".join(text.split())
    chunks: list[str] = []
    start = 0
    while start < len(normalized):
        end = min(start + CHUNK_SIZE, len(normalized))
        if end < len(normalized):
            boundary = normalized.rfind(" ", start + CHUNK_SIZE // 2, end)
            if boundary > start:
                end = boundary
        chunk = normalized[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(normalized):
            break
        start = max(end - CHUNK_OVERLAP, start + 1)
    return chunks


def _client_operation(operation):
    settings = get_settings()
    remote_url = getattr(settings, "qdrant_url", None)
    if remote_url:
        client = QdrantClient(url=remote_url, timeout=60)
        try:
            _ensure_collection(client)
            return operation(client)
        finally:
            client.close()
    path = settings.resolved_qdrant_path
    path.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(path) + ".process.lock", timeout=180):
        client = QdrantClient(path=str(path))
        try:
            _ensure_collection(client)
            return operation(client)
        finally:
            client.close()


def _ensure_collection(client: QdrantClient) -> None:
    if not client.collection_exists(COLLECTION_NAME):
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=models.VectorParams(size=VECTOR_SIZE, distance=models.Distance.COSINE),
        )
    if not getattr(get_settings(), "qdrant_url", None):
        _ensure_hybrid_collection(client)
        return  # Embedded Qdrant does not support payload indexes.
    info = client.get_collection(COLLECTION_NAME)
    indexed = set((info.payload_schema or {}).keys())
    for key in ("candidate_id", "tenant_id", "resume_id", "section_type"):
        if key in indexed:
            continue
        try:
            client.create_payload_index(
                collection_name=COLLECTION_NAME,
                field_name=key,
                field_schema=models.PayloadSchemaType.KEYWORD,
                wait=True,
            )
        except Exception:
            # Concurrent API/worker processes can race to create the same index.
            if key not in (client.get_collection(COLLECTION_NAME).payload_schema or {}):
                raise
    _ensure_hybrid_collection(client)


def _ensure_hybrid_collection(client: QdrantClient) -> None:
    if not client.collection_exists(HYBRID_COLLECTION_NAME):
        client.create_collection(
            collection_name=HYBRID_COLLECTION_NAME,
            vectors_config={"dense": models.VectorParams(size=HYBRID_VECTOR_SIZE, distance=models.Distance.COSINE)},
            sparse_vectors_config={"bm25": models.SparseVectorParams(modifier=models.Modifier.IDF)},
        )
    if not getattr(get_settings(), "qdrant_url", None):
        return
    info = client.get_collection(HYBRID_COLLECTION_NAME)
    indexed = set((info.payload_schema or {}).keys())
    for key in ("candidate_id", "tenant_id", "resume_id", "section_type", "company_names", "project_name", "skills_normalized", "certificate_name"):
        if key in indexed: continue
        try:
            client.create_payload_index(collection_name=HYBRID_COLLECTION_NAME, field_name=key,
                                        field_schema=models.PayloadSchemaType.KEYWORD, wait=True)
        except Exception:
            if key not in (client.get_collection(HYBRID_COLLECTION_NAME).payload_schema or {}):
                raise


def _section_type(text: str) -> str:
    lowered = text.casefold()
    rules = (
        ("skills", ("skills", "technologies", "technical expertise", "tools")),
        ("experience", ("experience", "employment", "professional history", "work history")),
        ("education", ("education", "academic", "qualification")),
        ("projects", ("projects", "project experience")),
        ("certifications", ("certification", "certificates", "licenses", "training")),
    )
    for section, markers in rules:
        if any(marker in lowered for marker in markers):
            return section
    return "other"


def index_resume(
    resume_id: str,
    filename: str,
    text: str,
    candidate_name: str | None = None,
    candidate_id: str | None = None,
    tenant_id: str | None = None,
    on_embedded: Callable[[], None] | None = None,
    structured: dict | None = None,
) -> int:
    candidate_id = candidate_id or resume_id
    label = candidate_name or candidate_filename_name(filename) or filename
    section_chunks: list[tuple[str, str, dict]] = []
    structured = structured or {}
    for item in structured.get("experience", {}).get("items", []):
        company = item.get("company_name") or ""
        parts = [item.get("job_title"), company, item.get("start_date"), item.get("end_date"),
                 item.get("location"), *item.get("responsibilities", []), item.get("evidence_text")]
        body = "\n".join(str(p) for p in parts if p)
        if body: section_chunks.append(("experience", body, {"company_names": [company] if company else []}))
    for item in structured.get("projects", {}).get("items", []):
        body = "\n".join(str(x) for x in (item.get("project_name"), item.get("description"), item.get("role"), item.get("domain"),
                                                   ", ".join(item.get("technologies", [])), item.get("evidence_text")) if x)
        if body: section_chunks.append(("projects", body, {"project_name": item.get("project_name")}))
    for item in structured.get("certifications", {}).get("items", []):
        body = "\n".join(str(x) for x in (item.get("certificate_name"), item.get("issuing_organization"), item.get("date"),
                                                   item.get("credential_id"), item.get("evidence_text")) if x)
        if body: section_chunks.append(("certifications", body, {"certificate_name": item.get("certificate_name")}))
    for item in structured.get("education", {}).get("items", []):
        body = "\n".join(str(x) for x in (item.get("level"), item.get("institution_name"), item.get("board_or_university"),
                                                   item.get("degree"), item.get("specialization"), item.get("graduation_year"),
                                                   item.get("cgpa_value"), item.get("cgpa_scale"), item.get("percentage_value"),
                                                   item.get("marks_obtained"), item.get("marks_maximum"), item.get("evidence_text")) if x is not None)
        if body: section_chunks.append(("education", body, {}))
    skills = structured.get("skills", {}).get("items", [])
    if skills:
        body = "\n".join(f"{x.get('original_text') or ''} ({x.get('category') or 'skill'})" for x in skills)
        evidence = "\n".join(str(x.get("evidence_text")) for x in skills if x.get("evidence_text"))
        section_chunks.append(("skills", body + ("\n" + evidence if evidence else ""),
                               {"skills_normalized": list(dict.fromkeys(x.get("normalized_name") for x in skills if x.get("normalized_name"))) }))
    # Preserve the source paragraphs alongside structured facts. This protects
    # retrieval for details the schema did not model (and for low-confidence
    # items omitted by validation) while keeping the evidence traceable.
    for paragraph in re.split(r"\n\s*\n", text):
        paragraph = paragraph.strip()
        if paragraph:
            section_chunks.append((_section_type(paragraph), paragraph, {}))
    section_chunks = [
        (section, redact_contact_details(chunk), metadata)
        for section, body, metadata in section_chunks if body.strip()
        for chunk in _chunks(body)
    ]
    base_chunks = [body for _, body, _ in section_chunks]
    if not base_chunks:
        raise ValueError("No resume text was available to index.")
    sections = [section for section, _, _ in section_chunks]
    chunks = [
        f"Candidate ID: {candidate_id} | Section: {section} | [Candidate: {label}] {chunk}"
        for chunk, section in zip(base_chunks, sections, strict=True)
    ]
    # Use the configured Gemini embedding model for all uploads. Avoid loading
    # the optional local BGE-M3 model in the API process; on machines without a
    # complete model cache it can stall indexing while attempting a large download.
    hybrid_vectors = _gemini_encode(chunks, "RETRIEVAL_DOCUMENT")
    hybrid_points = [
        models.PointStruct(
            id=str(uuid5(NAMESPACE_URL, f"hiremolize:{resume_id}:{index}")),
            vector={"dense": hybrid_vectors[index], "bm25": _sparse_vector(chunk)},
            payload={
                "candidate_id": candidate_id, "tenant_id": tenant_id, "resume_id": resume_id,
                "filename": filename, "candidate_name": label, "section_type": section,
                "company_names": metadata.get("company_names", []),
                "project_name": metadata.get("project_name"),
                "skills_normalized": metadata.get("skills_normalized", []),
                "certificate_name": metadata.get("certificate_name"),
                "embedding_model": get_settings().gemini_embedding_model,
                "chunk_index": index, "text": chunk,
            },
        )
        for index, (chunk, section, metadata) in enumerate(zip(chunks, sections, [m for _, _, m in section_chunks], strict=True))
    ]
    expected_ids = {str(point.id) for point in hybrid_points}

    def upsert(client: QdrantClient) -> int:
        client.upsert(collection_name=HYBRID_COLLECTION_NAME, points=hybrid_points, wait=True)
        stale_ids = []
        offset = None
        while True:
            existing, offset = client.scroll(
                collection_name=HYBRID_COLLECTION_NAME,
                scroll_filter=models.Filter(must=[models.FieldCondition(
                    key="resume_id", match=models.MatchValue(value=resume_id)
                )]),
                offset=offset,
                limit=256,
                with_payload=False,
                with_vectors=False,
            )
            stale_ids.extend(str(point.id) for point in existing if str(point.id) not in expected_ids)
            if offset is None:
                break
        if stale_ids:
            client.delete(collection_name=HYBRID_COLLECTION_NAME, points_selector=stale_ids, wait=True)
        return len(hybrid_points)

    return _client_operation(upsert)


def search_chunks(
    query: str,
    limit: int = 8,
    resume_id: str | None = None,
    candidate_id: str | None = None,
    tenant_id: str | None = None,
) -> list[dict[str, object]]:
    hybrid_vector = _gemini_encode([query], "RETRIEVAL_QUERY")[0]
    sparse_query = _sparse_vector(query, query=True)
    conditions = []
    if candidate_id:
        conditions.append(models.FieldCondition(key="candidate_id", match=models.MatchValue(value=candidate_id)))
    if resume_id:
        conditions.append(models.FieldCondition(key="resume_id", match=models.MatchValue(value=resume_id)))
    if tenant_id is not None:
        conditions.append(models.FieldCondition(key="tenant_id", match=models.MatchValue(value=tenant_id)))

    def search(client: QdrantClient) -> list[dict[str, object]]:
        hits = client.query_points(
            collection_name=HYBRID_COLLECTION_NAME,
            prefetch=[
                models.Prefetch(query=hybrid_vector, using="dense", limit=limit * 4),
                models.Prefetch(query=sparse_query, using="bm25", limit=limit * 4),
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            query_filter=models.Filter(must=conditions) if conditions else None,
            limit=limit,
            with_payload=True,
        ).points
        return [
            {
                "candidate_id": hit.payload.get("candidate_id"),
                "tenant_id": hit.payload.get("tenant_id"),
                "resume_id": hit.payload.get("resume_id"),
                "filename": hit.payload.get("filename"),
                "section_type": hit.payload.get("section_type"),
                "embedding_model": hit.payload.get("embedding_model"),
                "chunk_index": hit.payload.get("chunk_index"),
                "text": hit.payload.get("text"),
                "score": hit.score,
            }
            for hit in hits if hit.payload
        ]

    return _client_operation(search)


def delete_resume_points(resume_id: str) -> int:
    """Delete all dense and hybrid points for a resume; caller authorizes deletion."""
    def remove(client: QdrantClient) -> int:
        count = 0
        for collection in (COLLECTION_NAME, HYBRID_COLLECTION_NAME):
            result = client.delete(
                collection_name=collection,
                points_selector=models.FilterSelector(filter=models.Filter(must=[
                    models.FieldCondition(key="resume_id", match=models.MatchValue(value=resume_id))
                ])),
                wait=True,
            )
            count += int(getattr(result, "operation_id", 0) is not None)
        return count
    return _client_operation(remove)


def audit_qdrant_identity(expected_resumes: dict[str, tuple[str, str | None, bool]]) -> dict[str, int]:
    """Return aggregate consistency counts only; never emit candidate text or names."""
    settings = get_settings()
    remote_url = getattr(settings, "qdrant_url", None)
    if remote_url:
        client = QdrantClient(url=remote_url, timeout=60)
        lock = None
    else:
        path = settings.resolved_qdrant_path
        path.parent.mkdir(parents=True, exist_ok=True)
        lock = FileLock(str(path) + ".process.lock", timeout=180)
        lock.acquire()
        client = QdrantClient(path=str(path))
    try:
        if not client.collection_exists(COLLECTION_NAME):
            return {
                "points": 0, "resume_ids_with_points": 0, "orphan_points": 0,
                "identity_mismatch_points": 0, "incomplete_identity_points": 0,
                "searchable_resumes_without_points": sum(1 for _, _, searchable in expected_resumes.values() if searchable),
                "hybrid": _audit_hybrid_collection(client, expected_resumes),
            }
        total = 0
        resume_ids_with_points: set[str] = set()
        orphan_points = identity_mismatches = incomplete_identity = 0
        offset = None
        while True:
            points, offset = client.scroll(
                collection_name=COLLECTION_NAME, offset=offset, limit=512,
                with_payload=["candidate_id", "tenant_id", "resume_id"], with_vectors=False,
            )
            for point in points:
                total += 1
                payload = point.payload or {}
                resume_id = str(payload.get("resume_id") or "")
                candidate_id = payload.get("candidate_id")
                tenant_id = payload.get("tenant_id")
                if not resume_id or not candidate_id or "tenant_id" not in payload:
                    incomplete_identity += 1
                expected = expected_resumes.get(resume_id)
                if expected is None:
                    orphan_points += 1
                else:
                    resume_ids_with_points.add(resume_id)
                    if candidate_id != expected[0] or tenant_id != expected[1]:
                        identity_mismatches += 1
            if offset is None:
                break
        return {
            "points": total,
            "resume_ids_with_points": len(resume_ids_with_points),
            "orphan_points": orphan_points,
            "identity_mismatch_points": identity_mismatches,
            "incomplete_identity_points": incomplete_identity,
            "searchable_resumes_without_points": sum(
                1 for resume_id, (_, _, searchable) in expected_resumes.items()
                if searchable and resume_id not in resume_ids_with_points
            ),
            "hybrid": _audit_hybrid_collection(client, expected_resumes),
        }
    finally:
        client.close()
        if lock is not None:
            lock.release()


def _audit_hybrid_collection(client: QdrantClient,
                             expected_resumes: dict[str, tuple[str, str | None, bool]]) -> dict[str, int]:
    if not client.collection_exists(HYBRID_COLLECTION_NAME):
        return {"points": 0, "orphan_points": 0, "identity_mismatch_points": 0,
                "searchable_resumes_without_points": sum(1 for _, _, searchable in expected_resumes.values() if searchable)}
    points = orphan = mismatch = 0
    resume_ids: set[str] = set()
    offset = None
    while True:
        batch, offset = client.scroll(collection_name=HYBRID_COLLECTION_NAME, offset=offset, limit=512,
                                      with_payload=["candidate_id", "tenant_id", "resume_id"], with_vectors=False)
        for point in batch:
            points += 1
            payload = point.payload or {}
            resume_id = str(payload.get("resume_id") or "")
            expected = expected_resumes.get(resume_id)
            if expected is None:
                orphan += 1
            else:
                resume_ids.add(resume_id)
                if payload.get("candidate_id") != expected[0] or payload.get("tenant_id") != expected[1]:
                    mismatch += 1
        if offset is None: break
    return {"points": points, "orphan_points": orphan, "identity_mismatch_points": mismatch,
            "searchable_resumes_without_points": sum(1 for resume_id, (_, _, searchable) in expected_resumes.items()
                                                       if searchable and resume_id not in resume_ids)}
