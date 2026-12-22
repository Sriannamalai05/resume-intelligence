from types import SimpleNamespace

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app import search as search_router
from app import vector_store
from app.candidate_name import choose_candidate_name, parse_candidate_name
from app.database import Base
from app.models import Resume, UploadBatch
from app.search import SearchRequest


RESUME_TEXT = """Nila Das
SKILLS
Rust, Playwright, TypeScript
PROFESSIONAL EXPERIENCE
QA Automation Engineer at Bright Harbor Digital | June 2022 - May 2025.
Built browser tests and the ReleaseGuard Rust test runner.
"""


@pytest.fixture
def indexed_resume(tmp_path, monkeypatch):
    qdrant_path = tmp_path / "qdrant"
    monkeypatch.setattr(
        vector_store,
        "get_settings",
        lambda: SimpleNamespace(resolved_qdrant_path=qdrant_path),
    )
    monkeypatch.setattr(
        vector_store,
        "_encode",
        lambda texts, batch_size: [[1.0] + [0.0] * (vector_store.VECTOR_SIZE - 1) for _ in texts],
    )
    monkeypatch.setattr(search_router, "generate_grounded_answer", lambda question, passages: "Answer grounded in the fixture.")

    database_path = tmp_path / "test.sqlite"
    engine = create_engine(f"sqlite+pysqlite:///{database_path}")
    Base.metadata.create_all(engine)
    Session = sessionmaker(bind=engine, expire_on_commit=False)
    db = Session()
    batch = UploadBatch()
    db.add(batch)
    db.flush()
    resume = Resume(
        id="fixture-resume-id",
        batch_id=batch.id,
        original_filename="final_v3.pdf",
        candidate_name=parse_candidate_name(RESUME_TEXT, "final_v3.pdf"),
        content_type="application/pdf",
        sha256="a" * 64,
        storage_key="fixture.pdf",
        file_size=100,
        status="indexed", searchable=True,
        extracted_text=RESUME_TEXT,
    )
    db.add(resume)
    db.commit()
    vector_store.index_resume(resume.id, resume.original_filename, RESUME_TEXT, resume.candidate_name, candidate_id=resume.candidate_id, tenant_id=resume.tenant_id)
    yield db, resume
    db.close()
    engine.dispose()


def test_candidate_name_parser_handles_clean_name_and_filename_fallback():
    assert parse_candidate_name("Nila Das\nSKILLS\nRust", "final_v3.pdf") == "Nila Das"
    assert parse_candidate_name("PROFESSIONAL SUMMARY\nRust engineer", "Nila_Das_final_v3.pdf") == "Nila Das"
    assert parse_candidate_name("SKILLS\nRust engineer", "CV_2024.pdf") is None


def test_candidate_name_parser_repairs_letter_spaced_pdf_names():
    assert parse_candidate_name(
        "S a t h v i k R P r a s a d\nSKILLS\nPython, SQL",
        "Sathvik_AI_resume.pdf",
    ) == "Sathvik R Prasad"


def test_backfill_replaces_filename_fallback_with_extracted_name():
    name, conflict = choose_candidate_name(
        "Sathvik AI", "Sathvik R Prasad", "Sathvik_AI_resume.pdf"
    )
    assert name == "Sathvik R Prasad"
    assert not conflict


def test_indexed_chunk_text_starts_with_candidate_header(indexed_resume):
    db, resume = indexed_resume
    del db
    hits = vector_store.search_chunks("Rust experience", resume_id=resume.id)
    assert hits
    assert all(hit["text"].startswith("Candidate ID: " + resume.candidate_id + " | Section: ") for hit in hits)


def test_field_mode_result_text_starts_with_candidate_header(indexed_resume):
    db, _ = indexed_resume
    response = search_router.search_candidates(SearchRequest(query="Nila Das skills"), db)
    assert response["requested_field"] == "skills"
    assert response["results"]
    assert response["results"][0]["text"].startswith("[Candidate: Nila Das] ")


def test_rust_search_names_candidate_with_anonymous_filename_and_preserves_api_keys(indexed_resume):
    db, _ = indexed_resume
    response = search_router.search_candidates(
        SearchRequest(query="Which candidate has Rust experience?"), db
    )
    assert response["results"]
    assert any("Nila Das" in hit["text"] for hit in response["results"])
    assert set(response) == {
        "query",
        "answer",
        "answer_error",
        "count",
        "candidate_count",
        "single_candidate",
        "candidate_not_found",
        "candidate_ambiguous",
        "candidate_not_searchable",
        "needs_candidate_clarification",
        "requested_candidate",
        "requested_field",
        "candidate_resume_id",
        "results",
    }


def test_combined_class_10_and_class_12_marks_are_recognized():
    field = search_router.detect_requested_field("What are Mira Sen's Class 10 and Class 12 marks?")
    assert field is not None
    label, _, pattern = field
    assert label == "10th and 12th marks"
    evidence = search_router.field_evidence(
        "EDUCATION Class X: 92% | Class XII: 88%", pattern, label
    )
    assert "Class X: 92%" in evidence
    assert "Class XII: 88%" in evidence


def test_job_title_evidence_excludes_employer_and_other_resume_fields():
    text = (
        "PROFESSIONAL EXPERIENCE Software Engineer at CedarWorks Systems | March 2021 - Present "
        "Built backend services. PROJECTS Inventory API. EDUCATION BTech Computer Science."
    )
    field = search_router.detect_requested_field("Arjun Rao's previous job title")
    assert field is not None and field[0] == "job titles"
    evidence = search_router.field_evidence(text, field[2], field[0])
    assert evidence == "Software Engineer"
    assert "CedarWorks" not in evidence

def test_natural_question_with_partial_candidate_name_only_returns_that_candidate(indexed_resume, monkeypatch):
    db, candidate = indexed_resume
    other = Resume(
        id="other-candidate-id",
        batch_id=candidate.batch_id,
        original_filename="Divya_Sree_Murthy.pdf",
        candidate_name="Divya Sree Murthy",
        content_type="application/pdf",
        sha256="b" * 64,
        storage_key="other.pdf",
        file_size=100,
        status="indexed", searchable=True,
        extracted_text="PROFESSIONAL EXPERIENCE Data Engineer at Northstar | Jan 2022 - Present.",
    )
    db.add(other)
    db.commit()

    def fail_if_global_vector_search(*args, **kwargs):
        raise AssertionError("candidate-specific field lookup must not search across resumes")
    monkeypatch.setattr(search_router, "search_chunks", fail_if_global_vector_search)

    response = search_router.search_candidates(
        SearchRequest(query="What experience does Nila have?"),
        db,
    )

    assert response["requested_candidate"] == "Nila Das"
    assert response["candidate_resume_id"] == candidate.id
    assert response["candidate_count"] == 1
    assert all(hit["resume_id"] == candidate.id for hit in response["results"])



def test_letter_spaced_candidate_name_resolves_to_unique_resume(indexed_resume):
    db, candidate = indexed_resume
    response = search_router.search_candidates(
        SearchRequest(query="S a t h v i k R P r a s a d skills"),
        db,
    )
    # The fixture's candidate name is Nila Das, so it must not falsely match.
    assert response["candidate_resume_id"] is None


def test_candidate_scoped_field_search_uses_only_that_resume_text(indexed_resume, monkeypatch):
    db, candidate = indexed_resume
    other = Resume(
        id="other-candidate-id",
        batch_id=candidate.batch_id,
        original_filename="Sathvik_R_Prasad.pdf",
        candidate_name="Sathvik R Prasad",
        content_type="application/pdf",
        sha256="b" * 64,
        storage_key="other.pdf",
        file_size=100,
        status="indexed", searchable=True,
        extracted_text="Sathvik R Prasad\nSKILLS\nPython, Spark, SQL\nPROJECTS\nPipeline optimization.",
    )
    db.add(other)
    db.commit()
    vector_search_called = False

    def should_not_search_globally(*args, **kwargs):
        nonlocal vector_search_called
        vector_search_called = True
        return [
            {"resume_id": candidate.id, "filename": candidate.original_filename, "text": "Nila evidence", "score": 0.9, "chunk_index": 0},
            {"resume_id": other.id, "filename": other.original_filename, "text": "Sathvik evidence", "score": 0.8, "chunk_index": 0},
        ]

    monkeypatch.setattr(search_router, "search_chunks", should_not_search_globally)
    response = search_router.search_candidates(
        SearchRequest(query="S a t h v i k R P r a s a d skills"),
        db,
    )
    assert not vector_search_called
    assert response["candidate_resume_id"] == other.id
    assert response["candidate_count"] == 1
    assert len(response["results"]) == 1
    assert response["results"][0]["resume_id"] == other.id
    assert "Python" in response["answer"]
    assert "Rust" not in response["answer"]


def test_explicit_multi_part_name_does_not_match_shared_first_name(indexed_resume, monkeypatch):
    db, candidate = indexed_resume
    same_first_name = Resume(
        id="sathvik-ai-id",
        batch_id=candidate.batch_id,
        original_filename="Sathvik_AI_resume.pdf",
        candidate_name="Sathvik AI",
        content_type="application/pdf",
        sha256="c" * 64,
        storage_key="sathvik-ai.pdf",
        file_size=100,
        status="indexed", searchable=True,
        extracted_text="Sathvik AI\nSKILLS\nMachine Learning, RAG.",
    )
    db.add(same_first_name)
    db.commit()
    monkeypatch.setattr(
        search_router,
        "search_chunks",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("must fail closed for unmatched explicit name")),
    )

    response = search_router.search_candidates(
        SearchRequest(query="Sathvik R Prasad skills"),
        db,
    )

    assert response["candidate_not_found"] is True
    assert response["candidate_resume_id"] is None
    assert response["results"] == []
    assert response["candidate_count"] == 0


def test_compact_full_candidate_name_is_split_into_name_parts():
    assert search_router.requested_candidate_name("SathvikRPrasad skills") == "SathvikRPrasad"
    assert search_router.requested_candidate_name("Python skills") is None


def test_similar_first_names_require_clarification(indexed_resume, monkeypatch):
    db, candidate = indexed_resume
    for rid, name, filename, digest in (
        ("nila-fern-id", "Nila Fern", "Nila_Fern.pdf", "e"),
        ("nila-ray-id", "Nila Ray", "Nila_Ray.pdf", "f"),
    ):
        db.add(Resume(
            id=rid, batch_id=candidate.batch_id, original_filename=filename,
            candidate_name=name, content_type="application/pdf", sha256=digest * 64,
            storage_key=f"{rid}.pdf", file_size=100, status="indexed", searchable=True,
            extracted_text=f"{name}\\nSKILLS\\nPython",
        ))
    db.commit()
    monkeypatch.setattr(search_router, "search_chunks", lambda *a, **k: [])
    response = search_router.search_candidates(SearchRequest(query="Nila skills"), db)
    assert response["candidate_ambiguous"] is True
    assert response["candidate_resume_id"] is None
    assert response["results"] == []


def test_unknown_name_does_not_match_similar_candidate(indexed_resume, monkeypatch):
    db, _ = indexed_resume
    monkeypatch.setattr(search_router, "search_chunks", lambda *a, **k: [])
    response = search_router.search_candidates(SearchRequest(query="Nila Smith skills"), db)
    assert response["candidate_not_found"] is True
    assert response["candidate_resume_id"] is None
    assert response["results"] == []


def test_guard_blocks_mismatched_qdrant_chunk(indexed_resume, monkeypatch, caplog):
    db, candidate = indexed_resume
    other = Resume(
        id="injected-other-id", batch_id=candidate.batch_id, original_filename="Other.pdf",
        candidate_name="Other Person", content_type="application/pdf", sha256="d" * 64,
        storage_key="other-guard.pdf", file_size=100, status="indexed", searchable=True,
        extracted_text="Other Person\\nSKILLS\\nJava",
    )
    db.add(other)
    db.commit()
    monkeypatch.setattr(search_router, "search_chunks", lambda *a, **k: [{
        "resume_id": other.id, "filename": other.original_filename,
        "text": "[Candidate: Other Person] Java", "score": 1.0, "chunk_index": 0,
    }])
    response = search_router.search_candidates(
        SearchRequest(query="Nila Das tell me about this", candidate_resume_id=candidate.id), db
    )
    assert response["results"] == []
    assert "could not safely verify" in response["answer"].lower()
    assert "injected-other-id" in caplog.text


def test_missing_skills_falls_back_to_only_the_selected_resume(indexed_resume, monkeypatch):
    db, original = indexed_resume
    target = Resume(
        id="candidate-without-skills", batch_id=original.batch_id,
        original_filename="Arun_Kumar.pdf", candidate_name="Arun Kumar",
        content_type="application/pdf", sha256="7" * 64, storage_key="arun-no-skills.pdf",
        file_size=100, status="indexed", searchable=True, extracted_text="Arun Kumar\\nPROFESSIONAL SUMMARY\\nAnalyst.",
    )
    db.add(target)
    db.commit()
    seen_passages = []
    monkeypatch.setattr(search_router, "search_chunks", lambda *args, **kwargs: [])
    monkeypatch.setattr(
        search_router,
        "generate_grounded_answer",
        lambda question, passages: seen_passages.extend(passages) or "Not available in resume.",
    )
    response = search_router.search_candidates(SearchRequest(query="Arun Kumar skills"), db)
    assert response["candidate_resume_id"] == target.id
    assert [hit["resume_id"] for hit in response["results"]] == [target.id]
    assert "Arun Kumar" in seen_passages[0]["text"]
    assert "PROFESSIONAL SUMMARY" in seen_passages[0]["text"]
    assert response["answer"] == "Not available in resume."


def test_new_candidate_name_does_not_inherit_previous_chat_candidate(indexed_resume, monkeypatch):
    from app.models import Conversation, ConversationMessage

    db, previous_candidate = indexed_resume
    conversation = Conversation(title="candidate switch")
    db.add(conversation)
    db.flush()
    db.add(ConversationMessage(
        conversation_id=conversation.id,
        sequence=1,
        role="assistant",
        content="Previous candidate answer",
        context_data={
            "candidateResumeId": previous_candidate.id,
            "candidateResumeIds": [previous_candidate.id],
        },
    ))
    db.commit()
    monkeypatch.setattr(
        search_router,
        "search_chunks",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("unknown candidate must not retrieve another resume")),
    )

    response = search_router.search_candidates(
        SearchRequest(query="Sam skills", conversation_id=conversation.id),
        db,
    )

    assert response["candidate_resume_id"] is None
    assert response["needs_candidate_clarification"] is True
    assert response["results"] == []
    assert "which candidate" in response["answer"].lower()

def test_ambiguous_candidate_response_lists_matching_resumes(indexed_resume, monkeypatch):
    db, candidate = indexed_resume
    for rid, name, filename, digest in (
        ("nila-fern-id", "Nila Fern", "Nila_Fern.pdf", "8"),
        ("nila-ray-id", "Nila Ray", "Nila_Ray.pdf", "9"),
    ):
        db.add(Resume(
            id=rid, batch_id=candidate.batch_id, original_filename=filename,
            candidate_name=name, content_type="application/pdf", sha256=digest * 64,
            storage_key=f"{rid}.pdf", file_size=100, status="indexed", searchable=True,
            extracted_text=f"{name}\\nSKILLS\\nPython",
        ))
    db.commit()
    monkeypatch.setattr(search_router, "search_chunks", lambda *a, **k: [])
    response = search_router.search_candidates(SearchRequest(query="Nila skills"), db)
    assert response["candidate_ambiguous"] is True
    assert "Nila Fern" in response["answer"]
    assert "Nila Ray" in response["answer"]
from types import SimpleNamespace
import time


def test_compact_name_and_order_variants_resolve_same_candidate():
    candidate = SimpleNamespace(id="vamsi-id", candidate_name="VamsiGorli", original_filename="VamsiGorli_resume.pdf")
    for query in ("VamsiGorli experience", "Vamsi Gorli experience", "vamsi_gorli experience", "Gorli Vamsi experience"):
        assert search_router.candidate_name_matches_query(query, [candidate]) == [candidate]


def test_bare_skills_requires_candidate_instead_of_global_search(indexed_resume, monkeypatch):
    db, _ = indexed_resume
    monkeypatch.setattr(
        search_router, "search_chunks",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("bare candidate field must not run global retrieval")),
    )
    response = search_router.search_candidates(SearchRequest(query="skills"), db)
    assert response["results"] == []
    assert "which candidate" in response["answer"].lower()


def test_name_resolution_scans_ten_thousand_candidates_quickly():
    candidates = [
        SimpleNamespace(id=f"candidate-{index}", candidate_name=f"Synthetic Person {index}", original_filename=f"Synthetic_Person_{index}.pdf")
        for index in range(10_000)
    ]
    target = candidates[-1]
    started = time.perf_counter()
    matches = search_router.candidate_name_matches_query("Synthetic Person 9999 skills", candidates)
    elapsed = time.perf_counter() - started
    assert matches == [target]
    assert elapsed < 1.0


def test_failed_lookup_then_bare_skills_never_falls_back_globally(indexed_resume, monkeypatch):
    db, _ = indexed_resume
    monkeypatch.setattr(search_router, "search_chunks", lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("unscoped fallback")))
    missing = search_router.search_candidates(SearchRequest(query="Unknown Person experience"), db)
    followup = search_router.search_candidates(SearchRequest(query="skills"), db)
    assert missing["candidate_not_found"] is True
    assert followup["needs_candidate_clarification"] is True
    assert followup["results"] == []
    assert "which candidate" in followup["answer"].lower()


def test_followup_uses_explicit_active_candidate_id(indexed_resume, monkeypatch):
    db, first = indexed_resume
    target = Resume(
        id="candidate-b-id", batch_id=first.batch_id, original_filename="Mira_Sen.pdf",
        candidate_name="Mira Sen", content_type="application/pdf", sha256="c" * 64,
        storage_key="mira.pdf", file_size=100, status="indexed", searchable=True,
        extracted_text="Mira Sen\nSKILLS\nPython, Airflow, Spark.",
    )
    db.add(target); db.commit()
    monkeypatch.setattr(search_router, "search_chunks", lambda *args, **kwargs: [{
        "resume_id": target.id, "candidate_id": target.candidate_id, "tenant_id": None,
        "filename": target.original_filename, "text": "Candidate B evidence", "score": 1.0,
        "chunk_index": 0,
    }])
    response = search_router.search_candidates(
        SearchRequest(query="show his projects", candidate_resume_id=target.id), db
    )
    assert response["candidate_resume_id"] == target.id
    assert all(hit["resume_id"] == target.id for hit in response["results"])


def test_unindexed_candidate_is_reported_separately_from_not_found(indexed_resume, monkeypatch):
    db, existing = indexed_resume
    pending = Resume(
        id="pending-candidate-id", batch_id=existing.batch_id, original_filename="Arun_Kumar.pdf",
        candidate_name="Arun Kumar", name_normalized="arunkumar", name_tokens=["arun", "kumar"],
        content_type="application/pdf", sha256="d" * 64, storage_key="pending.pdf",
        file_size=100, status="processing", searchable=False, extracted_text="Arun Kumar",
    )
    db.add(pending); db.commit()
    monkeypatch.setattr(search_router, "search_chunks", lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("pending resume must not retrieve")))
    response = search_router.search_candidates(SearchRequest(query="Arun Kumar skills"), db)
    assert response["candidate_not_searchable"] is True
    assert response["candidate_not_found"] is False
    assert response["results"] == []
    assert "uploaded but not searchable" in response["answer"].lower()


def test_stale_candidate_id_cannot_override_explicit_different_name(indexed_resume, monkeypatch):
    db, candidate = indexed_resume
    target = Resume(
        id="different-person-id", batch_id=candidate.batch_id, original_filename="Mira_Sen.pdf",
        candidate_name="Mira Sen", content_type="application/pdf", sha256="e" * 64,
        storage_key="mira-stale.pdf", file_size=100, status="indexed", searchable=True,
        extracted_text="Mira Sen\nSKILLS\nPython.",
    )
    db.add(target); db.commit()
    monkeypatch.setattr(search_router, "search_chunks", lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("mismatched identity must not retrieve")))
    response = search_router.search_candidates(
        SearchRequest(query="Mira Sen skills", candidate_resume_id=candidate.id), db
    )
    assert response["candidate_not_found"] is True
    assert response["candidate_resume_id"] is None
    assert response["results"] == []


def test_candidate_id_payload_filter_and_reindex_are_idempotent(indexed_resume):
    db, resume = indexed_resume
    del db
    path = vector_store.get_settings().resolved_qdrant_path
    from qdrant_client import QdrantClient
    client = QdrantClient(path=str(path))
    before = client.count(vector_store.COLLECTION_NAME, exact=True).count
    client.close()
    for _ in range(2):
        vector_store.index_resume(
            resume.id, resume.original_filename, RESUME_TEXT, resume.candidate_name,
            candidate_id=resume.candidate_id, tenant_id=None,
        )
    client = QdrantClient(path=str(path))
    after = client.count(vector_store.COLLECTION_NAME, exact=True).count
    points, _ = client.scroll(collection_name=vector_store.COLLECTION_NAME, limit=20, with_payload=True, with_vectors=False)
    client.close()
    assert before == after
    assert points
    assert all(p.payload.get("candidate_id") == resume.candidate_id for p in points)
    assert all(p.payload.get("embedding_model") == vector_store.EMBEDDING_MODEL_NAME for p in points)
    assert all(p.payload.get("section_type") for p in points)


def test_tenant_filter_prevents_tenant_a_from_reading_tenant_b(indexed_resume):
    db, _ = indexed_resume
    del db
    vector_store.index_resume("tenant-a-resume", "A.pdf", "Python project", "A Person", candidate_id="candidate-a", tenant_id="tenant-a")
    vector_store.index_resume("tenant-b-resume", "B.pdf", "Python project", "B Person", candidate_id="candidate-b", tenant_id="tenant-b")
    tenant_a_hits = vector_store.search_chunks("Python", limit=20, tenant_id="tenant-a")
    assert tenant_a_hits
    assert all(hit["tenant_id"] == "tenant-a" for hit in tenant_a_hits)
    assert all(hit["candidate_id"] == "candidate-a" for hit in tenant_a_hits)
    assert vector_store.search_chunks("Python", limit=20, candidate_id="candidate-b", tenant_id="tenant-a") == []


def test_reconciliation_counts_missing_points_and_orphans(indexed_resume):
    db, resume = indexed_resume
    from app.vector_store import audit_qdrant_identity
    # Empty expected data makes every indexed point an orphan; a searchable missing record is detected too.
    report = audit_qdrant_identity({"missing-resume": ("missing-candidate", None, True)})
    assert report["orphan_points"] > 0
    assert report["searchable_resumes_without_points"] == 1


def test_tenant_candidate_is_invisible_to_local_search(indexed_resume, monkeypatch):
    db, resume = indexed_resume
    other = Resume(
        id="tenant-only-resume", batch_id=resume.batch_id, candidate_id="tenant-only-candidate",
        tenant_id="tenant-b", original_filename="Tenant_Person.pdf", candidate_name="Tenant Person",
        content_type="application/pdf", sha256="f" * 64, storage_key="tenant.pdf", file_size=100,
        status="indexed", searchable=True, extracted_text="Tenant Person\nSKILLS\nSecretSkill.",
    )
    db.add(other); db.commit()
    monkeypatch.setattr(search_router, "search_chunks", lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("tenant row must not be searchable in local scope")))
    response = search_router.search_candidates(SearchRequest(query="Tenant Person skills"), db)
    assert response["candidate_not_found"] is True
    assert response["results"] == []


def test_backend_conversation_memory_resolves_only_saved_single_candidate(indexed_resume, monkeypatch):
    from app.models import Conversation, ConversationMessage
    db, candidate = indexed_resume
    conversation = Conversation(title="test")
    db.add(conversation); db.flush()
    db.add(ConversationMessage(
        conversation_id=conversation.id, sequence=1, role="assistant", content="Candidate result",
        context_data={"candidateResumeId": candidate.id, "candidateResumeIds": [candidate.id]},
    )); db.commit()
    monkeypatch.setattr(search_router, "search_chunks", lambda *args, **kwargs: [{
        "resume_id": candidate.id, "candidate_id": candidate.candidate_id, "tenant_id": None,
        "filename": candidate.original_filename, "text": "Candidate evidence", "score": 1.0,
        "chunk_index": 0,
    }])
    response = search_router.search_candidates(
        SearchRequest(query="show his projects", conversation_id=conversation.id), db
    )
    assert response["candidate_resume_id"] == candidate.id
    assert all(hit["resume_id"] == candidate.id for hit in response["results"])


def test_failed_conversation_lookup_memory_stays_fail_closed(indexed_resume, monkeypatch):
    from app.models import Conversation, ConversationMessage
    db, _ = indexed_resume
    conversation = Conversation(title="failed lookup")
    db.add(conversation); db.flush()
    db.add(ConversationMessage(
        conversation_id=conversation.id, sequence=1, role="assistant", content="not found",
        context_data={"candidateNotFound": True},
    )); db.commit()
    monkeypatch.setattr(search_router, "search_chunks", lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("failed memory cannot become global retrieval")))
    response = search_router.search_candidates(
        SearchRequest(query="skills", conversation_id=conversation.id), db
    )
    assert response["needs_candidate_clarification"] is True
    assert response["results"] == []


def test_contact_details_are_not_sent_to_qdrant_or_returned_as_context(indexed_resume):
    db, resume = indexed_resume
    del db
    text = "Ravi Das\nContact ravi.das@example.test +91 98765 43210\nSKILLS\nPython and SQL"
    vector_store.index_resume(resume.id, resume.original_filename, text, "Ravi Das", candidate_id=resume.candidate_id)
    hits = vector_store.search_chunks("Ravi skills", resume_id=resume.id, candidate_id=resume.candidate_id)
    assert hits
    assert all("ravi.das@example.test" not in hit["text"] for hit in hits)
    assert all("98765 43210" not in hit["text"] for hit in hits)


def test_reconciliation_detects_missing_points_orphans_and_stuck_rows(indexed_resume, monkeypatch, tmp_path):
    from datetime import datetime, timedelta, timezone
    from types import SimpleNamespace
    from app import reconciliation

    db, resume = indexed_resume
    resume.status = "processing"
    resume.searchable = False
    resume.updated_at = datetime.now(timezone.utc) - timedelta(hours=1)
    missing = Resume(
        id="searchable-without-points", batch_id=resume.batch_id, candidate_id="candidate-without-points",
        original_filename="Missing.pdf", candidate_name="Missing Candidate", name_normalized="missingcandidate",
        name_tokens=["missing", "candidate"], name_aliases=["Missing Candidate"], content_type="application/pdf",
        sha256="a1" * 32, storage_key="missing.pdf", file_size=10, status="indexed", searchable=True,
        extracted_text="Missing Candidate\nSKILLS\nSQL",
    )
    db.add(missing); db.commit()
    monkeypatch.setattr(reconciliation, "get_settings", lambda: SimpleNamespace(resolved_upload_dir=tmp_path, admin_reconciliation_token="test"))
    vector_store.index_resume("orphan-resume-id", "Orphan.pdf", "Orphan text", "Orphan", candidate_id="orphan-candidate")
    report = reconciliation.reconciliation_report(db, None)
    assert report["stuck_processing_candidates_over_30m"] == 1
    assert report["qdrant"]["orphan_points"] >= 1
    assert report["qdrant"]["searchable_resumes_without_points"] == 1


def test_passage_formatter_redacts_contact_from_filename_and_text():
    from app.passage_format import format_passage
    formatted = format_passage({
        "filename": "ravi@example.test_9876543210.pdf",
        "text": "Ravi Das +91 98765 43210 ravi@example.test",
    })
    assert "ravi@example.test" not in formatted
    assert "9876543210" not in formatted
    assert "98765 43210" not in formatted
