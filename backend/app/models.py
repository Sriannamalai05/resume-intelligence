from datetime import datetime, timezone
from uuid import uuid4

from sqlalchemy import Boolean, CheckConstraint, DateTime, ForeignKey, Index, Integer, JSON, String, Text, UniqueConstraint, text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database import Base


def now_utc() -> datetime:
    return datetime.now(timezone.utc)


class UploadBatch(Base):
    __tablename__ = "upload_batches"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid4()))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now_utc)
    received_count: Mapped[int] = mapped_column(Integer, default=0)
    duplicate_count: Mapped[int] = mapped_column(Integer, default=0)
    rejected_count: Mapped[int] = mapped_column(Integer, default=0)
    resumes: Mapped[list["Resume"]] = relationship(back_populates="batch")


class Resume(Base):
    __tablename__ = "resumes"
    __table_args__ = (
        Index("uq_resumes_sha256_local", "sha256", unique=True, postgresql_where=text("tenant_id IS NULL"), sqlite_where=text("tenant_id IS NULL")),
        Index("uq_resumes_tenant_sha256", "tenant_id", "sha256", unique=True, postgresql_where=text("tenant_id IS NOT NULL"), sqlite_where=text("tenant_id IS NOT NULL")),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid4()))
    candidate_id: Mapped[str] = mapped_column(String(36), unique=True, index=True, default=lambda: str(uuid4()))
    tenant_id: Mapped[str | None] = mapped_column(String(120), nullable=True, index=True)
    batch_id: Mapped[str] = mapped_column(ForeignKey("upload_batches.id", ondelete="CASCADE"), index=True)
    original_filename: Mapped[str] = mapped_column(String(255))
    candidate_name: Mapped[str | None] = mapped_column(String(255), nullable=True, index=True)
    name_normalized: Mapped[str | None] = mapped_column(String(255), nullable=True, index=True)
    name_tokens: Mapped[list[str]] = mapped_column(JSON, default=list)
    name_aliases: Mapped[list[str]] = mapped_column(JSON, default=list)
    needs_review: Mapped[bool] = mapped_column(Boolean, default=False)
    content_type: Mapped[str] = mapped_column(String(120))
    sha256: Mapped[str] = mapped_column(String(64))
    storage_key: Mapped[str] = mapped_column(String(255), unique=True)
    file_size: Mapped[int] = mapped_column(Integer)
    status: Mapped[str] = mapped_column(String(32), default="queued", index=True)
    extracted_text: Mapped[str | None] = mapped_column(Text, nullable=True)
    extracted_fields: Mapped[dict] = mapped_column(JSON, default=dict)
    extraction_method: Mapped[str | None] = mapped_column(String(80), nullable=True)
    extraction_page_count: Mapped[int | None] = mapped_column(Integer, nullable=True)
    extraction_text_length: Mapped[int] = mapped_column(Integer, default=0)
    extraction_text_quality: Mapped[float | None] = mapped_column(nullable=True)
    extraction_status: Mapped[str] = mapped_column(String(32), default="pending", index=True)
    extraction_flags: Mapped[list] = mapped_column(JSON, default=list)
    retry_count: Mapped[int] = mapped_column(Integer, default=0)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    text_extracted_status: Mapped[str] = mapped_column(String(16), default="pending")
    fields_extracted_status: Mapped[str] = mapped_column(String(16), default="pending")
    embedded_status: Mapped[str] = mapped_column(String(16), default="pending")
    qdrant_synced_status: Mapped[str] = mapped_column(String(16), default="pending")
    stage_errors: Mapped[dict] = mapped_column(JSON, default=dict)
    text_extracted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    fields_extracted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    embedded_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    qdrant_synced_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    searchable: Mapped[bool] = mapped_column(Boolean, default=False, index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now_utc)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now_utc, onupdate=now_utc)

    batch: Mapped[UploadBatch] = relationship(back_populates="resumes")


class Candidate(Base):
    __tablename__ = "candidates"
    __table_args__ = (
        Index("uq_candidates_file_hash_local", "file_hash", unique=True,
              postgresql_where=text("tenant_id IS NULL"), sqlite_where=text("tenant_id IS NULL")),
        Index("uq_candidates_tenant_file_hash", "tenant_id", "file_hash", unique=True,
              postgresql_where=text("tenant_id IS NOT NULL"), sqlite_where=text("tenant_id IS NOT NULL")),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    tenant_id: Mapped[str | None] = mapped_column(String(120), nullable=True, index=True)
    resume_id: Mapped[str] = mapped_column(ForeignKey("resumes.id", ondelete="CASCADE"), unique=True, index=True)
    file_hash: Mapped[str] = mapped_column(String(64), index=True)
    full_name: Mapped[str] = mapped_column(String(255))
    name_normalized: Mapped[str] = mapped_column(String(255), index=True)
    name_tokens: Mapped[list] = mapped_column(JSON, default=list)
    name_aliases: Mapped[list] = mapped_column(JSON, default=list)
    source_filename: Mapped[str] = mapped_column(String(255))
    location: Mapped[str | None] = mapped_column(String(255), nullable=True)
    email: Mapped[str | None] = mapped_column(String(320), nullable=True)
    phone: Mapped[str | None] = mapped_column(String(80), nullable=True)
    needs_review: Mapped[bool] = mapped_column(Boolean, default=False, index=True)
    extraction_model: Mapped[str | None] = mapped_column(String(120), nullable=True)
    prompt_version: Mapped[str | None] = mapped_column(String(80), nullable=True)
    total_experience_years: Mapped[float | None] = mapped_column(nullable=True)
    stated_total_experience: Mapped[str | None] = mapped_column(String(120), nullable=True)


class CandidateEntity(Base):
    """Typed PostgreSQL storage for evidence-backed resume sections."""
    __abstract__ = True
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid4()))
    candidate_id: Mapped[str] = mapped_column(ForeignKey("candidates.id", ondelete="CASCADE"), index=True)
    tenant_id: Mapped[str | None] = mapped_column(String(120), nullable=True, index=True)
    payload: Mapped[dict] = mapped_column(JSON, default=dict)
    evidence_text: Mapped[str | None] = mapped_column(Text, nullable=True)
    confidence: Mapped[str] = mapped_column(String(16), default="low")


class CandidateExperience(CandidateEntity):
    __tablename__ = "candidate_experience"
    company_name: Mapped[str | None] = mapped_column(String(255), nullable=True, index=True)
    company_name_normalized: Mapped[str | None] = mapped_column(String(255), nullable=True, index=True)
    job_title: Mapped[str | None] = mapped_column(String(255), nullable=True, index=True)
    start_date: Mapped[str | None] = mapped_column(String(80), nullable=True)
    end_date: Mapped[str | None] = mapped_column(String(80), nullable=True)
    location: Mapped[str | None] = mapped_column(String(255), nullable=True)
    responsibilities: Mapped[list] = mapped_column(JSON, default=list)
    internship: Mapped[bool] = mapped_column(Boolean, default=False)


class CandidateEducation(CandidateEntity):
    __tablename__ = "candidate_education"
    __table_args__ = (
        CheckConstraint("cgpa_value IS NULL OR ((cgpa_scale = 10 AND cgpa_value BETWEEN 0 AND 10) OR (cgpa_scale = 4 AND cgpa_value BETWEEN 0 AND 4))", name="ck_candidate_education_cgpa"),
        CheckConstraint("percentage_value IS NULL OR percentage_value BETWEEN 0 AND 100", name="ck_candidate_education_percentage"),
        CheckConstraint("marks_obtained IS NULL OR marks_obtained >= 0", name="ck_candidate_education_marks_obtained"),
        CheckConstraint("marks_maximum IS NULL OR marks_maximum >= 0", name="ck_candidate_education_marks_maximum"),
        CheckConstraint("marks_obtained IS NULL OR marks_maximum IS NULL OR marks_obtained <= marks_maximum", name="ck_candidate_education_marks_range"),
    )
    level: Mapped[str | None] = mapped_column(String(40), nullable=True, index=True)
    institution_name: Mapped[str | None] = mapped_column(String(255), nullable=True, index=True)
    board_or_university: Mapped[str | None] = mapped_column(String(255), nullable=True, index=True)
    degree: Mapped[str | None] = mapped_column(String(255), nullable=True, index=True)
    specialization: Mapped[str | None] = mapped_column(String(255), nullable=True)
    graduation_year: Mapped[int | None] = mapped_column(Integer, nullable=True)
    cgpa_value: Mapped[float | None] = mapped_column(nullable=True)
    cgpa_scale: Mapped[float | None] = mapped_column(nullable=True)
    percentage_value: Mapped[float | None] = mapped_column(nullable=True)
    marks_obtained: Mapped[float | None] = mapped_column(nullable=True)
    marks_maximum: Mapped[float | None] = mapped_column(nullable=True)
    original_text_value: Mapped[str | None] = mapped_column(Text, nullable=True)


class CandidateSkill(CandidateEntity):
    __tablename__ = "candidate_skills"
    original_text: Mapped[str | None] = mapped_column(String(255), nullable=True)
    normalized_name: Mapped[str | None] = mapped_column(String(255), nullable=True, index=True)
    category: Mapped[str | None] = mapped_column(String(120), nullable=True, index=True)


class CandidateProject(CandidateEntity):
    __tablename__ = "candidate_projects"
    project_name: Mapped[str | None] = mapped_column(String(255), nullable=True, index=True)
    description: Mapped[str | None] = mapped_column(Text, nullable=True)
    technologies: Mapped[list] = mapped_column(JSON, default=list)
    role: Mapped[str | None] = mapped_column(String(255), nullable=True)
    domain: Mapped[str | None] = mapped_column(String(255), nullable=True, index=True)


class CandidateCertification(CandidateEntity):
    __tablename__ = "candidate_certifications"
    certificate_name: Mapped[str | None] = mapped_column(String(255), nullable=True, index=True)
    issuing_organization: Mapped[str | None] = mapped_column(String(255), nullable=True, index=True)
    date: Mapped[str | None] = mapped_column(String(80), nullable=True)
    credential_id: Mapped[str | None] = mapped_column(String(255), nullable=True)


class SkillAlias(Base):
    __tablename__ = "skill_aliases"
    alias_normalized: Mapped[str] = mapped_column(String(255), primary_key=True)
    normalized_name: Mapped[str] = mapped_column(String(255), index=True)


class CompanyEntity(Base):
    __tablename__ = "company_entities"
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid4()))
    canonical_name: Mapped[str] = mapped_column(String(255), unique=True, index=True)
    parent_entity_id: Mapped[str | None] = mapped_column(ForeignKey("company_entities.id", ondelete="SET NULL"), nullable=True, index=True)


class CompanyAlias(Base):
    __tablename__ = "company_aliases"
    alias_normalized: Mapped[str] = mapped_column(String(255), primary_key=True)
    entity_id: Mapped[str] = mapped_column(ForeignKey("company_entities.id", ondelete="CASCADE"), index=True)




class JobMatchShortlist(Base):
    """Saved, evidence-backed candidate match for a local job shortlist."""
    __tablename__ = "job_match_shortlist"
    __table_args__ = (
        UniqueConstraint("shortlist_id", "resume_id", name="uq_job_match_shortlist_candidate"),
        Index("ix_job_match_shortlist_created_at", "created_at"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid4()))
    shortlist_id: Mapped[str] = mapped_column(String(36), index=True)
    job_title: Mapped[str] = mapped_column(String(255))
    job_description: Mapped[str] = mapped_column(Text)
    resume_id: Mapped[str] = mapped_column(ForeignKey("resumes.id", ondelete="CASCADE"), index=True)
    score: Mapped[int] = mapped_column(Integer)
    matched_requirements: Mapped[list] = mapped_column(JSON, default=list)
    missing_requirements: Mapped[list] = mapped_column(JSON, default=list)
    evidence: Mapped[list] = mapped_column(JSON, default=list)
    uncertainties: Mapped[list] = mapped_column(JSON, default=list)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now_utc)


class Conversation(Base):
    __tablename__ = "conversations"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid4()))
    title: Mapped[str] = mapped_column(String(255), default="New conversation")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now_utc)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now_utc, index=True)
    messages: Mapped[list["ConversationMessage"]] = relationship(
        back_populates="conversation", cascade="all, delete-orphan", order_by="ConversationMessage.sequence"
    )


class ConversationMessage(Base):
    __tablename__ = "conversation_messages"
    __table_args__ = (UniqueConstraint("conversation_id", "sequence", name="uq_conversation_message_sequence"),)

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid4()))
    conversation_id: Mapped[str] = mapped_column(ForeignKey("conversations.id", ondelete="CASCADE"), index=True)
    sequence: Mapped[int] = mapped_column(Integer)
    role: Mapped[str] = mapped_column(String(16))
    content: Mapped[str] = mapped_column(Text)
    context_data: Mapped[dict] = mapped_column("context_data", JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now_utc)
    conversation: Mapped[Conversation] = relationship(back_populates="messages")
