-- Phase 2: additive metadata and evidence-backed candidate entities.
-- Apply after 0003_candidate_identity_pipeline.sql. Existing resume rows/files
-- are not rewritten by this migration; they are processed later in a reviewed pilot.
CREATE EXTENSION IF NOT EXISTS pg_trgm;

ALTER TABLE public.resumes
    ADD COLUMN IF NOT EXISTS extraction_method VARCHAR(80),
    ADD COLUMN IF NOT EXISTS extraction_page_count INTEGER,
    ADD COLUMN IF NOT EXISTS extraction_text_length INTEGER NOT NULL DEFAULT 0,
    ADD COLUMN IF NOT EXISTS extraction_text_quality DOUBLE PRECISION,
    ADD COLUMN IF NOT EXISTS extraction_status VARCHAR(32) NOT NULL DEFAULT 'pending',
    ADD COLUMN IF NOT EXISTS extraction_flags JSON NOT NULL DEFAULT '[]'::json,
    ADD COLUMN IF NOT EXISTS retry_count INTEGER NOT NULL DEFAULT 0;

CREATE TABLE IF NOT EXISTS public.candidates (
    id VARCHAR(36) PRIMARY KEY,
    tenant_id VARCHAR(120),
    resume_id VARCHAR(36) NOT NULL UNIQUE REFERENCES public.resumes(id) ON DELETE CASCADE,
    file_hash VARCHAR(64) NOT NULL,
    full_name VARCHAR(255) NOT NULL,
    name_normalized VARCHAR(255) NOT NULL,
    name_tokens JSON NOT NULL DEFAULT '[]'::json,
    name_aliases JSON NOT NULL DEFAULT '[]'::json,
    source_filename VARCHAR(255) NOT NULL,
    location VARCHAR(255),
    email VARCHAR(320),
    phone VARCHAR(80),
    needs_review BOOLEAN NOT NULL DEFAULT FALSE,
    extraction_model VARCHAR(120),
    prompt_version VARCHAR(80),
    total_experience_years DOUBLE PRECISION,
    stated_total_experience VARCHAR(120)
);
CREATE UNIQUE INDEX IF NOT EXISTS uq_candidates_file_hash_local
    ON public.candidates(file_hash) WHERE tenant_id IS NULL;
CREATE UNIQUE INDEX IF NOT EXISTS uq_candidates_tenant_file_hash
    ON public.candidates(tenant_id, file_hash) WHERE tenant_id IS NOT NULL;
CREATE INDEX IF NOT EXISTS ix_candidates_tenant_id ON public.candidates(tenant_id);
CREATE INDEX IF NOT EXISTS ix_candidates_name_trgm
    ON public.candidates USING GIN(name_normalized gin_trgm_ops);
CREATE INDEX IF NOT EXISTS ix_candidates_name_fts
    ON public.candidates USING GIN(to_tsvector('simple', coalesce(full_name, '')));
CREATE INDEX IF NOT EXISTS ix_candidates_needs_review ON public.candidates(needs_review);

CREATE TABLE IF NOT EXISTS public.skill_aliases (
    alias_normalized VARCHAR(255) PRIMARY KEY,
    normalized_name VARCHAR(255) NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_skill_aliases_normalized_name ON public.skill_aliases(normalized_name);
INSERT INTO public.skill_aliases(alias_normalized, normalized_name) VALUES
    ('js', 'JavaScript'), ('javascript', 'JavaScript'), ('py', 'Python'),
    ('postgres', 'PostgreSQL'), ('postgresql', 'PostgreSQL')
ON CONFLICT (alias_normalized) DO NOTHING;

CREATE TABLE IF NOT EXISTS public.company_entities (
    id VARCHAR(36) PRIMARY KEY,
    canonical_name VARCHAR(255) NOT NULL UNIQUE,
    parent_entity_id VARCHAR(36) REFERENCES public.company_entities(id) ON DELETE SET NULL
);
CREATE INDEX IF NOT EXISTS ix_company_entities_parent ON public.company_entities(parent_entity_id);
CREATE TABLE IF NOT EXISTS public.company_aliases (
    alias_normalized VARCHAR(255) PRIMARY KEY,
    entity_id VARCHAR(36) NOT NULL REFERENCES public.company_entities(id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS ix_company_aliases_entity_id ON public.company_aliases(entity_id);

CREATE TABLE IF NOT EXISTS public.candidate_experience (
    id VARCHAR(36) PRIMARY KEY,
    candidate_id VARCHAR(36) NOT NULL REFERENCES public.candidates(id) ON DELETE CASCADE,
    tenant_id VARCHAR(120),
    company_name VARCHAR(255), company_name_normalized VARCHAR(255), job_title VARCHAR(255),
    start_date VARCHAR(80), end_date VARCHAR(80), location VARCHAR(255),
    responsibilities JSON NOT NULL DEFAULT '[]'::json,
    internship BOOLEAN NOT NULL DEFAULT FALSE,
    payload JSON NOT NULL DEFAULT '{}'::json,
    evidence_text TEXT,
    confidence VARCHAR(16) NOT NULL DEFAULT 'low' CHECK(confidence IN ('high','medium','low'))
);
CREATE INDEX IF NOT EXISTS ix_candidate_experience_candidate ON public.candidate_experience(candidate_id, tenant_id);
CREATE INDEX IF NOT EXISTS ix_candidate_experience_company_trgm ON public.candidate_experience USING GIN(company_name gin_trgm_ops);
CREATE INDEX IF NOT EXISTS ix_candidate_experience_company_normalized ON public.candidate_experience(company_name_normalized);
CREATE INDEX IF NOT EXISTS ix_candidate_experience_company_fts ON public.candidate_experience USING GIN(to_tsvector('simple', coalesce(company_name, '')));

CREATE TABLE IF NOT EXISTS public.candidate_education (
    id VARCHAR(36) PRIMARY KEY,
    candidate_id VARCHAR(36) NOT NULL REFERENCES public.candidates(id) ON DELETE CASCADE,
    tenant_id VARCHAR(120), level VARCHAR(40), institution_name VARCHAR(255),
    board_or_university VARCHAR(255), degree VARCHAR(255), specialization VARCHAR(255),
    graduation_year INTEGER, cgpa_value DOUBLE PRECISION, cgpa_scale DOUBLE PRECISION,
    percentage_value DOUBLE PRECISION, marks_obtained DOUBLE PRECISION, marks_maximum DOUBLE PRECISION,
    original_text_value TEXT, payload JSON NOT NULL DEFAULT '{}'::json,
    evidence_text TEXT,
    confidence VARCHAR(16) NOT NULL DEFAULT 'low' CHECK(confidence IN ('high','medium','low')),
    CHECK(cgpa_value IS NULL OR ((cgpa_scale = 10 AND cgpa_value BETWEEN 0 AND 10) OR (cgpa_scale = 4 AND cgpa_value BETWEEN 0 AND 4))),
    CHECK(percentage_value IS NULL OR percentage_value BETWEEN 0 AND 100),
    CHECK(marks_obtained IS NULL OR marks_obtained >= 0),
    CHECK(marks_maximum IS NULL OR marks_maximum >= 0),
    CHECK(marks_obtained IS NULL OR marks_maximum IS NULL OR marks_obtained <= marks_maximum)
);
CREATE INDEX IF NOT EXISTS ix_candidate_education_candidate ON public.candidate_education(candidate_id, tenant_id);
CREATE INDEX IF NOT EXISTS ix_candidate_education_institution_trgm ON public.candidate_education USING GIN(institution_name gin_trgm_ops);
CREATE INDEX IF NOT EXISTS ix_candidate_education_institution_fts ON public.candidate_education USING GIN(to_tsvector('simple', coalesce(institution_name, '')));

CREATE TABLE IF NOT EXISTS public.candidate_skills (
    id VARCHAR(36) PRIMARY KEY,
    candidate_id VARCHAR(36) NOT NULL REFERENCES public.candidates(id) ON DELETE CASCADE,
    tenant_id VARCHAR(120), original_text VARCHAR(255), normalized_name VARCHAR(255), category VARCHAR(120),
    payload JSON NOT NULL DEFAULT '{}'::json, evidence_text TEXT,
    confidence VARCHAR(16) NOT NULL DEFAULT 'low' CHECK(confidence IN ('high','medium','low'))
);
CREATE INDEX IF NOT EXISTS ix_candidate_skills_candidate ON public.candidate_skills(candidate_id, tenant_id);
CREATE INDEX IF NOT EXISTS ix_candidate_skills_name_trgm ON public.candidate_skills USING GIN(normalized_name gin_trgm_ops);
CREATE INDEX IF NOT EXISTS ix_candidate_skills_name_fts ON public.candidate_skills USING GIN(to_tsvector('simple', coalesce(normalized_name, '')));

CREATE TABLE IF NOT EXISTS public.candidate_projects (
    id VARCHAR(36) PRIMARY KEY,
    candidate_id VARCHAR(36) NOT NULL REFERENCES public.candidates(id) ON DELETE CASCADE,
    tenant_id VARCHAR(120), project_name VARCHAR(255), description TEXT,
    technologies JSON NOT NULL DEFAULT '[]'::json, role VARCHAR(255), domain VARCHAR(255),
    payload JSON NOT NULL DEFAULT '{}'::json, evidence_text TEXT,
    confidence VARCHAR(16) NOT NULL DEFAULT 'low' CHECK(confidence IN ('high','medium','low'))
);
CREATE INDEX IF NOT EXISTS ix_candidate_projects_candidate ON public.candidate_projects(candidate_id, tenant_id);
CREATE INDEX IF NOT EXISTS ix_candidate_projects_name_trgm ON public.candidate_projects USING GIN(project_name gin_trgm_ops);
CREATE INDEX IF NOT EXISTS ix_candidate_projects_name_fts ON public.candidate_projects USING GIN(to_tsvector('simple', coalesce(project_name, '')));

CREATE TABLE IF NOT EXISTS public.candidate_certifications (
    id VARCHAR(36) PRIMARY KEY,
    candidate_id VARCHAR(36) NOT NULL REFERENCES public.candidates(id) ON DELETE CASCADE,
    tenant_id VARCHAR(120), certificate_name VARCHAR(255), issuing_organization VARCHAR(255),
    date VARCHAR(80), credential_id VARCHAR(255), payload JSON NOT NULL DEFAULT '{}'::json,
    evidence_text TEXT,
    confidence VARCHAR(16) NOT NULL DEFAULT 'low' CHECK(confidence IN ('high','medium','low'))
);
CREATE INDEX IF NOT EXISTS ix_candidate_certifications_candidate ON public.candidate_certifications(candidate_id, tenant_id);
CREATE INDEX IF NOT EXISTS ix_candidate_certifications_name_trgm ON public.candidate_certifications USING GIN(certificate_name gin_trgm_ops);
CREATE INDEX IF NOT EXISTS ix_candidate_certifications_name_fts ON public.candidate_certifications USING GIN(to_tsvector('simple', coalesce(certificate_name, '')));
