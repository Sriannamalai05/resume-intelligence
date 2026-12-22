-- Apply after 0002_candidate_name.sql. Existing indexed records remain hidden until
-- the identity backfill/reindex script confirms their Qdrant payloads are current.
ALTER TABLE public.resumes ADD COLUMN IF NOT EXISTS candidate_id VARCHAR(36);
ALTER TABLE public.resumes ADD COLUMN IF NOT EXISTS tenant_id VARCHAR(120);
ALTER TABLE public.resumes ADD COLUMN IF NOT EXISTS name_normalized VARCHAR(255);
ALTER TABLE public.resumes ADD COLUMN IF NOT EXISTS extracted_fields JSON NOT NULL DEFAULT '{}'::json;
ALTER TABLE public.resumes ADD COLUMN IF NOT EXISTS name_tokens JSON NOT NULL DEFAULT '[]'::json;
ALTER TABLE public.resumes ADD COLUMN IF NOT EXISTS name_aliases JSON NOT NULL DEFAULT '[]'::json;
ALTER TABLE public.resumes ADD COLUMN IF NOT EXISTS needs_review BOOLEAN NOT NULL DEFAULT FALSE;
ALTER TABLE public.resumes ADD COLUMN IF NOT EXISTS text_extracted_status VARCHAR(16) NOT NULL DEFAULT 'pending';
ALTER TABLE public.resumes ADD COLUMN IF NOT EXISTS fields_extracted_status VARCHAR(16) NOT NULL DEFAULT 'pending';
ALTER TABLE public.resumes ADD COLUMN IF NOT EXISTS embedded_status VARCHAR(16) NOT NULL DEFAULT 'pending';
ALTER TABLE public.resumes ADD COLUMN IF NOT EXISTS qdrant_synced_status VARCHAR(16) NOT NULL DEFAULT 'pending';
ALTER TABLE public.resumes ADD COLUMN IF NOT EXISTS stage_errors JSON NOT NULL DEFAULT '{}'::json;
ALTER TABLE public.resumes ADD COLUMN IF NOT EXISTS text_extracted_at TIMESTAMPTZ;
ALTER TABLE public.resumes ADD COLUMN IF NOT EXISTS fields_extracted_at TIMESTAMPTZ;
ALTER TABLE public.resumes ADD COLUMN IF NOT EXISTS embedded_at TIMESTAMPTZ;
ALTER TABLE public.resumes ADD COLUMN IF NOT EXISTS qdrant_synced_at TIMESTAMPTZ;
ALTER TABLE public.resumes ADD COLUMN IF NOT EXISTS searchable BOOLEAN NOT NULL DEFAULT FALSE;

UPDATE public.resumes SET candidate_id = id WHERE candidate_id IS NULL;
UPDATE public.resumes
SET text_extracted_status = CASE WHEN COALESCE(extracted_text, '') <> '' THEN 'done' ELSE 'pending' END,
    fields_extracted_status = CASE WHEN COALESCE(extracted_text, '') <> '' THEN 'done' ELSE 'pending' END,
    embedded_status = CASE WHEN status = 'indexed' THEN 'done' ELSE 'pending' END,
    qdrant_synced_status = 'pending',
    searchable = FALSE;

ALTER TABLE public.resumes ALTER COLUMN candidate_id SET NOT NULL;
ALTER TABLE public.resumes DROP CONSTRAINT IF EXISTS uq_resumes_sha256;
CREATE UNIQUE INDEX IF NOT EXISTS uq_resumes_sha256_local
    ON public.resumes (sha256) WHERE tenant_id IS NULL;
CREATE UNIQUE INDEX IF NOT EXISTS uq_resumes_tenant_sha256
    ON public.resumes (tenant_id, sha256) WHERE tenant_id IS NOT NULL;
CREATE UNIQUE INDEX IF NOT EXISTS uq_resumes_candidate_id ON public.resumes (candidate_id);
CREATE INDEX IF NOT EXISTS ix_resumes_tenant_id ON public.resumes (tenant_id);
CREATE INDEX IF NOT EXISTS ix_resumes_name_normalized ON public.resumes (name_normalized);
CREATE INDEX IF NOT EXISTS ix_resumes_searchable ON public.resumes (searchable);
CREATE EXTENSION IF NOT EXISTS pg_trgm;
CREATE INDEX IF NOT EXISTS ix_resumes_name_normalized_trgm
    ON public.resumes USING GIN (name_normalized gin_trgm_ops);
