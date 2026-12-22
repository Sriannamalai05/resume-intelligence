CREATE TABLE IF NOT EXISTS public.job_match_shortlist (
    id VARCHAR(36) PRIMARY KEY,
    shortlist_id VARCHAR(36) NOT NULL,
    job_title VARCHAR(255) NOT NULL,
    job_description TEXT NOT NULL,
    resume_id VARCHAR(36) NOT NULL REFERENCES public.resumes(id) ON DELETE CASCADE,
    score INTEGER NOT NULL,
    matched_requirements JSON NOT NULL DEFAULT '[]'::json,
    missing_requirements JSON NOT NULL DEFAULT '[]'::json,
    evidence JSON NOT NULL DEFAULT '[]'::json,
    uncertainties JSON NOT NULL DEFAULT '[]'::json,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT uq_job_match_shortlist_candidate UNIQUE (shortlist_id, resume_id)
);
CREATE INDEX IF NOT EXISTS ix_job_match_shortlist_shortlist_id
    ON public.job_match_shortlist(shortlist_id);
CREATE INDEX IF NOT EXISTS ix_job_match_shortlist_resume_id
    ON public.job_match_shortlist(resume_id);
CREATE INDEX IF NOT EXISTS ix_job_match_shortlist_created_at
    ON public.job_match_shortlist(created_at);
