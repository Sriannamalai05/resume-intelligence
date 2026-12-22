-- Apply to existing PostgreSQL databases before deploying the candidate-name code.
ALTER TABLE resumes ADD COLUMN IF NOT EXISTS candidate_name VARCHAR(255);
CREATE INDEX IF NOT EXISTS ix_resumes_candidate_name ON resumes (candidate_name);
