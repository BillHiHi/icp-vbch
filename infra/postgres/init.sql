CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS feedback_samples (
    id BIGSERIAL PRIMARY KEY,
    meeting_id VARCHAR(128) NOT NULL,
    segment_id VARCHAR(128) NOT NULL,
    audio_chunk_path TEXT NOT NULL DEFAULT '',
    original_text TEXT NOT NULL,
    corrected_text TEXT NOT NULL,
    speaker_id VARCHAR(128) NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_feedback_samples_meeting_id
    ON feedback_samples (meeting_id);

CREATE TABLE IF NOT EXISTS meeting_minute_embeddings (
    id BIGSERIAL PRIMARY KEY,
    meeting_id VARCHAR(128) NOT NULL UNIQUE,
    content TEXT NOT NULL,
    embedding vector(768) NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_meeting_minute_embeddings_hnsw
    ON meeting_minute_embeddings
    USING hnsw (embedding vector_cosine_ops);

CREATE TABLE IF NOT EXISTS speaker_profiles (
    id UUID PRIMARY KEY,
    full_name TEXT NOT NULL,
    department TEXT NOT NULL DEFAULT '',
    default_region TEXT NOT NULL DEFAULT '',
    voice_embedding vector(192) NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_speaker_profiles_hnsw
    ON speaker_profiles
    USING hnsw (voice_embedding vector_cosine_ops);
