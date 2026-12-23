import os
from typing import Any

from dotenv import load_dotenv


def get_database_url() -> str:
    load_dotenv()
    return os.getenv(
        "DATABASE_URL",
        "postgresql://icp:icp_secret@localhost:5432/icp_meetings",
    ).strip()


def _connect() -> Any:
    try:
        import psycopg
    except ImportError as exc:
        raise RuntimeError(
            "psycopg is required for PostgreSQL access. Install 'psycopg[binary]'."
        ) from exc

    return psycopg.connect(get_database_url())


def ensure_tables() -> None:
    """Ensure pgvector extension and required tables exist."""
    ddl = """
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

    CREATE TABLE IF NOT EXISTS meeting_minute_embeddings (
        id BIGSERIAL PRIMARY KEY,
        meeting_id VARCHAR(128) NOT NULL UNIQUE,
        content TEXT NOT NULL,
        embedding vector(768) NOT NULL,
        updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
    );
    """
    with _connect() as conn:
        with conn.cursor() as cur:
            cur.execute(ddl)
        conn.commit()


def insert_feedback_sample(
    meeting_id: str,
    segment_id: str,
    audio_chunk_path: str,
    original_text: str,
    corrected_text: str,
    speaker_id: str,
) -> int:
    """Insert a secretary-corrected transcript pair for periodic LoRA retraining."""
    ensure_tables()
    query = """
    INSERT INTO feedback_samples (
        meeting_id, segment_id, audio_chunk_path, original_text, corrected_text, speaker_id
    )
    VALUES (%s, %s, %s, %s, %s, %s)
    RETURNING id;
    """
    with _connect() as conn:
        with conn.cursor() as cur:
            cur.execute(
                query,
                (
                    meeting_id,
                    segment_id,
                    audio_chunk_path,
                    original_text,
                    corrected_text,
                    speaker_id,
                ),
            )
            row = cur.fetchone()
        conn.commit()
    return int(row[0]) if row else 0


def fetch_feedback_samples_for_lora() -> list[dict[str, str]]:
    """Fetch feedback samples formatted for LoRA manifest/JSONL export."""
    ensure_tables()
    query = """
    SELECT audio_chunk_path, corrected_text, original_text, speaker_id, meeting_id, segment_id
    FROM feedback_samples
    ORDER BY id ASC;
    """
    with _connect() as conn:
        with conn.cursor() as cur:
            cur.execute(query)
            rows = cur.fetchall()

    return [
        {
            "audio_filepath": str(row[0]),
            "text": str(row[1]),
            "original_text": str(row[2]),
            "speaker_id": str(row[3]),
            "meeting_id": str(row[4]),
            "segment_id": str(row[5]),
        }
        for row in rows
    ]


def upsert_meeting_embedding(
    meeting_id: str,
    content: str,
    embedding: list[float],
) -> None:
    """Insert or update approved meeting minutes embedding in pgvector."""
    ensure_tables()
    vector_literal = "[" + ",".join(f"{val:.8f}" for val in embedding) + "]"
    query = """
    INSERT INTO meeting_minute_embeddings (meeting_id, content, embedding, updated_at)
    VALUES (%s, %s, %s::vector, NOW())
    ON CONFLICT (meeting_id)
    DO UPDATE SET
        content = EXCLUDED.content,
        embedding = EXCLUDED.embedding,
        updated_at = NOW();
    """
    with _connect() as conn:
        with conn.cursor() as cur:
            cur.execute(query, (meeting_id, content, vector_literal))
        conn.commit()
