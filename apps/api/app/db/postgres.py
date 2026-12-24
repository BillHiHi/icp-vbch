import os
from typing import Any
import uuid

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

    CREATE TABLE IF NOT EXISTS speaker_profiles (
        id UUID PRIMARY KEY,
        full_name TEXT NOT NULL,
        department TEXT NOT NULL DEFAULT '',
        default_region TEXT NOT NULL DEFAULT '',
        voice_embedding vector(192) NOT NULL,
        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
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


def _to_vector_literal(embedding: list[float]) -> str:
    return "[" + ",".join(f"{val:.8f}" for val in embedding) + "]"


def upsert_meeting_embedding(
    meeting_id: str,
    content: str,
    embedding: list[float],
) -> None:
    """Insert or update approved meeting minutes embedding in pgvector."""
    ensure_tables()
    vector_literal = _to_vector_literal(embedding)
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


def upsert_speaker_profile(
    full_name: str,
    department: str,
    default_region: str,
    embedding: list[float],
) -> str:
    """Insert or update a speaker voiceprint profile (192-d vector) in pgvector."""
    ensure_tables()
    vector_literal = _to_vector_literal(embedding)

    find_query = """
    SELECT id FROM speaker_profiles
    WHERE full_name = %s AND department = %s
    LIMIT 1;
    """
    update_query = """
    UPDATE speaker_profiles
    SET default_region = %s,
        voice_embedding = %s::vector
    WHERE id = %s;
    """
    insert_query = """
    INSERT INTO speaker_profiles (id, full_name, department, default_region, voice_embedding)
    VALUES (%s, %s, %s, %s, %s::vector);
    """

    with _connect() as conn:
        with conn.cursor() as cur:
            cur.execute(find_query, (full_name, department))
            existing = cur.fetchone()
            if existing:
                speaker_id = str(existing[0])
                cur.execute(update_query, (default_region, vector_literal, speaker_id))
            else:
                speaker_id = str(uuid.uuid4())
                cur.execute(
                    insert_query,
                    (speaker_id, full_name, department, default_region, vector_literal),
                )
        conn.commit()
    return speaker_id


def match_speaker_by_embedding(
    embedding: list[float],
    threshold: float = 0.75,
) -> dict[str, Any] | None:
    """Find the closest speaker profile by pgvector cosine distance (<=>) above threshold."""
    ensure_tables()
    vector_literal = _to_vector_literal(embedding)
    query = """
    SELECT
        id::text,
        full_name,
        department,
        default_region,
        1 - (voice_embedding <=> %s::vector) AS similarity
    FROM speaker_profiles
    ORDER BY voice_embedding <=> %s::vector ASC
    LIMIT 1;
    """
    with _connect() as conn:
        with conn.cursor() as cur:
            cur.execute(query, (vector_literal, vector_literal))
            row = cur.fetchone()

    if not row:
        return None

    similarity = float(row[4])
    if similarity < threshold:
        return None

    return {
        "id": str(row[0]),
        "full_name": str(row[1]),
        "department": str(row[2]),
        "default_region": str(row[3]),
        "similarity": round(similarity, 4),
    }
