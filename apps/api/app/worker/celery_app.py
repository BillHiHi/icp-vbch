import json
import os
import urllib.request

from celery import Celery
from dotenv import load_dotenv

from app.db.postgres import upsert_meeting_embedding
from app.services.llm_postprocess.refiner import _ensure_on_premise_url

load_dotenv()

REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0").strip()

celery_app = Celery(
    "icp_meetings_worker",
    broker=REDIS_URL,
    backend=REDIS_URL,
)
celery_app.conf.task_serializer = "json"
celery_app.conf.result_serializer = "json"
celery_app.conf.accept_content = ["json"]


def _generate_local_ollama_embedding(text: str) -> list[float]:
    base_url = _ensure_on_premise_url(
        os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    )
    embed_model = os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text").strip()
    endpoint = f"{base_url.rstrip('/')}/api/embeddings"
    payload = json.dumps({"model": embed_model, "prompt": text}).encode("utf-8")
    req = urllib.request.Request(
        endpoint,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60.0) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    embedding = data.get("embedding")
    if not isinstance(embedding, list) or not embedding:
        raise RuntimeError("Local Ollama returned empty embedding vector.")
    return [float(x) for x in embedding]


@celery_app.task(name="index_meeting_minutes_task")
def index_meeting_minutes_task(meeting_id: str, content: str) -> str:
    """Background task: embed approved meeting minutes via local Ollama and store in pgvector."""
    embedding = _generate_local_ollama_embedding(content)
    upsert_meeting_embedding(meeting_id=meeting_id, content=content, embedding=embedding)
    return meeting_id
