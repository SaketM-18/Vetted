import hashlib
import logging
import numpy as np
from typing import List
from src.config import settings

logger = logging.getLogger(__name__)


def _is_real_key(val: str) -> bool:
    v = (val or "").strip()
    return bool(v and len(v) > 10 and "your_" not in v.lower() and "here" not in v.lower())


def _l2_normalize(vec: List[float]) -> List[float]:
    arr = np.array(vec, dtype=np.float32)
    norm = float(np.linalg.norm(arr))
    if norm > 0:
        arr /= norm
    return arr.tolist()


def _generate_local_embedding(text: str, dim: int = 1536) -> List[float]:
    """
    Deterministic pseudo-semantic dense vector generator for offline/local development.
    Uses MD5 feature hashing with sign projection and L2 normalization.
    """
    words = text.lower().split()
    vec = np.zeros(dim, dtype=np.float32)

    if not words:
        return vec.tolist()

    for word in words:
        h = int(hashlib.md5(word.encode("utf-8")).hexdigest(), 16)
        idx = h % dim
        sign = 1.0 if (h >> 32) % 2 == 0 else -1.0
        vec[idx] += sign

    norm = np.linalg.norm(vec)
    if norm > 0:
        vec /= norm
    return vec.tolist()


def get_embedding(text: str) -> List[float]:
    """Generates a 1536-dim dense vector using OpenAI, Gemini (gemini-embedding-001), or local fallback."""
    cleaned = (text or "").strip()[:8000]
    if not cleaned:
        return [0.0] * settings.EMBEDDING_DIM

    if _is_real_key(settings.OPENAI_API_KEY) and settings.OPENAI_API_KEY.strip().startswith("sk-"):
        try:
            from openai import OpenAI
            client = OpenAI(api_key=settings.OPENAI_API_KEY.strip())
            resp = client.embeddings.create(
                model=settings.EMBEDDING_MODEL,
                input=cleaned,
            )
            return _l2_normalize(resp.data[0].embedding)
        except Exception as e:
            logger.warning(f"OpenAI embedding failed ({e}), trying next provider.")

    if _is_real_key(settings.GEMINI_API_KEY):
        try:
            from google import genai
            from google.genai import types
            client = genai.Client(api_key=settings.GEMINI_API_KEY.strip())
            resp = client.models.embed_content(
                model="gemini-embedding-001",
                contents=[cleaned],
                config=types.EmbedContentConfig(output_dimensionality=settings.EMBEDDING_DIM),
            )
            return _l2_normalize(resp.embeddings[0].values)
        except Exception as e:
            logger.warning(f"Gemini embedding failed ({e}), falling back to local projector.")

    return _generate_local_embedding(cleaned, settings.EMBEDDING_DIM)


def get_embeddings_batch(texts: List[str], batch_size: int = 80) -> List[List[float]]:
    """Batch embedding generation using OpenAI, Gemini (gemini-embedding-001), or local fallback."""
    if not texts:
        return []
    cleaned = [(t or "").strip()[:4000] or "job listing" for t in texts]

    if _is_real_key(settings.OPENAI_API_KEY) and settings.OPENAI_API_KEY.strip().startswith("sk-"):
        try:
            from openai import OpenAI
            client = OpenAI(api_key=settings.OPENAI_API_KEY.strip())
            out: List[List[float]] = []
            for i in range(0, len(cleaned), batch_size):
                resp = client.embeddings.create(
                    model=settings.EMBEDDING_MODEL,
                    input=cleaned[i:i + batch_size],
                )
                out.extend(_l2_normalize(d.embedding) for d in resp.data)
            return out
        except Exception as e:
            logger.warning(f"OpenAI batch embedding failed ({e}), trying next provider.")

    if _is_real_key(settings.GEMINI_API_KEY):
        try:
            from google import genai
            from google.genai import types
            client = genai.Client(api_key=settings.GEMINI_API_KEY.strip())
            out = []
            for i in range(0, len(cleaned), batch_size):
                chunk = cleaned[i:i + batch_size]
                resp = client.models.embed_content(
                    model="gemini-embedding-001",
                    contents=chunk,
                    config=types.EmbedContentConfig(output_dimensionality=settings.EMBEDDING_DIM),
                )
                out.extend(_l2_normalize(e.values) for e in resp.embeddings)
            return out
        except Exception as e:
            logger.warning(f"Gemini batch embedding failed ({e}), using local projector.")

    return [_generate_local_embedding(t, settings.EMBEDDING_DIM) for t in cleaned]
