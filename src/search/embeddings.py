import hashlib
import logging
import numpy as np
from typing import List
from src.config import settings

logger = logging.getLogger(__name__)


def _generate_local_embedding(text: str, dim: int = 1536) -> List[float]:
    """
    Deterministic pseudo-semantic dense vector generator for offline/local development.
    Uses MurmurHash/MD5 feature hashing with sign projection and L2 normalization.
    """
    words = text.lower().split()
    vec = np.zeros(dim, dtype=np.float32)
    
    if not words:
        return vec.tolist()

    for word in words:
        # MD5 token hash
        h = int(hashlib.md5(word.encode("utf-8")).hexdigest(), 16)
        idx = h % dim
        sign = 1.0 if (h >> 32) % 2 == 0 else -1.0
        vec[idx] += sign

    # L2 normalize
    norm = np.linalg.norm(vec)
    if norm > 0:
        vec /= norm
    return vec.tolist()


def get_embedding(text: str) -> List[float]:
    """Generates dense vector for a given text using OpenAI or local fallback."""
    if settings.OPENAI_API_KEY and settings.OPENAI_API_KEY.startswith("sk-"):
        try:
            from openai import OpenAI
            client = OpenAI(api_key=settings.OPENAI_API_KEY)
            resp = client.embeddings.create(
                model=settings.EMBEDDING_MODEL,
                input=text[:8000]
            )
            return resp.data[0].embedding
        except Exception as e:
            logger.warning(f"OpenAI embedding generation failed ({e}), falling back to local projector.")
            return _generate_local_embedding(text, settings.EMBEDDING_DIM)
    else:
        return _generate_local_embedding(text, settings.EMBEDDING_DIM)


def get_embeddings_batch(texts: List[str]) -> List[List[float]]:
    """Batch embedding generation."""
    if settings.OPENAI_API_KEY and settings.OPENAI_API_KEY.startswith("sk-"):
        try:
            from openai import OpenAI
            client = OpenAI(api_key=settings.OPENAI_API_KEY)
            resp = client.embeddings.create(
                model=settings.EMBEDDING_MODEL,
                input=[t[:8000] for t in texts]
            )
            return [d.embedding for d in resp.data]
        except Exception as e:
            logger.warning(f"OpenAI batch embedding failed ({e}), using local projector.")
            return [_generate_local_embedding(t, settings.EMBEDDING_DIM) for t in texts]
    else:
        return [_generate_local_embedding(t, settings.EMBEDDING_DIM) for t in texts]
