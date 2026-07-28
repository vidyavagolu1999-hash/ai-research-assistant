"""
Embedding provider abstraction.

Two backends are supported behind one interface so the rest of the app
never cares which one is active:
  - "sentence-transformers": local, free, no API key (default -> works out
    of the box for grading/demo purposes).
  - "openai": higher-quality hosted embeddings, used if EMBEDDING_PROVIDER=openai
    and OPENAI_API_KEY is set.

The model is loaded lazily and cached (module-level singleton) so it is
only loaded once per process, not once per request.
"""
from functools import lru_cache
from typing import List

from app.core.config import get_settings
from app.utils.logger import get_logger

logger = get_logger(__name__)
settings = get_settings()


class EmbeddingService:
    def __init__(self):
        self.provider = settings.EMBEDDING_PROVIDER
        self._st_model = None
        self._openai_client = None

    def _load_sentence_transformer(self):
        if self._st_model is None:
            from sentence_transformers import SentenceTransformer
            logger.info("Loading sentence-transformers model '{}'", settings.EMBEDDING_MODEL)
            self._st_model = SentenceTransformer(settings.EMBEDDING_MODEL)
        return self._st_model

    def _load_openai_client(self):
        if self._openai_client is None:
            from openai import OpenAI
            self._openai_client = OpenAI(api_key=settings.OPENAI_API_KEY)
        return self._openai_client

    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        if not texts:
            return []
        if self.provider == "openai":
            client = self._load_openai_client()
            resp = client.embeddings.create(model=settings.OPENAI_EMBEDDING_MODEL, input=texts)
            return [d.embedding for d in resp.data]

        model = self._load_sentence_transformer()
        vectors = model.encode(texts, show_progress_bar=False, normalize_embeddings=True)
        return [v.tolist() for v in vectors]

    def embed_query(self, query: str) -> List[float]:
        return self.embed_texts([query])[0]


@lru_cache
def get_embedding_service() -> EmbeddingService:
    return EmbeddingService()
