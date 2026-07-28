"""
Centralized, environment-driven configuration.
All tunables live here so the rest of the app never reads os.environ directly.
"""
from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # App
    APP_NAME: str = "AI Research & Knowledge Assistant"
    ENVIRONMENT: str = "development"
    LOG_LEVEL: str = "INFO"
    API_V1_PREFIX: str = "/api/v1"

    # Database
    DATABASE_URL: str = "sqlite:///./data/app.db"

    # Vector store
    CHROMA_PERSIST_DIR: str = "./data/chroma"
    CHROMA_COLLECTION_NAME: str = "research_documents"

    # Embeddings
    EMBEDDING_PROVIDER: str = "sentence-transformers"  # or "openai"
    EMBEDDING_MODEL: str = "all-MiniLM-L6-v2"
    OPENAI_EMBEDDING_MODEL: str = "text-embedding-3-small"

    # LLM
    LLM_PROVIDER: str = "anthropic"  # or "openai"
    OPENAI_API_KEY: str = ""
    OPENAI_CHAT_MODEL: str = "gpt-4o-mini"
    ANTHROPIC_API_KEY: str = ""
    ANTHROPIC_MODEL: str = "claude-sonnet-4-6"

    # Chunking
    CHUNK_SIZE: int = 800
    CHUNK_OVERLAP: int = 120

    # Retrieval
    TOP_K: int = 5
    HYBRID_ALPHA: float = 0.5  # weight given to semantic score in hybrid search

    # Classifier
    CLASSIFIER_MODEL_DIR: str = "./ml/saved_model"
    CLASSIFIER_CONFIDENCE_THRESHOLD: float = 0.5

    # Uploads
    UPLOAD_DIR: str = "./data/uploads"
    MAX_UPLOAD_MB: int = 25


@lru_cache
def get_settings() -> Settings:
    return Settings()
