from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT_DIR = Path(__file__).resolve().parents[2]
BACKEND_DIR = ROOT_DIR / "backend"
DATA_DIR = BACKEND_DIR / "data"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ROOT_DIR / ".env", extra="ignore")

    postgres_db: str = "ayurevidence"
    postgres_user: str = "ayur"
    postgres_password: str = "ayur_dev_pw"
    postgres_host: str = "localhost"
    postgres_port: int = 5432

    qdrant_url: str = "http://localhost:6333"
    qdrant_collection: str = "evidence_passages"

    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: str = "ayur_dev_pw"

    llm_provider: str = "offline"  # groq | gemini | offline
    groq_api_key: str = ""
    groq_model: str = "openai/gpt-oss-20b"               # synthesis (llama-3.1-8b-instant was retired by Groq)
    groq_verifier_model: str = "openai/gpt-oss-120b"     # independent verifier: a different, larger model
    gemini_api_key: str = ""
    gemini_model: str = "gemini-2.0-flash"

    embed_model: str = "BAAI/bge-small-en-v1.5"
    rerank_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"

    openfda_api_key: str = ""
    ncbi_email: str = ""
    ncbi_api_key: str = ""

    index_batch_size: int = 128  # passages per Qdrant indexing batch (embedding is CPU-bound; keep RAM bounded)
    embed_batch_size: int = 16   # texts per ONNX forward pass

    retrieval_top_k: int = 8
    max_verifier_retries: int = 1

    @property
    def database_url(self) -> str:
        return (
            f"postgresql+psycopg://{self.postgres_user}:{self.postgres_password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )


@lru_cache
def get_settings() -> Settings:
    return Settings()
