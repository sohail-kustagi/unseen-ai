from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import yaml
from pydantic import BaseModel, Field


def _find_repo_root() -> Path:
    here = Path(__file__).resolve()
    for parent in [here.parent, *here.parents]:
        if (parent / "config" / "settings.yaml").exists():
            return parent
    raise FileNotFoundError("Could not locate config/settings.yaml in any parent directory.")


REPO_ROOT = _find_repo_root()
SETTINGS_PATH = REPO_ROOT / "config" / "settings.yaml"


class AppConfig(BaseModel):
    host: str = "0.0.0.0"
    port: int = 8000
    cors_origins: list[str] = Field(default_factory=lambda: ["http://localhost:5173"])
    encrypted_resume_dir: str = "data/encrypted_resumes"
    resume_encryption_key_b64: str
    handle_hmac_secret: str
    resume_ttl_days: int = 90


class DatabaseConfig(BaseModel):
    admin_dsn: str
    go_core_dsn: str
    py_ai_dsn: str


class RedisConfig(BaseModel):
    url: str = "redis://127.0.0.1:6379/0"


class EmbeddingsConfig(BaseModel):
    model_name: str = "BAAI/bge-small-en-v1.5"
    dimension: int = 384
    version: str = "bge-small-en-v1.5-onnx-384"


class InferenceModelsConfig(BaseModel):
    base: str = "Qwen/Qwen3-8B"
    interviewer: str = "interviewer"
    grader: str = "grader"
    coach: str = "coach"


class InferenceConfig(BaseModel):
    primary_base_url: str = ""
    primary_api_key: str = "unseen-internal-vllm-key"
    models: InferenceModelsConfig = Field(default_factory=InferenceModelsConfig)
    fallback_base_url: str = "http://127.0.0.1:11434/v1"
    fallback_api_key: str = "ollama"
    fallback_model: str = "qwen2.5:7b"
    timeout_seconds: int = 90
    grader_adapter_version: str = "base-qwen-v0.1"
    coach_adapter_version: str = "base-qwen-v0.1"


class CoreGoConfig(BaseModel):
    host: str = "0.0.0.0"
    port: int = 8080
    ai_python_internal_url: str = "http://127.0.0.1:8000"


class Settings(BaseModel):
    app: AppConfig
    database: DatabaseConfig
    redis: RedisConfig
    embeddings: EmbeddingsConfig
    inference: InferenceConfig
    core_go: CoreGoConfig = Field(default_factory=CoreGoConfig)

    @property
    def encrypted_resume_path(self) -> Path:
        p = Path(self.app.encrypted_resume_dir)
        return p if p.is_absolute() else (REPO_ROOT / p)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    raw = yaml.safe_load(SETTINGS_PATH.read_text(encoding="utf-8"))
    return Settings.model_validate(raw)


def reload_settings() -> Settings:
    get_settings.cache_clear()
    return get_settings()
