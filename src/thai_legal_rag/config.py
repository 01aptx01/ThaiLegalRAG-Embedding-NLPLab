"""Immutable defaults and runtime configuration for the Thai legal RAG apps."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from pathlib import Path

from .device import DEVICES

DEFAULT_DEVICE = "auto"
DEFAULT_BGE_BATCH_SIZE = 8


@dataclass(frozen=True)
class RetrievalConfig:
    """Shared retrieval depths used by experiments and the web workspace."""

    top_k: int = 5
    rank_k: int = 10

    def __post_init__(self) -> None:
        for name in ("top_k", "rank_k"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be at least 1")
        if self.top_k > self.rank_k:
            raise ValueError("top_k must not exceed rank_k")


DEFAULT_RETRIEVAL_CONFIG = RetrievalConfig()


@dataclass(frozen=True)
class WebConfig:
    """Web server and index-building defaults, separate from experiment runs."""

    host: str = "127.0.0.1"
    port: int = 8000
    index_dir: Path = Path("inference_index")
    frontend_dir: Path = Path("frontend/dist")
    batch_size: int = DEFAULT_BGE_BATCH_SIZE
    device: str = DEFAULT_DEVICE
    retrieval: RetrievalConfig = DEFAULT_RETRIEVAL_CONFIG

    def __post_init__(self) -> None:
        if not self.host.strip():
            raise ValueError("host must not be empty")
        # Port zero is valid and asks uvicorn to select an available port.
        if type(self.port) is not int or not 0 <= self.port <= 65535:
            raise ValueError("port must be between 0 and 65535")
        if type(self.batch_size) is not int or self.batch_size < 1:
            raise ValueError("batch_size must be at least 1")
        if self.device not in DEVICES:
            raise ValueError(f"device must be one of {', '.join(DEVICES)}")


DEFAULT_WEB_CONFIG = WebConfig()


@dataclass(frozen=True)
class TyphoonAPIConfig:
    """Runtime settings for the hosted Typhoon chat-completions API."""

    model_id: str = "typhoon-v2.5-30b-a3b-instruct"
    endpoint: str = "https://api.opentyphoon.ai/v1/chat/completions"
    api_key_env: str = "TYPHOON_API_KEY"
    tokenizer_id: str = "typhoon-ai/typhoon2.5-qwen3-30b-a3b"
    tokenizer_revision: str = "8f3c10ed144b49c24341b7dda2cfb76c1ced8514"
    context_limit_tokens: int = 8192
    max_input_tokens: int = 6144
    prompt_overhead_tokens: int = 512
    default_max_new_tokens: int = 1024
    max_new_tokens: int = 1536
    selection_max_tokens: int = 128
    citation_repair_max_tokens: int = 64
    verification_max_tokens: int = 32
    excerpt_max_tokens: int = 320
    request_timeout_seconds: float = 35.0
    connect_timeout_seconds: float = 5.0
    temperature: float = 0.0
    min_request_interval_seconds: float = 0.32

    def __post_init__(self) -> None:
        for name in ("model_id", "endpoint", "api_key_env", "tokenizer_id", "tokenizer_revision"):
            if not getattr(self, name).strip():
                raise ValueError(f"{name} must not be empty")
        for name in (
            "max_input_tokens", "default_max_new_tokens", "max_new_tokens",
            "context_limit_tokens", "prompt_overhead_tokens",
            "selection_max_tokens", "citation_repair_max_tokens",
            "verification_max_tokens", "excerpt_max_tokens",
        ):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be at least 1")
        if self.default_max_new_tokens > self.max_new_tokens:
            raise ValueError("default_max_new_tokens must not exceed max_new_tokens")
        largest_output = max(
            self.max_new_tokens, self.selection_max_tokens, self.citation_repair_max_tokens,
            self.verification_max_tokens, self.excerpt_max_tokens,
        )
        if self.max_input_tokens + largest_output + self.prompt_overhead_tokens > self.context_limit_tokens:
            raise ValueError(
                "max_input_tokens + the largest output cap + prompt_overhead_tokens "
                "must not exceed context_limit_tokens"
            )
        for name in ("request_timeout_seconds", "connect_timeout_seconds"):
            value = getattr(self, name)
            if not isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be greater than 0")
        if self.connect_timeout_seconds > self.request_timeout_seconds:
            raise ValueError("connect_timeout_seconds must not exceed request_timeout_seconds")
        if not isfinite(self.temperature) or not 0 <= self.temperature <= 2:
            raise ValueError("temperature must be between 0 and 2")
        if not isfinite(self.min_request_interval_seconds) or self.min_request_interval_seconds < 0:
            raise ValueError("min_request_interval_seconds must be at least 0")

    def validate_max_new_tokens(self, value: int, *, maximum: int | None = None) -> int:
        """Validate an answer budget, optionally against the local model's lower cap."""
        limit = self.max_new_tokens if maximum is None else maximum
        if type(value) is not int or not 1 <= value <= limit:
            raise ValueError(f"max_new_tokens must be between 1 and {limit}")
        return value


DEFAULT_TYPHOON_API_CONFIG = TyphoonAPIConfig()


@dataclass(frozen=True)
class RunConfig:
    """The historical, serialized offline experiment settings."""

    mode: str = "pilot"
    retrieval_only: bool = False
    output_dir: Path = Path("rag_results")
    device: str = DEFAULT_DEVICE
    seed: int = 42
    pilot_questions: int = 40
    pilot_generation_questions: int = 4
    test_generation_questions: int = 200
    corpus_revision: str | None = None
    pilot_revision: str | None = None
    test_revision: str | None = None
    bge_revision: str | None = None
    generator_revision: str | None = None
    bge_batch_size: int = DEFAULT_BGE_BATCH_SIZE
    top_k: int = DEFAULT_RETRIEVAL_CONFIG.top_k
    rank_k: int = DEFAULT_RETRIEVAL_CONFIG.rank_k
    bge_id: str = "BAAI/bge-m3"
    bge_max_tokens: int = 4096
    generator_id: str = "typhoon-ai/llama3.2-typhoon2-1b-instruct"
    max_input_tokens: int = 4096
    max_new_tokens: int = 256

    def __post_init__(self) -> None:
        if self.mode not in {"pilot", "test"}:
            raise ValueError("mode must be 'pilot' or 'test'")
        for name in (
            "pilot_questions", "pilot_generation_questions", "test_generation_questions",
            "bge_batch_size",
        ):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be at least 1")
        if self.device not in DEVICES:
            raise ValueError(f"device must be one of {', '.join(DEVICES)}")
