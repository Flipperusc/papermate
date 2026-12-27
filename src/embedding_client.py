"""Embedding client for Zhipu and OpenAI-compatible APIs."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import requests

from config import settings
from src.errors import EmbeddingError, ErrorCode
from src.external_call import (
    RETRYABLE_STATUS_CODES,
    RequestInterrupted,
    RetryPolicy,
    call_with_retries,
    release_client,
    safe_error_message,
)
from src.logger import get_logger

OPENAI_COMPATIBLE_PROVIDERS = {"openai", "openai-compatible", "openai_compatible", "compatible"}
ZHIPU_PROVIDERS = {"zhipu", "zhipuai", "zhipu_ai", "bigmodel", "bigmodel_cn"}
ZHIPU_DEFAULT_BASE_URL = "https://open.bigmodel.cn/api/paas/v4"
ZHIPU_EMBEDDING_3_DIMENSIONS = {256, 512, 1024, 2048}

logger = get_logger(__name__)


def _append_batch(vectors: list[list[float]], response: list[tuple[int, Any]], size: int) -> None:
    """Preserve the text-to-vector mapping across batches, even for out-of-order responses."""
    ordered = sorted(response, key=lambda item: item[0])
    if [i for i, _ in ordered] != list(range(size)):
        raise ValueError("Embedding batch has missing or duplicated input indices")
    for _index, values in ordered:
        if not isinstance(values, (list, tuple)) or not values:
            raise ValueError("Missing embedding")
        if vectors and len(values) != len(vectors[0]):
            raise ValueError("Inconsistent embedding dimensions")
        vector = [float(value) for value in values]
        if not all(math.isfinite(value) for value in vector) or not any(vector):
            raise ValueError("Invalid embedding values")
        vectors.append(vector)


class EmbeddingClient:
    """Client responsible for creating text embeddings."""

    def __init__(
        self,
        provider: str | None = None,
        model: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        batch_size: int = 64,
        dimensions: int | None = None,
        session: requests.Session | None = None,
        retry_policy: RetryPolicy | None = None,
    ) -> None:
        self.provider = normalize_provider(provider or settings.embedding_provider)
        self.model = model or settings.embedding_model
        self.api_key = api_key if api_key is not None else settings.embedding_api_key
        raw_base_url = base_url if base_url is not None else settings.embedding_base_url
        self.base_url = self._normalize_base_url(raw_base_url)
        self.batch_size = max(1, batch_size)
        self.dimensions = dimensions if dimensions is not None else settings.embedding_dimensions
        self.session = session if session is not None else requests.Session()
        self._owns_session = session is None
        self.retry_policy = retry_policy or RetryPolicy(
            max_attempts=settings.external_api_max_attempts,
            base_delay_seconds=settings.external_api_retry_base_seconds,
            max_delay_seconds=settings.external_api_retry_max_seconds,
        )

    def _create_openai_client(self):
        """Create an OpenAI SDK client configured for compatible APIs."""
        if not self.api_key:
            raise EmbeddingError(ErrorCode.EMBEDDING_API_KEY_MISSING)

        try:
            from openai import OpenAI
        except ImportError as exc:
            logger.exception("OpenAI SDK is not installed for embedding calls.")
            raise EmbeddingError(
                ErrorCode.EMBEDDING_CALL_FAILED,
                detail="缺少 openai 依赖，请先安装 requirements.txt。",
            ) from exc

        client_kwargs = {"api_key": self.api_key}
        if self.base_url:
            client_kwargs["base_url"] = self.base_url
        try:
            return OpenAI(**client_kwargs, timeout=45.0, max_retries=0)
        except Exception as exc:
            logger.exception("Failed to create OpenAI-compatible embedding client.")
            raise EmbeddingError(ErrorCode.EMBEDDING_CALL_FAILED, detail=str(exc)) from exc

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Create embeddings for a list of texts."""
        if not texts:
            return []

        if self.provider in ZHIPU_PROVIDERS:
            try:
                return self._embed_zhipu(texts)
            finally:
                if self._owns_session:
                    self.session.close()
        if self.provider in OPENAI_COMPATIBLE_PROVIDERS:
            return self._embed_openai_compatible(texts)

        logger.error("Unsupported embedding provider: %s", self.provider)
        raise EmbeddingError(
            ErrorCode.EMBEDDING_CALL_FAILED,
            detail=f"暂不支持的 embedding provider: {self.provider}",
        )

    def _embed_openai_compatible(self, texts: list[str]) -> list[list[float]]:
        """Create embeddings through an OpenAI-compatible SDK endpoint."""
        client = self._create_openai_client()
        embeddings: list[list[float]] = []

        try:
            for batch in batched(texts, self.batch_size):
                response = call_with_retries(
                    lambda batch=batch: client.embeddings.create(
                        model=self.model,
                        input=[text or "" for text in batch],
                    ),
                    operation_name="OpenAI-compatible embedding batch",
                    logger=logger,
                    policy=self.retry_policy,
                )
                _append_batch(
                    embeddings, [(item.index, item.embedding) for item in response.data], len(batch)
                )
        except RequestInterrupted:
            raise
        except Exception as exc:
            logger.warning("Embedding failed. model=%s error=%s", self.model, safe_error_message(exc))
            raise EmbeddingError(ErrorCode.EMBEDDING_CALL_FAILED, detail=safe_error_message(exc)) from None
        finally:
            release_client(client, logger)

        return embeddings

    def _embed_zhipu(self, texts: list[str]) -> list[list[float]]:
        """Create embeddings through Zhipu BigModel's native embeddings API."""
        if not self.api_key:
            raise EmbeddingError(ErrorCode.EMBEDDING_API_KEY_MISSING)
        self._validate_zhipu_dimensions()

        embeddings: list[list[float]] = []
        try:
            for batch in batched(texts, min(self.batch_size, 64)):
                payload: dict[str, Any] = {
                    "model": self.model,
                    "input": [text or "" for text in batch],
                }
                if self.dimensions > 0:
                    payload["dimensions"] = self.dimensions

                response = call_with_retries(
                    lambda payload=payload: self._post_zhipu_embeddings(payload),
                    operation_name="Zhipu embedding batch",
                    logger=logger,
                    policy=self.retry_policy,
                    retry_exceptions=(requests.RequestException,),
                )
                if response.status_code >= 400:
                    logger.warning("Zhipu embedding failed. HTTP %s", response.status_code)
                    raise EmbeddingError(
                        ErrorCode.EMBEDDING_CALL_FAILED,
                        detail=f"智谱 Embedding 接口返回 HTTP {response.status_code}。",
                        recoverable=response.status_code in RETRYABLE_STATUS_CODES,
                    )
                data = response.json().get("data") or []
                _append_batch(
                    embeddings, [(int(item["index"]), item["embedding"]) for item in data], len(batch)
                )
        except EmbeddingError:
            raise
        except (
            requests.RequestException,
            KeyError,
            ValueError,
            TypeError,
            AttributeError,
            OverflowError,
        ) as exc:
            logger.warning("Zhipu embedding failed. model=%s error=%s", self.model, safe_error_message(exc))
            raise EmbeddingError(ErrorCode.EMBEDDING_CALL_FAILED, detail=safe_error_message(exc)) from None

        return embeddings

    def _post_zhipu_embeddings(self, payload: dict[str, Any]) -> requests.Response:
        """Send one Zhipu embedding request and raise on retryable HTTP statuses."""
        response = self.session.post(
            zhipu_embeddings_url(self.base_url),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            json=payload,
            timeout=120,
        )
        if response.status_code in RETRYABLE_STATUS_CODES:
            response.raise_for_status()
        return response

    def _normalize_base_url(self, base_url: str) -> str:
        if self.provider in ZHIPU_PROVIDERS:
            return normalize_zhipu_base_url(base_url)
        return normalize_openai_base_url(base_url)

    def _validate_zhipu_dimensions(self) -> None:
        if self.model != "embedding-3" or self.dimensions <= 0:
            return
        if self.dimensions in ZHIPU_EMBEDDING_3_DIMENSIONS:
            return
        raise EmbeddingError(
            ErrorCode.EMBEDDING_CALL_FAILED,
            detail="embedding-3 的 EMBEDDING_DIMENSIONS 只支持 256、512、1024 或 2048。",
        )

    def identity(self) -> str:
        """Return a stable embedding-backend identity for vector collections."""
        parts = [self.provider, self.model]
        if self.provider in ZHIPU_PROVIDERS and self.dimensions > 0:
            parts.append(str(self.dimensions))
        return "_".join(parts)


def batched(items: Sequence[str], batch_size: int) -> list[Sequence[str]]:
    """Split items into fixed-size batches."""
    return [items[index : index + batch_size] for index in range(0, len(items), batch_size)]


def normalize_provider(provider: str) -> str:
    """Normalize provider names from env values."""
    return str(provider or "").strip().lower().replace("-", "_")


def normalize_openai_base_url(base_url: str) -> str:
    """Normalize common OpenAI-compatible base URL mistakes."""
    normalized = base_url.strip().rstrip("/")
    if not normalized:
        return ""

    if normalized.endswith("/embeddings"):
        normalized = normalized[: -len("/embeddings")]

    if normalized in {"https://api.openai.com", "http://api.openai.com"}:
        normalized = f"{normalized}/v1"

    return normalized


def normalize_zhipu_base_url(base_url: str) -> str:
    """Normalize Zhipu BigModel base URLs to the v4 API root."""
    normalized = str(base_url or "").strip().rstrip("/")
    if not normalized:
        return ZHIPU_DEFAULT_BASE_URL

    if normalized.endswith("/embeddings"):
        normalized = normalized[: -len("/embeddings")]

    if normalized in {
        "https://api.openai.com",
        "http://api.openai.com",
        "https://api.openai.com/v1",
        "http://api.openai.com/v1",
    }:
        return ZHIPU_DEFAULT_BASE_URL

    if normalized in {"https://open.bigmodel.cn", "http://open.bigmodel.cn"}:
        normalized = f"{normalized}/api/paas/v4"

    return normalized


def zhipu_embeddings_url(base_url: str) -> str:
    """Return the Zhipu embeddings endpoint URL."""
    return f"{normalize_zhipu_base_url(base_url)}/embeddings"


def redact_url(url: str) -> str:
    """Return a URL safe for logs."""
    if not url:
        return ""
    parsed = urlsplit(url)
    return urlunsplit((parsed.scheme, parsed.netloc.rsplit("@", 1)[-1], parsed.path, "", ""))
