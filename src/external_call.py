"""Shared retry helpers for external API calls."""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, TypeVar

T = TypeVar("T")
RETRYABLE_STATUS_CODES = {408, 409, 425, 429, 500, 502, 503, 504}


_validator: ContextVar[Callable[[], None] | None] = ContextVar("request_validator", default=None)


class RequestInterrupted(Exception):
    """Do not treat a failed local authorization check as a provider outage."""


@contextmanager
def guard_requests(validator: Callable[[], None]) -> Iterator[None]:
    """Check lease and membership for each provider attempt in this task only."""
    token = _validator.set(validator)
    try:
        yield
    except RequestInterrupted as exc:
        # Restore the original error for the worker's cancellation / failure policy.
        if exc.__cause__ is not None:
            raise exc.__cause__ from None
        raise
    finally:
        _validator.reset(token)


def before_request() -> None:
    check = _validator.get()
    if check:
        try:
            check()
        except Exception as exc:
            raise RequestInterrupted("任务已停止，无法继续请求。") from exc


@dataclass(frozen=True)
class RetryPolicy:
    """Small retry policy shared by model and API clients."""

    max_attempts: int = 2
    base_delay_seconds: float = 1.0
    max_delay_seconds: float = 8.0


def call_with_retries(
    operation: Callable[[], T],
    *,
    operation_name: str,
    logger: Any,
    policy: RetryPolicy,
    retry_exceptions: tuple[type[BaseException], ...] = (Exception,),
    should_retry: Callable[[BaseException], bool] | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> T:
    """Run an external operation with bounded exponential backoff."""
    max_attempts = max(1, int(policy.max_attempts or 1))
    last_error: BaseException | None = None

    for attempt in range(1, max_attempts + 1):
        before_request()
        try:
            return operation()
        except RequestInterrupted:
            raise
        except retry_exceptions as exc:
            last_error = exc
            if attempt >= max_attempts:
                raise
            retry_allowed = should_retry(exc) if should_retry else default_should_retry(exc)
            if not retry_allowed:
                raise
            delay = retry_delay_seconds(policy, attempt)
            logger.warning(
                "%s failed; retrying. attempt=%s max_attempts=%s delay=%.2fs error=%s",
                operation_name,
                attempt,
                max_attempts,
                delay,
                safe_error_message(exc),
            )
            if delay > 0:
                sleep(delay)

    # Unreachable in normal control flow, but keeps type-checkers honest.
    if last_error:
        raise last_error
    raise RuntimeError(f"{operation_name} did not run")


def retry_delay_seconds(policy: RetryPolicy, failed_attempt: int) -> float:
    """Return the backoff delay before the next attempt."""
    base = max(0.0, float(policy.base_delay_seconds or 0.0))
    cap = max(base, float(policy.max_delay_seconds or base))
    delay = base * (2 ** max(0, int(failed_attempt) - 1))
    return min(cap, delay)


def default_should_retry(error: BaseException) -> bool:
    """Return whether an exception looks transient."""
    if getattr(error, "recoverable", True) is False:
        return False
    status_code = exception_status_code(error)
    if status_code is None:
        return not isinstance(error, (ValueError, TypeError, KeyError, IndexError))
    return int(status_code) in RETRYABLE_STATUS_CODES


def exception_status_code(error: BaseException) -> int | None:
    """Extract HTTP-like status code from common SDK exceptions."""
    for attr in ("status_code", "status"):
        value = getattr(error, attr, None)
        if value is not None:
            try:
                return int(value)
            except (TypeError, ValueError):
                return None
    response = getattr(error, "response", None)
    value = getattr(response, "status_code", None)
    if value is not None:
        try:
            return int(value)
        except (TypeError, ValueError):
            return None
    return None


def safe_error_message(error: BaseException, limit: int = 500) -> str:
    """Return a compact error string safe for structured logs."""
    # Provider error bodies can contain prompts or signed URLs.
    status = exception_status_code(error)
    message = type(error).__name__ + (f" HTTP {status}" if status else "")
    return message[: max(1, int(limit))]


def release_client(client: Any, logger: Any) -> None:
    """Release a per-call client even when a provider fails. Never mask the original error."""
    close = getattr(client, "close", None)
    if callable(close):
        try:
            close()
        except Exception as exc:
            logger.warning("Client cleanup failed. error=%s", safe_error_message(exc))
