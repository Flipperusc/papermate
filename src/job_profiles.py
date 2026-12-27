"""Pin each job to the external services selected at submission time.

Profiles describe destinations and model identities, never the credentials.
An offline upload may wait for a worker or survive a restart, but it must
never silently turn into an online upload, reparse or embedding request.
"""

from __future__ import annotations

import hashlib
import json

from config import settings

LOCAL = "local"


def processing_profile(kind: str) -> str:
    services = []
    if kind == "parse":
        if settings.pdf_parse_provider == "mineru":
            services.append(("mineru", settings.mineru_base_url, settings.mineru_model_version))
        if settings.vlm_enabled and settings.vlm_api_key and settings.pdf_parse_provider == "mineru":
            services.append(("vision", settings.vlm_base_url, settings.vlm_model))
    # A parse may enqueue its own index build under the same worker settings.
    if kind in {"parse", "index"} and settings.embedding_api_key:
        services.append(
            (
                "embedding",
                settings.embedding_base_url,
                settings.embedding_provider,
                settings.embedding_model,
                settings.embedding_dimensions,
            )
        )
    if kind in {"card", "translate"}:
        if not settings.deepseek_api_key or (kind == "translate" and not settings.translation_enabled):
            return "unconfigured"
        model = settings.deepseek_model if kind == "card" else settings.translation_model
        services.append((kind, settings.deepseek_base_url, model))
    if not services:
        return LOCAL
    digest = hashlib.sha256(json.dumps(services, ensure_ascii=False).encode()).hexdigest()
    return f"v1:{digest}"


def matches_profile(kind: str, profile: str) -> bool:
    # Upgraded rows with no profile contain no consent to use a new service.
    return (profile or LOCAL) == processing_profile(kind)


def profile_predicate(kinds: tuple[str, ...]) -> tuple[str, list[str]]:
    """Compile a bounded predicate for SQLite's preflight and atomic claim."""
    conditions, values = [], []
    for kind in kinds:
        profile = processing_profile(kind)
        choices = [profile, ""] if profile == LOCAL else [profile]
        placeholders = ",".join("?" for _ in choices)
        conditions.append(f"(j.job_type=? AND j.processing_profile IN ({placeholders}))")
        values.extend((kind, *choices))
    return "(" + " OR ".join(conditions) + ")", values
