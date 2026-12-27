"""Create separate loopback runtimes for local previews and end-to-end tests."""

from __future__ import annotations

import os
from pathlib import Path

RUNTIME_KEYS = {
    "DATA_DIR",
    "APP_ENV",
    "LOG_LEVEL",
    "PDF_PARSE_PROVIDER",
    "PAPERMATE_PREVIEW",
    "PAPERMATE_WORKER_INSTANCE",
    "PAPERMATE_MAX_UPLOAD_MB",
    "PAPERMATE_HOST_PORT",
    "UPLOAD_DIR",
    "PAPERMATE_UPLOAD_DIR",
    "LOG_DIR",
    "PAPERMATE_LOG_DIR",
    "DB_PATH",
    "PAPERMATE_DB_PATH",
    "CHROMA_DIR",
    "PAPERMATE_CHROMA_DIR",
    "MINERU_OUTPUT_DIR",
    "MARKDOWN_DIR",
    "BM25_DIR",
    "DASHSCOPE_API_KEY",
    "VLM_API_KEY",
    "MINERU_TOKEN",
    "MINERU_API_TOKEN",
    "DEEPSEEK_API_KEY",
    "EMBEDDING_API_KEY",
    "ZHIPU_API_KEY",
    "ZHIPUAI_API_KEY",
    "BIGMODEL_API_KEY",
    "OPENAI_API_KEY",
    "PAPERMATE_ADMIN_PASSWORD",
    "PAPERMATE_APP_PASSWORD",
    "PAPERMATE_REGISTRATION_CODE",
    "PAPERMATE_ALLOW_REGISTRATION",
}


def isolated_env(root: Path, *, offline: bool = True) -> dict[str, str]:
    prefixes = (
        "PAPERMATE_",
        "EMBEDDING_",
        "VLM_",
        "MINERU_",
        "DEEPSEEK_",
        "RAG_",
        "BM25_",
        "ZHIPU_",
        "ZHIPUAI_",
        "OPENAI_",
        "BIGMODEL_",
        "TRANSLATION_",
        "RERANK_",
        "CONTEXT_",
        "EXTERNAL_API_",
        "TABLE_",
        "VECTOR_",
        "FINAL_TOP_K",
        "RRF_",
    )
    env = {k: v for k, v in os.environ.items() if k not in RUNTIME_KEYS and not k.startswith(prefixes)}
    env.update(
        {
            "PAPERMATE_LOAD_DOTENV": "0",
            "PYTHON_DOTENV_DISABLED": "1",
            "PAPERMATE_OFFLINE": "1" if offline else "0",
            "PYTHONUTF8": "1",
            "APP_ENV": "test",
            "DATA_DIR": str(root.resolve() / "data"),
            "LOG_DIR": str(root.resolve() / "logs"),
            "PDF_PARSE_PROVIDER": "pymupdf",
            "STREAMLIT_BROWSER_GATHER_USAGE_STATS": "false",
            "ANONYMIZED_TELEMETRY": "False",
        }
    )
    return env


def preview_env(root: Path) -> dict[str, str]:
    """A disposable offline workspace with local registration and no real account data."""
    return dict(
        isolated_env(root),
        APP_ENV="local",
        PAPERMATE_PREVIEW="1",
        PAPERMATE_APP_NAME="PaperMate 体验版",
        PAPERMATE_ALLOW_REGISTRATION="1",
    )
