"""LLM-provider helpers for hosted OpenAI-compatible APIs and local Ollama."""
from __future__ import annotations

import os

from openai import OpenAI

from rag.config import Settings

OLLAMA_DEFAULT_BASE_URL = "http://127.0.0.1:11434/v1/"


def llm_client(settings: Settings) -> OpenAI | None:
    """Return a configured client, or None when hosted generation has no credential.

    Ollama exposes an OpenAI-compatible local endpoint. The OpenAI SDK requires an
    API-key argument, but Ollama ignores the non-secret placeholder value.
    """
    provider = settings.llm_provider
    if provider == "ollama":
        return OpenAI(
            base_url=settings.llm_base_url or OLLAMA_DEFAULT_BASE_URL,
            api_key=settings.llm_api_key or "ollama",
        )
    if provider == "openai":
        api_key = settings.llm_api_key or os.getenv("OPENAI_API_KEY")
        if not api_key:
            return None
        base_url = settings.llm_base_url or os.getenv("OPENAI_BASE_URL") or os.getenv("OPENAI_API_BASE")
        options: dict[str, str] = {"api_key": api_key}
        if base_url:
            options["base_url"] = base_url
        return OpenAI(**options)
    if provider == "none":
        return None
    raise ValueError("RAG_LLM_PROVIDER must be one of: openai, ollama, none")


def chat_completion(client: OpenAI, *, model: str, messages: list[dict[str, str]], max_tokens: int):
    """Use the broadly compatible chat-completions parameter supported by Ollama."""
    return client.chat.completions.create(
        model=model,
        messages=messages,
        max_tokens=max_tokens,
        temperature=0,
    )
