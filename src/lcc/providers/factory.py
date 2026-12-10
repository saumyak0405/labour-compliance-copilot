"""Dependency injection for chat-model providers (selected via .env / CLI flag).

LCC_LLM_PROVIDER = mock | openai | anthropic | gemini | ollama
LCC_LLM_MODEL    = model name override
"""
from __future__ import annotations

import os

from autogen_core.models import ChatCompletionClient, ModelInfo

from lcc.providers.mock import DeterministicMockClient, MockSettings
from lcc.schemas import Chunk

DEFAULT_MODELS = {
    "openai": "gpt-4o-mini",
    "anthropic": "claude-sonnet-4-5",
    "gemini": "gemini-2.5-flash",
    "ollama": "llama3.1:8b",
}


def _info(family: str = "unknown") -> ModelInfo:
    return ModelInfo(vision=False, function_calling=True, json_output=True, family=family,
                     structured_output=True, multiple_system_messages=False)


def build_model_client(provider: str | None = None, model: str | None = None,
                       corpus: list[Chunk] | None = None,
                       mock_settings: MockSettings | None = None) -> ChatCompletionClient:
    provider = (provider or os.getenv("LCC_LLM_PROVIDER", "mock")).lower()
    model = model or os.getenv("LCC_LLM_MODEL") or DEFAULT_MODELS.get(provider)
    if provider == "mock":
        return DeterministicMockClient(corpus=corpus, settings=mock_settings)
    if provider == "openai":  # pragma: no cover - network
        from autogen_ext.models.openai import OpenAIChatCompletionClient

        return OpenAIChatCompletionClient(model=model, api_key=os.getenv("OPENAI_API_KEY"), temperature=0)
    if provider == "gemini":  # pragma: no cover - network
        from autogen_ext.models.openai import OpenAIChatCompletionClient

        return OpenAIChatCompletionClient(
            model=model, api_key=os.getenv("GEMINI_API_KEY"), temperature=0,
            base_url="https://generativelanguage.googleapis.com/v1beta/openai/", model_info=_info("gemini"))
    if provider == "anthropic":  # pragma: no cover - network
        try:
            from autogen_ext.models.anthropic import AnthropicChatCompletionClient
        except ImportError as e:
            raise RuntimeError("pip install 'labour-compliance-copilot[anthropic]'") from e
        return AnthropicChatCompletionClient(model=model, api_key=os.getenv("ANTHROPIC_API_KEY"),
                                             temperature=0, model_info=_info("claude"))
    if provider == "ollama":  # pragma: no cover - local server
        try:
            from autogen_ext.models.ollama import OllamaChatCompletionClient
        except ImportError as e:
            raise RuntimeError("pip install 'labour-compliance-copilot[ollama]'") from e
        return OllamaChatCompletionClient(model=model, host=os.getenv("OLLAMA_HOST", "http://localhost:11434"),
                                          model_info=_info())
    raise ValueError(f"Unknown provider {provider!r}")
