from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_mistralai import ChatMistralAI
from langchain_nvidia_ai_endpoints import ChatNVIDIA
from django.conf import settings
import os
import logging

logger = logging.getLogger(__name__)

# Any chat model ID from https://build.nvidia.com (or your self-hosted NIM).
# List options with: python manage.py list_nvidia_models
DEFAULT_NVIDIA_MODEL = "thinkingmachines/inkling-2-mini"
# ChatNVIDIA falls back to 1024, which reasoning models can spend entirely on thinking
# (measured: empty answers on a RAG prompt with reasoning_effort=high).
DEFAULT_NVIDIA_MAX_TOKENS = 8192


def _env(name: str, cast):
    """Typed env var; None when unset/empty so the model's own default applies."""
    value = os.getenv(name, "").strip()
    return cast(value) if value else None


def get_ollama_base_url():
    """
    Returns the Ollama base URL from environment variables,
    falling back to localhost if not set.
    """
    return os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")


def get_nvidia_connection() -> dict:
    """
    API key + endpoint for NVIDIA NIM. With NVIDIA_BASE_URL unset this targets the
    hosted API catalog (integrate.api.nvidia.com); set it to use a self-hosted NIM
    (e.g. http://localhost:8000/v1).
    """
    return {
        "api_key": settings.NVIDIA_API_KEY,
        "base_url": os.getenv("NVIDIA_BASE_URL") or None,
    }


def get_llm():
    """
    Factory function to get the appropriate LLM based on configuration.
    """
    ai_provider = os.getenv("AI_PROVIDER", "ollama").lower()

    if ai_provider == "gemini":
        return ChatGoogleGenerativeAI(
            model="gemini-2.5-flash", api_key=settings.GEMINI_API_KEY, streaming=True
        )
    if ai_provider == "mistral":
        return ChatMistralAI(
            model="mistral-small-latest",
            api_key=settings.MISTRAL_API_KEY,
            streaming=True,
        )
    if ai_provider == "nvidia":
        # Reasoning models stream their thinking in additional_kwargs["reasoning_content"],
        # so chunk.content stays answer-only.
        effort = _env("NVIDIA_REASONING_EFFORT", str)
        return ChatNVIDIA(
            model=os.getenv("NVIDIA_MODEL", DEFAULT_NVIDIA_MODEL),
            temperature=_env("NVIDIA_TEMPERATURE", float),
            top_p=_env("NVIDIA_TOP_P", float),
            max_completion_tokens=_env("NVIDIA_MAX_TOKENS", int) or DEFAULT_NVIDIA_MAX_TOKENS,
            model_kwargs={"reasoning_effort": effort} if effort else {},
            **get_nvidia_connection(),
        )
    else:
        ollama_url = get_ollama_base_url()
        ollama_model = os.getenv("OLLAMA_MODEL", "lfm2.5-thinking:latest")
        return ChatOllama(model=ollama_model, temperature=0, base_url=ollama_url)


def get_embedder():
    """
    Returns the Ollama embeddings instance.
    """
    ollama_url = get_ollama_base_url()
    # Defaulting to the model you specified as already pulled
    model = os.getenv("EMBEDDING_MODEL", "mxbai-embed-large:latest")
    return OllamaEmbeddings(model=model, base_url=ollama_url)


def get_fast_rewriter():
    """
    Returns a small SLM for quick query rewriting.
    """
    ollama_url = get_ollama_base_url()
    return ChatOllama(model="qwen2.5:0.5b", temperature=0, base_url=ollama_url)
