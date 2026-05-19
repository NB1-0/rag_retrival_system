from __future__ import annotations

from dataclasses import dataclass
import json
from typing import Any, Dict, Optional, Sequence
from urllib import error as urllib_error
from urllib import request as urllib_request

try:
    from langchain_ollama import ChatOllama, OllamaEmbeddings
except ImportError:  # pragma: no cover - optional dependency at runtime.
    ChatOllama = None
    OllamaEmbeddings = None


DEFAULT_OLLAMA_BASE_URL = "http://localhost:11434"
DEFAULT_OLLAMA_MODEL = "llama3.1"
DEFAULT_OLLAMA_EMBEDDINGS_MODEL = "nomic-embed-text"
DEFAULT_OLLAMA_TIMEOUT_SECONDS = 180.0


@dataclass(frozen=True)
class OllamaConfig:
    base_url: str = DEFAULT_OLLAMA_BASE_URL
    chat_model: str = DEFAULT_OLLAMA_MODEL
    embeddings_model: str = DEFAULT_OLLAMA_EMBEDDINGS_MODEL
    api_key: str = ""
    temperature: float = 0.0
    response_format: str | None = None
    reasoning: bool | str | None = None
    timeout_seconds: float = DEFAULT_OLLAMA_TIMEOUT_SECONDS


def _require_ollama():
    if ChatOllama is None or OllamaEmbeddings is None:
        raise RuntimeError(
            "Ollama evaluation support requires `langchain-ollama`. "
            "Install dependencies and retry."
        )


def _normalized_timeout_seconds(timeout_seconds: object) -> float:
    try:
        numeric_value = float(timeout_seconds)
    except (TypeError, ValueError):
        numeric_value = DEFAULT_OLLAMA_TIMEOUT_SECONDS
    return max(1.0, numeric_value)


def _normalized_base_url(base_url: str) -> str:
    return (base_url or DEFAULT_OLLAMA_BASE_URL).strip().rstrip("/") or DEFAULT_OLLAMA_BASE_URL


def _client_kwargs(api_key: str, timeout_seconds: object) -> Dict[str, Any]:
    kwargs: Dict[str, Any] = {
        "timeout": _normalized_timeout_seconds(timeout_seconds),
    }
    token = api_key.strip()
    if token:
        kwargs["headers"] = {"Authorization": f"Bearer {token}"}
    return kwargs


def _model_name_variants(name: str) -> set[str]:
    normalized = str(name or "").strip()
    if not normalized:
        return set()
    if ":" in normalized:
        base_name, tag = normalized.split(":", 1)
        variants = {normalized}
        if tag == "latest":
            variants.add(base_name)
        return variants
    return {normalized, f"{normalized}:latest"}


def list_ollama_models(config: OllamaConfig) -> list[str]:
    url = f"{_normalized_base_url(config.base_url)}/api/tags"
    headers: Dict[str, str] = {}
    token = config.api_key.strip()
    if token:
        headers["Authorization"] = f"Bearer {token}"

    request = urllib_request.Request(url, headers=headers, method="GET")
    timeout_seconds = min(_normalized_timeout_seconds(config.timeout_seconds), 10.0)
    with urllib_request.urlopen(request, timeout=timeout_seconds) as response:
        payload = json.loads(response.read().decode("utf-8"))

    models = payload.get("models", [])
    available_names: list[str] = []
    for model in models:
        if isinstance(model, dict):
            name = str(model.get("name", "")).strip()
            if name:
                available_names.append(name)
    return available_names


def ensure_ollama_models_available(
    config: OllamaConfig,
    *,
    require_embeddings: bool = False,
) -> None:
    try:
        available_models = set(list_ollama_models(config))
    except (urllib_error.URLError, TimeoutError, json.JSONDecodeError, OSError) as exc:
        raise raise_ollama_runtime_error(
            exc if isinstance(exc, Exception) else RuntimeError(str(exc)),
            action="checking available Ollama models",
            model_label=None,
            timeout_seconds=config.timeout_seconds,
        ) from exc

    required_models = [("chat", config.chat_model)]
    if require_embeddings:
        required_models.append(("embeddings", config.embeddings_model))

    missing_messages: list[str] = []
    for role, model_name in required_models:
        if not (_model_name_variants(model_name) & available_models):
            missing_messages.append(f"{role} model `{model_name}`")

    if not missing_messages:
        return

    installed_preview = ", ".join(sorted(available_models)) or "none"
    raise RuntimeError(
        "Ollama model not installed: "
        + ", ".join(missing_messages)
        + ". Installed models: "
        + installed_preview
        + ". Pull the missing model with `ollama pull <model-name>` or choose an installed one."
    )


def _is_timeout_error(exc: BaseException) -> bool:
    pending = [exc]
    seen: set[int] = set()

    while pending:
        current = pending.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))

        if isinstance(current, TimeoutError):
            return True
        if "timeout" in current.__class__.__name__.lower():
            return True

        cause = getattr(current, "__cause__", None)
        if cause is not None:
            pending.append(cause)
        context = getattr(current, "__context__", None)
        if context is not None:
            pending.append(context)

    return False


def ollama_error_message(
    exc: Exception,
    *,
    action: str,
    model_label: str | None,
    timeout_seconds: object,
) -> str:
    if _is_timeout_error(exc):
        message = (
            f"Ollama timed out while {action} after "
            f"{_normalized_timeout_seconds(timeout_seconds):g}s"
        )
        if model_label:
            message += f" using {model_label}"
        return (
            message
            + ". Increase the Ollama timeout, reduce the workload, or use a faster model."
        )

    detail = str(exc).strip() or exc.__class__.__name__
    message = f"Ollama failed while {action}"
    if model_label:
        message += f" using {model_label}"
    return f"{message}: {detail}"


def raise_ollama_runtime_error(
    exc: Exception,
    *,
    action: str,
    model_label: str | None,
    timeout_seconds: object,
) -> RuntimeError:
    return RuntimeError(
        ollama_error_message(
            exc,
            action=action,
            model_label=model_label,
            timeout_seconds=timeout_seconds,
        )
    )


def build_chat_model(config: OllamaConfig):
    _require_ollama()
    kwargs: Dict[str, Any] = {
        "model": config.chat_model,
        "base_url": config.base_url.strip() or DEFAULT_OLLAMA_BASE_URL,
        "temperature": config.temperature,
    }
    if config.response_format:
        kwargs["format"] = config.response_format
    if config.reasoning is not None:
        kwargs["reasoning"] = config.reasoning
    kwargs["client_kwargs"] = _client_kwargs(config.api_key, config.timeout_seconds)
    return ChatOllama(**kwargs)


def build_embeddings_model(config: OllamaConfig):
    _require_ollama()
    kwargs: Dict[str, Any] = {
        "model": config.embeddings_model,
        "base_url": config.base_url.strip() or DEFAULT_OLLAMA_BASE_URL,
    }
    kwargs["client_kwargs"] = _client_kwargs(config.api_key, config.timeout_seconds)
    return OllamaEmbeddings(**kwargs)


def _response_text(response: object) -> str:
    if isinstance(response, str):
        return response.strip()

    content = getattr(response, "content", response)
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        pieces = []
        for item in content:
            if isinstance(item, dict):
                text = str(item.get("text", "")).strip()
                if text:
                    pieces.append(text)
            else:
                text = str(getattr(item, "text", "") or item).strip()
                if text:
                    pieces.append(text)
        return "\n".join(pieces).strip()
    return str(content or "").strip()


def generate_grounded_answer(
    *,
    query: str,
    contexts: Sequence[str],
    config: OllamaConfig,
) -> str:
    cleaned_contexts = [chunk.strip() for chunk in contexts if chunk and chunk.strip()]
    if not cleaned_contexts:
        raise RuntimeError("Ollama answer generation requires retrieved contexts.")

    try:
        llm = build_chat_model(config)
    except RuntimeError:
        raise
    except Exception as exc:
        raise raise_ollama_runtime_error(
            exc,
            action="preparing the evaluation answer generator",
            model_label=f"model `{config.chat_model}`",
            timeout_seconds=config.timeout_seconds,
        ) from exc
    joined_context = "\n\n".join(
        f"Context chunk {index}:\n{chunk}" for index, chunk in enumerate(cleaned_contexts, start=1)
    )
    prompt = (
        "You are answering questions for a retrieval augmented generation evaluation.\n"
        "Use only the supplied context. If the answer is not supported by the context, "
        "say you do not know.\n"
        "Be direct, factual, and keep the answer under 140 words.\n\n"
        f"Question:\n{query}\n\n"
        f"Retrieved context:\n{joined_context}\n\n"
        "Answer:"
    )
    try:
        response = llm.invoke(prompt)
    except RuntimeError:
        raise
    except Exception as exc:
        raise raise_ollama_runtime_error(
            exc,
            action="generating an evaluation answer",
            model_label=f"model `{config.chat_model}`",
            timeout_seconds=config.timeout_seconds,
        ) from exc
    answer = _response_text(response)
    if not answer:
        raise RuntimeError("Ollama returned an empty answer during evaluation.")
    return answer
