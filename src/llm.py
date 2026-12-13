"""Multi-provider LLM abstraction with timeouts and exponential-backoff retries."""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol

import httpx
import ollama
import openai
from tenacity import (
    RetryCallState,
    Retrying,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential,
)

from src.config import Settings
from src.exceptions import ConfigurationError, LLMProviderError, LLMTimeoutError

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class ToolCallRequest:
    """Normalized tool call emitted by an LLM provider."""

    id: str
    name: str
    arguments: dict[str, Any] | str


@dataclass(frozen=True, slots=True)
class LLMResponse:
    """Normalized chat completion response across providers."""

    content: str
    tool_calls: list[ToolCallRequest]
    provider: str
    model: str


class LLMClient(Protocol):
    """Protocol implemented by all chat model providers."""

    provider_name: str
    model_name: str

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> LLMResponse: ...


def _is_retryable_exception(exc: BaseException) -> bool:
    if isinstance(
        exc,
        (
            httpx.TimeoutException,
            httpx.ConnectError,
            httpx.NetworkError,
            openai.APITimeoutError,
            openai.APIConnectionError,
            openai.RateLimitError,
            openai.InternalServerError,
            TimeoutError,
        ),
    ):
        return True
    if isinstance(exc, ollama.ResponseError):
        status = getattr(exc, "status_code", None)
        return isinstance(status, int) and (status in {408, 429} or status >= 500)
    return False


def _execute_with_retry[T](
    provider: str,
    model: str,
    max_retries: int,
    operation: Callable[[], T],
) -> T:
    def _log_retry(retry_state: RetryCallState) -> None:
        outcome = retry_state.outcome
        exc = outcome.exception() if outcome is not None else None
        logger.warning(
            "Transient LLM error, retrying request",
            extra={
                "event": "llm_retry",
                "provider": provider,
                "model": model,
                "attempt": retry_state.attempt_number,
                "error": str(exc) if exc is not None else "unknown",
            },
        )

    retrying = Retrying(
        stop=stop_after_attempt(1 + max_retries),
        wait=wait_exponential(multiplier=0.5, min=0.5, max=8.0),
        retry=retry_if_exception(_is_retryable_exception),
        before_sleep=_log_retry,
        reraise=True,
    )

    try:
        return retrying(operation)
    except (httpx.TimeoutException, openai.APITimeoutError, TimeoutError) as exc:
        raise LLMTimeoutError(f"{provider} request timed out: {exc}") from exc
    except (httpx.HTTPError, ollama.ResponseError, openai.OpenAIError, OSError) as exc:
        raise LLMProviderError(f"{provider} request failed: {exc}") from exc


def _parse_args_to_dict(arguments: dict[str, Any] | str) -> dict[str, Any]:
    if isinstance(arguments, dict):
        return arguments
    try:
        parsed = json.loads(arguments)
        return parsed if isinstance(parsed, dict) else {}
    except json.JSONDecodeError:
        return {}


def _serialize_args(arguments: dict[str, Any] | str) -> str:
    if isinstance(arguments, str):
        return arguments
    return json.dumps(arguments, ensure_ascii=False)


def _to_ollama_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    converted: list[dict[str, Any]] = []
    for msg in messages:
        role = msg["role"]
        if role == "assistant" and msg.get("tool_calls"):
            converted.append(
                {
                    "role": "assistant",
                    "content": msg.get("content", ""),
                    "tool_calls": [
                        {
                            "function": {
                                "name": tc["name"],
                                "arguments": _parse_args_to_dict(tc.get("arguments", {})),
                            }
                        }
                        for tc in msg["tool_calls"]
                    ],
                }
            )
        elif role == "tool":
            converted.append(
                {
                    "role": "tool",
                    "tool_name": msg.get("name", ""),
                    "content": msg.get("content", ""),
                }
            )
        else:
            converted.append({"role": role, "content": msg.get("content", "")})
    return converted


def _to_openai_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    converted: list[dict[str, Any]] = []
    for msg in messages:
        role = msg["role"]
        if role == "assistant" and msg.get("tool_calls"):
            converted.append(
                {
                    "role": "assistant",
                    "content": msg.get("content") or None,
                    "tool_calls": [
                        {
                            "id": tc["id"],
                            "type": "function",
                            "function": {
                                "name": tc["name"],
                                "arguments": _serialize_args(tc.get("arguments", {})),
                            },
                        }
                        for tc in msg["tool_calls"]
                    ],
                }
            )
        elif role == "tool":
            converted.append(
                {
                    "role": "tool",
                    "tool_call_id": msg.get("tool_call_id", ""),
                    "content": msg.get("content", ""),
                }
            )
        else:
            converted.append({"role": role, "content": msg.get("content", "")})
    return converted


class OllamaChatClient:
    """Chat client backed by a local or remote Ollama server."""

    provider_name = "ollama"

    def __init__(self, settings: Settings) -> None:
        self.model_name = settings.llm_model
        self._temperature = settings.llm_temperature
        self._max_retries = settings.llm_max_retries
        self._client = ollama.Client(
            host=settings.ollama_host,
            timeout=settings.llm_timeout_seconds,
        )

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> LLMResponse:
        ollama_messages = _to_ollama_messages(messages)

        def _invoke() -> Any:
            kwargs: dict[str, Any] = {
                "model": self.model_name,
                "messages": ollama_messages,
                "options": {"temperature": self._temperature},
            }
            if tools:
                kwargs["tools"] = tools
            return self._client.chat(**kwargs)

        raw = _execute_with_retry(
            provider=self.provider_name,
            model=self.model_name,
            max_retries=self._max_retries,
            operation=_invoke,
        )

        message = raw["message"] if isinstance(raw, dict) else raw.message
        content = (message.get("content") if isinstance(message, dict) else message.content) or ""
        raw_tool_calls = (
            message.get("tool_calls") if isinstance(message, dict) else message.tool_calls
        ) or []

        tool_calls: list[ToolCallRequest] = []
        for idx, tc in enumerate(raw_tool_calls):
            fn = tc["function"] if isinstance(tc, dict) else tc.function
            name = fn["name"] if isinstance(fn, dict) else fn.name
            args = fn["arguments"] if isinstance(fn, dict) else fn.arguments
            tool_calls.append(
                ToolCallRequest(
                    id=f"ollama-call-{idx}",
                    name=str(name),
                    arguments=dict(args) if isinstance(args, dict) else str(args),
                )
            )

        return LLMResponse(
            content=str(content),
            tool_calls=tool_calls,
            provider=self.provider_name,
            model=self.model_name,
        )


class _BaseOpenAIChatClient:
    """Shared chat execution logic for OpenAI and Azure OpenAI clients."""

    def __init__(
        self,
        provider_name: str,
        model_name: str,
        client: openai.OpenAI,
        temperature: float,
        max_retries: int,
    ) -> None:
        self.provider_name = provider_name
        self.model_name = model_name
        self._client = client
        self._temperature = temperature
        self._max_retries = max_retries

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> LLMResponse:
        openai_messages = _to_openai_messages(messages)

        def _invoke() -> Any:
            kwargs: dict[str, Any] = {
                "model": self.model_name,
                "messages": openai_messages,
                "temperature": self._temperature,
            }
            if tools:
                kwargs["tools"] = tools
                kwargs["tool_choice"] = "auto"
            return self._client.chat.completions.create(**kwargs)

        raw = _execute_with_retry(
            provider=self.provider_name,
            model=self.model_name,
            max_retries=self._max_retries,
            operation=_invoke,
        )

        choice = raw.choices[0].message
        content = choice.content or ""
        tool_calls: list[ToolCallRequest] = []
        for tc in choice.tool_calls or []:
            tool_calls.append(
                ToolCallRequest(
                    id=tc.id,
                    name=tc.function.name,
                    arguments=tc.function.arguments,
                )
            )

        return LLMResponse(
            content=content,
            tool_calls=tool_calls,
            provider=self.provider_name,
            model=self.model_name,
        )


class OpenAIChatClient(_BaseOpenAIChatClient):
    """Chat client backed by the OpenAI API."""

    def __init__(self, settings: Settings) -> None:
        api_key = settings.openai_api_key.get_secret_value() if settings.openai_api_key else ""
        if not api_key.strip():
            raise ConfigurationError("OPENAI_API_KEY must be set when LLM_PROVIDER='openai'.")
        client = openai.OpenAI(
            api_key=api_key,
            base_url=settings.openai_base_url or None,
            timeout=settings.llm_timeout_seconds,
            max_retries=0,
        )
        super().__init__(
            provider_name="openai",
            model_name=settings.llm_model,
            client=client,
            temperature=settings.llm_temperature,
            max_retries=settings.llm_max_retries,
        )


class AzureOpenAIChatClient(_BaseOpenAIChatClient):
    """Chat client backed by Azure OpenAI."""

    def __init__(self, settings: Settings) -> None:
        api_key = (
            settings.azure_openai_api_key.get_secret_value()
            if settings.azure_openai_api_key
            else ""
        )
        endpoint = (settings.azure_openai_endpoint or "").strip()
        deployment = (settings.azure_openai_deployment or "").strip()

        missing: list[str] = []
        if not api_key.strip():
            missing.append("AZURE_OPENAI_API_KEY")
        if not endpoint:
            missing.append("AZURE_OPENAI_ENDPOINT")
        if not deployment:
            missing.append("AZURE_OPENAI_DEPLOYMENT")
        if missing:
            raise ConfigurationError(
                f"Missing required Azure OpenAI settings: {', '.join(missing)}."
            )

        client = openai.AzureOpenAI(
            api_key=api_key,
            azure_endpoint=endpoint,
            api_version=settings.azure_openai_api_version,
            timeout=settings.llm_timeout_seconds,
            max_retries=0,
        )
        super().__init__(
            provider_name="azure_openai",
            model_name=deployment,
            client=client,
            temperature=settings.llm_temperature,
            max_retries=settings.llm_max_retries,
        )


def create_llm_client(settings: Settings) -> LLMClient:
    """Instantiate the configured LLMClient for the active provider."""
    if settings.llm_provider == "ollama":
        return OllamaChatClient(settings)
    if settings.llm_provider == "openai":
        return OpenAIChatClient(settings)
    if settings.llm_provider == "azure_openai":
        return AzureOpenAIChatClient(settings)
    raise ConfigurationError(f"Unsupported LLM provider: {settings.llm_provider}")
