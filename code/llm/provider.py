from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from typing import Protocol
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


class ProviderError(RuntimeError):
    pass


class ProviderTimeout(ProviderError):
    pass


class ProviderRateLimit(ProviderError):
    pass


class LLMProvider(Protocol):
    available: bool
    model: str

    def generate(self, system_prompt: str, user_prompt: str) -> str: ...


class MultimodalLLMProvider(LLMProvider, Protocol):
    def generate_multimodal(self, system_prompt: str, user_prompt: str,
                            images: list[dict[str, str]]) -> str: ...


@dataclass
class DisabledProvider:
    reason: str = "LLM provider is disabled or credentials are unavailable."
    model: str = "unavailable"
    available: bool = False

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        raise ProviderError(self.reason)


class MockProvider:
    """Deterministic test adapter; each call consumes the next configured response."""

    available = True

    def __init__(self, responses: list[str | Exception], model: str = "mock-model"):
        self.responses = list(responses)
        self.model = model
        self.calls: list[tuple[str, str]] = []
        self.multimodal_calls: list[tuple[str, str, list[dict[str, str]]]] = []

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        self.calls.append((system_prompt, user_prompt))
        return self._next_response()

    def generate_multimodal(self, system_prompt: str, user_prompt: str,
                            images: list[dict[str, str]]) -> str:
        self.calls.append((system_prompt, user_prompt))
        self.multimodal_calls.append((system_prompt, user_prompt, list(images)))
        return self._next_response()

    def _next_response(self) -> str:
        if not self.responses:
            raise ProviderError("MockProvider has no response configured.")
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


class OpenAICompatibleProvider:
    """Small OpenAI Chat Completions adapter using only the Python standard library."""

    available = True

    def __init__(self, api_key: str, model: str, *, endpoint: str, timeout: float = 30,
                 retries: int = 2):
        self._api_key = api_key
        self.model = model
        self.endpoint = endpoint
        self.timeout = max(0.1, float(timeout))
        self.retries = max(0, min(int(retries), 5))

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        return self._complete([
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ])

    def generate_multimodal(self, system_prompt: str, user_prompt: str,
                            images: list[dict[str, str]]) -> str:
        content: list[dict] = [{"type": "text", "text": user_prompt}]
        for image in images:
            encoded = image["data_base64"]
            content.append({"type": "image_url", "image_url": {
                "url": f"data:{image.get('mime_type', 'image/jpeg')};base64,{encoded}",
                "detail": "low",
            }})
        return self._complete([
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": content},
        ])

    def _complete(self, messages: list[dict]) -> str:
        payload = json.dumps({
            "model": self.model,
            "temperature": 0,
            "response_format": {"type": "json_object"},
            "messages": messages,
        }).encode("utf-8")
        request = Request(self.endpoint, data=payload, method="POST", headers={
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        })
        last_error: ProviderError | None = None
        for attempt in range(self.retries + 1):
            try:
                with urlopen(request, timeout=self.timeout) as response:
                    body = json.loads(response.read().decode("utf-8"))
                content = body["choices"][0]["message"]["content"]
                if not isinstance(content, str) or not content:
                    raise ProviderError("Provider response did not contain text content.")
                return content
            except HTTPError as exc:
                if exc.code == 429:
                    last_error = ProviderRateLimit("Provider rate limit exceeded.")
                else:
                    detail = ""
                    try:
                        detail = exc.read(1024).decode("utf-8", errors="replace")
                    except Exception:
                        pass
                    last_error = ProviderError(f"Provider returned HTTP {exc.code}: {detail[:300]}")
                    if exc.code < 500:
                        break
            except (TimeoutError, URLError) as exc:
                if isinstance(exc, URLError) and not isinstance(exc.reason, TimeoutError):
                    last_error = ProviderError(f"Provider connection failed: {exc.reason}")
                else:
                    last_error = ProviderTimeout("Provider request timed out.")
            except (KeyError, IndexError, TypeError, json.JSONDecodeError) as exc:
                raise ProviderError(f"Malformed provider response: {exc}") from exc
            if attempt < self.retries:
                time.sleep(min(0.25 * (2 ** attempt), 1.0))
        assert last_error is not None
        raise last_error


def provider_from_env(*, model: str | None = None, timeout: float = 30, retries: int = 2) -> LLMProvider:
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        return DisabledProvider("OPENAI_API_KEY is not configured.")
    model_name = model or os.environ.get("LLM_MODEL") or "gpt-4o-mini"
    endpoint = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1/chat/completions")
    return OpenAICompatibleProvider(api_key, model_name, endpoint=endpoint, timeout=timeout, retries=retries)
