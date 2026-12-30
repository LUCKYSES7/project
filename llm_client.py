"""Unified multi-provider async LLM client with streaming, token usage callbacks, and pricing."""

from __future__ import annotations

import contextvars
import inspect
import json
import os
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, AsyncIterator, Awaitable, Callable, Dict, Optional, Tuple, Union

import httpx

# Tracks which logical core ("main" | "sub_a" | "sub_b") is making the current LLM request
CURRENT_CORE_VAR: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar(
    "tricore_current_core", default=None
)

CORE_API_KEY_ENVS: Dict[str, str] = {
    "main": "MAIN_API_KEY",
    "sub_a": "SUB_A_API_KEY",
    "sub_b": "SUB_B_API_KEY",
}

CORE_BASE_URL_ENVS: Dict[str, str] = {
    "main": "MAIN_BASE_URL",
    "sub_a": "SUB_A_BASE_URL",
    "sub_b": "SUB_B_BASE_URL",
}

# USD per 1M tokens: (input_price_usd, output_price_usd)
MODEL_PRICING_PER_1M: Dict[str, Tuple[float, float]] = {
    # OpenAI
    "openai:gpt-4o": (2.50, 10.00),
    "openai:gpt-4o-mini": (0.15, 0.60),
    "openai:gpt-4.1": (2.00, 8.00),
    "openai:gpt-4.1-mini": (0.40, 1.60),
    "openai:o3-mini": (1.10, 4.40),
    # DeepSeek
    "deepseek:deepseek-reasoner": (0.55, 2.19),
    "deepseek:deepseek-chat": (0.27, 1.10),
    # Qwen (Alibaba DashScope OpenAI-compatible)
    "qwen:qwen-max": (1.60, 6.40),
    "qwen:qwen-plus": (0.40, 1.20),
    "qwen:qwen-turbo": (0.05, 0.20),
    "qwen:qwen2.5-72b-instruct": (0.55, 1.65),
    "qwen:qwen2.5-7b-instruct": (0.07, 0.14),
    # Kimi / Moonshot
    "kimi:moonshot-v1-8k": (0.80, 0.80),
    "kimi:moonshot-v1-32k": (1.60, 1.60),
    "kimi:moonshot-v1-128k": (4.00, 4.00),
    "moonshot:moonshot-v1-8k": (0.80, 0.80),
    "moonshot:moonshot-v1-32k": (1.60, 1.60),
    "moonshot:moonshot-v1-128k": (4.00, 4.00),
    # Google Gemini (OpenAI-compatible endpoint)
    "gemini:gemini-2.5-pro": (1.25, 10.00),
    "gemini:gemini-2.5-flash": (0.15, 0.60),
    "gemini:gemini-2.0-flash": (0.10, 0.40),
    # Built-in mock / test models
    "mock:main-pro": (2.50, 10.00),
    "mock:sub-a-fast": (0.15, 0.60),
    "mock:sub-b-lite": (0.05, 0.20),
}

DEFAULT_PRICING: Tuple[float, float] = (0.50, 1.50)


def estimate_tokens(text: str) -> int:
    """Zero-dependency lightweight token estimator:
    non-ASCII char = 0.75 tokens, ASCII char = 0.25 tokens, minimum 1.
    """
    if not text:
        return 1
    total = 0.0
    for ch in text:
        total += 0.25 if ord(ch) < 128 else 0.75
    return max(1, int(round(total)))


def get_model_pricing(model: str) -> Tuple[float, float]:
    """Return (input_usd_per_1m, output_usd_per_1m) for a `<provider>:<model>` identifier."""
    if model in MODEL_PRICING_PER_1M:
        return MODEL_PRICING_PER_1M[model]
    lower = model.lower()
    for key, pricing in MODEL_PRICING_PER_1M.items():
        if key.lower() == lower:
            return pricing
    return DEFAULT_PRICING


@dataclass
class TokenUsage:
    model: str
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float

    @classmethod
    def build(cls, model: str, prompt_tokens: int, completion_tokens: int) -> "TokenUsage":
        p_tok = max(0, int(prompt_tokens))
        c_tok = max(0, int(completion_tokens))
        in_price, out_price = get_model_pricing(model)
        cost = (p_tok / 1_000_000.0) * in_price + (c_tok / 1_000_000.0) * out_price
        return cls(
            model=model,
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            cost_usd=round(cost, 8),
        )


UsageCallback = Callable[[TokenUsage], Union[Awaitable[None], None]]


async def _emit_usage(on_usage: Optional[UsageCallback], usage: TokenUsage) -> None:
    if on_usage is None:
        return
    result = on_usage(usage)
    if inspect.isawaitable(result):
        await result


class LLMClient(ABC):
    """Abstract async LLM client interface for production and smoke-test injection."""

    @abstractmethod
    async def complete(
        self,
        model: str,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int = 1500,
        json_mode: bool = False,
        temperature: float = 0.3,
        on_usage: Optional[UsageCallback] = None,
    ) -> str:
        raise NotImplementedError

    @abstractmethod
    async def stream_complete(
        self,
        model: str,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int = 2000,
        temperature: float = 0.3,
        on_usage: Optional[UsageCallback] = None,
    ) -> AsyncIterator[str]:
        if False:  # pragma: no cover
            yield ""
        raise NotImplementedError


PROVIDER_DEFAULTS: Dict[str, Dict[str, Any]] = {
    "openai": {
        "base_url_env": "OPENAI_BASE_URL",
        "default_base_url": "https://api.openai.com/v1",
        "api_key_envs": ("OPENAI_API_KEY",),
    },
    "deepseek": {
        "base_url_env": "DEEPSEEK_BASE_URL",
        "default_base_url": "https://api.deepseek.com/v1",
        "api_key_envs": ("DEEPSEEK_API_KEY",),
    },
    "qwen": {
        "base_url_env": "QWEN_BASE_URL",
        "default_base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "api_key_envs": ("QWEN_API_KEY", "DASHSCOPE_API_KEY"),
    },
    "kimi": {
        "base_url_env": "MOONSHOT_BASE_URL",
        "default_base_url": "https://api.moonshot.cn/v1",
        "api_key_envs": ("KIMI_API_KEY", "MOONSHOT_API_KEY"),
    },
    "moonshot": {
        "base_url_env": "MOONSHOT_BASE_URL",
        "default_base_url": "https://api.moonshot.cn/v1",
        "api_key_envs": ("MOONSHOT_API_KEY", "KIMI_API_KEY"),
    },
    "gemini": {
        "base_url_env": "GEMINI_BASE_URL",
        "default_base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
        "api_key_envs": ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
    },
}


class MultiProviderLLMClient(LLMClient):
    """Unified OpenAI-compatible async HTTP client supporting OpenAI, DeepSeek, Qwen, Kimi, and Gemini."""

    def __init__(self, timeout_seconds: float = 90.0) -> None:
        self.timeout = httpx.Timeout(timeout_seconds, connect=15.0)
        self._client: Optional[httpx.AsyncClient] = None

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(timeout=self.timeout)
        return self._client

    async def aclose(self) -> None:
        if self._client is not None and not self._client.is_closed:
            await self._client.aclose()

    @staticmethod
    def parse_model(model: str) -> Tuple[str, str]:
        if ":" in model:
            provider, model_name = model.split(":", 1)
            return provider.strip().lower(), model_name.strip()
        return "openai", model.strip()

    @classmethod
    def resolve_endpoint(cls, model: str, core: Optional[str] = None) -> Tuple[str, str, str]:
        provider, model_name = cls.parse_model(model)
        active_core = core or CURRENT_CORE_VAR.get()
        cfg = PROVIDER_DEFAULTS.get(provider)

        if cfg is None:
            # Support custom OpenAI-compatible providers via <PROVIDER>_BASE_URL & <PROVIDER>_API_KEY
            prefix = provider.upper()
            base_url = os.getenv(f"{prefix}_BASE_URL") or os.getenv(
                "OPENAI_BASE_URL", "https://api.openai.com/v1"
            )
            api_key = os.getenv(f"{prefix}_API_KEY") or os.getenv("OPENAI_API_KEY", "")
        else:
            base_url = os.getenv(cfg["base_url_env"], cfg["default_base_url"]) or cfg["default_base_url"]
            api_key = ""
            for env_name in cfg["api_key_envs"]:
                val = os.getenv(env_name, "").strip()
                if val:
                    api_key = val
                    break

        # Per-core override takes precedence when configured in Web UI or .env
        if active_core in CORE_API_KEY_ENVS:
            core_key = os.getenv(CORE_API_KEY_ENVS[active_core], "").strip()
            if core_key:
                api_key = core_key
            core_base = os.getenv(CORE_BASE_URL_ENVS[active_core], "").strip()
            if core_base:
                base_url = core_base

        if not api_key:
            core_hint = f" (core '{active_core}')" if active_core else ""
            raise RuntimeError(
                f"Missing API key for provider '{provider}'{core_hint} (model '{model}'). "
                f"请在网页「配置 API 密钥」中填入对应核心的 API 密钥。"
            )

        endpoint = base_url.rstrip("/") + "/chat/completions"
        return endpoint, api_key, model_name

    @staticmethod
    def _effective_max_tokens(model_name: str, requested: int) -> int:
        lower = model_name.lower()
        if any(tag in lower for tag in ("reasoner", "-r1", "qwq", "o1", "o3", "2.5-pro", "thinking")):
            return max(requested, 8192)
        return requested

    async def complete(
        self,
        model: str,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int = 1500,
        json_mode: bool = False,
        temperature: float = 0.3,
        on_usage: Optional[UsageCallback] = None,
    ) -> str:
        endpoint, api_key, model_name = self.resolve_endpoint(model)
        eff_max = self._effective_max_tokens(model_name, max_tokens)
        payload: Dict[str, Any] = {
            "model": model_name,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "max_tokens": eff_max,
            "temperature": temperature,
            "stream": False,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}

        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }

        client = self._get_client()
        resp = await client.post(endpoint, headers=headers, json=payload)
        resp.raise_for_status()
        data = resp.json()

        choices = data.get("choices") or []
        content = ""
        if choices:
            message = choices[0].get("message") or {}
            content = message.get("content") or message.get("reasoning_content") or ""

        raw_usage = data.get("usage") or {}
        prompt_tokens = raw_usage.get("prompt_tokens")
        completion_tokens = raw_usage.get("completion_tokens")
        if not prompt_tokens or not completion_tokens:
            prompt_tokens = estimate_tokens(system_prompt) + estimate_tokens(user_prompt)
            completion_tokens = estimate_tokens(content)

        await _emit_usage(on_usage, TokenUsage.build(model, prompt_tokens, completion_tokens))
        return content

    async def stream_complete(
        self,
        model: str,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int = 2000,
        temperature: float = 0.3,
        on_usage: Optional[UsageCallback] = None,
    ) -> AsyncIterator[str]:
        endpoint, api_key, model_name = self.resolve_endpoint(model)
        eff_max = self._effective_max_tokens(model_name, max_tokens)
        payload: Dict[str, Any] = {
            "model": model_name,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "max_tokens": eff_max,
            "temperature": temperature,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }

        client = self._get_client()
        collected_chunks: list[str] = []
        reasoning_chunks: list[str] = []
        usage_reported = False

        async with client.stream("POST", endpoint, headers=headers, json=payload) as resp:
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                if not line:
                    continue
                if not line.startswith("data:"):
                    continue
                raw = line[5:].strip()
                if not raw or raw == "[DONE]":
                    continue
                try:
                    chunk = json.loads(raw)
                except json.JSONDecodeError:
                    continue

                raw_usage = chunk.get("usage")
                if isinstance(raw_usage, dict) and (
                    raw_usage.get("prompt_tokens") or raw_usage.get("completion_tokens")
                ):
                    usage_reported = True
                    await _emit_usage(
                        on_usage,
                        TokenUsage.build(
                            model,
                            raw_usage.get("prompt_tokens", 0),
                            raw_usage.get("completion_tokens", 0),
                        ),
                    )

                choices = chunk.get("choices") or []
                if choices:
                    delta = choices[0].get("delta") or {}
                    text = delta.get("content")
                    if text:
                        collected_chunks.append(text)
                        yield text
                    else:
                        rc = delta.get("reasoning_content")
                        if rc:
                            reasoning_chunks.append(rc)

        # Fallback if a reasoning model exhausted tokens before emitting content
        if not collected_chunks and reasoning_chunks:
            fallback_text = "".join(reasoning_chunks)
            collected_chunks.append(fallback_text)
            yield fallback_text

        if not usage_reported:
            prompt_tokens = estimate_tokens(system_prompt) + estimate_tokens(user_prompt)
            completion_tokens = estimate_tokens("".join(collected_chunks))
            await _emit_usage(on_usage, TokenUsage.build(model, prompt_tokens, completion_tokens))
