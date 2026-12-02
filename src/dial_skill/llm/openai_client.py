"""Async OpenAI client with Structured Outputs, retries, USD cost tracking, and SQLite cache."""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from dataclasses import dataclass, field
from typing import Any, Sequence

import httpx
from openai import (
    APIConnectionError,
    APITimeoutError,
    AsyncOpenAI,
    BadRequestError,
    InternalServerError,
    RateLimitError,
)
from pydantic import BaseModel
from tenacity import (
    AsyncRetrying,
    retry_if_exception,
    stop_after_attempt,
    wait_random_exponential,
)

from dial_skill.config import ModelsConfig, load_models_config
from dial_skill.utils.cache import SQLiteAPICache, compute_prompt_hash
from dial_skill.utils.secrets import load_openai_api_key, load_openai_api_keys, mask_secret

logger = logging.getLogger(__name__)

_TRANSIENT_ERRORS = (
    RateLimitError,
    APITimeoutError,
    APIConnectionError,
    InternalServerError,
    TimeoutError,
    httpx.TimeoutException,
    httpx.TransportError,
    OSError,
)


def _is_quota_exhausted_error(exc: BaseException) -> bool:
    """Return True for permanent billing/credit exhaustion (429 insufficient_quota / credit_balance_exhausted)."""
    if not isinstance(exc, RateLimitError):
        return False
    msg = str(exc).lower()
    body = getattr(exc, "body", None)
    body_str = json.dumps(body).lower() if isinstance(body, dict) else str(body or "").lower()
    hay = f"{msg} {body_str}"
    return any(
        tok in hay
        for tok in (
            "insufficient_quota",
            "credit_balance_exhausted",
            "exceeded your current quota",
            "billing_hard_limit_reached",
        )
    )


def _is_retryable_error(exc: BaseException) -> bool:
    """Retry transient network/rate-limit errors, but fail fast on permanent quota exhaustion."""
    return isinstance(exc, _TRANSIENT_ERRORS) and not _is_quota_exhausted_error(exc)


class LLMCallResult(BaseModel):
    content: str = ""
    parsed_json: dict[str, Any] | None = None
    tool_calls: list[dict[str, Any]] = []
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0
    uncached_cost_usd: float = 0.0
    elapsed_sec: float = 0.0
    from_cache: bool = False


@dataclass
class UsageTracker:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_cost_usd: float = 0.0
    uncached_cost_usd: float = 0.0
    api_calls: int = 0
    cache_hits: int = 0
    model_elapsed_sec: float = 0.0
    per_model_calls: dict[str, int] = field(default_factory=dict)

    def record(self, res: LLMCallResult) -> None:
        self.uncached_cost_usd += res.uncached_cost_usd
        if res.from_cache:
            self.cache_hits += 1
        else:
            self.api_calls += 1
            self.prompt_tokens += res.prompt_tokens
            self.completion_tokens += res.completion_tokens
            self.total_cost_usd += res.cost_usd
            self.model_elapsed_sec += res.elapsed_sec
            self.per_model_calls[res.model] = self.per_model_calls.get(res.model, 0) + 1


def _extract_json_object(text: str) -> dict[str, Any]:
    """Parse strict JSON text, stripping optional <think> blocks and markdown code fences."""
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
    stripped = cleaned.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```(?:json)?\s*", "", stripped)
        stripped = re.sub(r"\s*```$", "", stripped)
    try:
        obj = json.loads(stripped)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{.*\}", stripped, flags=re.DOTALL)
    if match:
        obj = json.loads(match.group(0))
        if isinstance(obj, dict):
            return obj
    raise ValueError(f"Could not parse JSON object from model response: {text[:200]!r}")


def _is_openai_api_provider(provider_name: str) -> bool:
    """Return True for official OpenAI and OpenAI-native relays (e.g. 'openai', 'openai_relay')."""
    p = (provider_name or "").lower()
    return p == "openai" or p.startswith("openai_")


def _uses_max_completion_tokens(model: str, provider_name: str) -> bool:
    if not _is_openai_api_provider(provider_name):
        return False
    m = model.lower()
    return m.startswith(("gpt-5", "gpt-6", "o1", "o3", "o4"))


def _default_json_max_tokens(model: str, provider_name: str) -> int | None:
    """Return a safe output cap for JSON calls: None for AutoDL/o-series reasoning models, 1536 for GPT-4/5/6 chat.

    Explicitly capping GPT-5/GPT-6 structured JSON calls (via `max_completion_tokens=1536`) also prevents
    New-API relays (e.g., SnapTokenFlow) from pre-charging ~$0.45+ per request on unbounded output budgets.
    """
    m = model.lower()
    if (
        not _is_openai_api_provider(provider_name)
        or m.startswith(("o1", "o3", "o4"))
        or any(tok in m for tok in ("deepseek", "glm", "qwen", "reason", "think", "r1"))
    ):
        return None
    return 1536


def _default_text_max_tokens(model: str, provider_name: str) -> int | None:
    """Return a generous output cap (2048) for OpenAI relay text/tool calls to avoid New-API huge pre-charge holds."""
    if (provider_name or "").lower() != "openai_relay":
        return None
    m = model.lower()
    if m.startswith(("o1", "o3", "o4")) or any(tok in m for tok in ("deepseek", "glm", "qwen", "reason", "think", "r1")):
        return None
    return 2048


def _build_schema_keys_hint(response_format: dict[str, Any] | None) -> str:
    """Summarize exact JSON schema keys for gateways that downgrade `json_schema` -> `json_object`."""
    if not isinstance(response_format, dict) or response_format.get("type") != "json_schema":
        return ""
    js = response_format.get("json_schema")
    if not isinstance(js, dict):
        return ""
    schema = js.get("schema")
    if not isinstance(schema, dict):
        return ""
    props = schema.get("properties")
    if not isinstance(props, dict) or not props:
        return ""
    required = list(schema.get("required") or props.keys())
    parts: list[str] = []
    for k in required:
        spec = props.get(k) or {}
        if isinstance(spec, dict) and "enum" in spec:
            opts = "|".join(str(v) for v in spec["enum"])
            parts.append(f'"{k}" ({opts})')
        elif isinstance(spec, dict) and spec.get("type"):
            parts.append(f'"{k}" ({spec["type"]})')
        else:
            parts.append(f'"{k}"')
    return (
        "\n\nSTRICT JSON FORMAT: Return ONLY a single valid JSON object with EXACT keys: "
        + ", ".join(parts)
        + ". Keep string fields concise (<= 2 sentences)."
    )


def _inject_system_hint(messages: list[dict[str, Any]], hint: str) -> list[dict[str, Any]]:
    if not hint:
        return messages
    out = [dict(m) for m in messages]
    for m in out:
        if m.get("role") == "system" and isinstance(m.get("content"), str):
            m["content"] = m["content"] + hint
            return out
    out.insert(0, {"role": "system", "content": hint.strip()})
    return out


_OPENAI_STRICT_UNSUPPORTED_SCHEMA_KEYS = frozenset(
    {
        "minimum",
        "maximum",
        "exclusiveMinimum",
        "exclusiveMaximum",
        "minLength",
        "maxLength",
        "minItems",
        "maxItems",
        "pattern",
        "format",
    }
)


def _sanitize_openai_strict_schema(obj: Any) -> Any:
    """Strip JSON Schema keywords rejected by OpenAI `strict: true` Structured Outputs without mutating caller schema."""
    if isinstance(obj, dict):
        return {
            k: _sanitize_openai_strict_schema(v)
            for k, v in obj.items()
            if k not in _OPENAI_STRICT_UNSUPPORTED_SCHEMA_KEYS
        }
    if isinstance(obj, list):
        return [_sanitize_openai_strict_schema(item) for item in obj]
    return obj


def _prepare_outgoing_response_format(
    response_format: dict[str, Any] | None,
    provider_name: str,
) -> dict[str, Any] | None:
    if response_format is None:
        return None
    if not _is_openai_api_provider(provider_name) and response_format.get("type") == "json_schema":
        return {"type": "json_object"}
    if _is_openai_api_provider(provider_name) and response_format.get("type") == "json_schema":
        js = response_format.get("json_schema")
        if isinstance(js, dict) and "schema" in js:
            return {
                **response_format,
                "json_schema": {
                    **js,
                    "schema": _sanitize_openai_strict_schema(js["schema"]),
                },
            }
    return response_format


class OpenAIClient:
    """Async OpenAI (and OpenAI-compatible gateway) wrapper enforcing caching, retries, concurrency, and USD tracking."""

    def __init__(
        self,
        api_key: str | None = None,
        models_cfg: ModelsConfig | None = None,
        cache: SQLiteAPICache | None = None,
        async_client: Any | None = None,
        max_retries: int = 7,
        timeout_sec: float | None = None,
        base_url: str | None = None,
        provider_name: str = "openai",
        fallback_api_keys: Sequence[str] | None = None,
        model_aliases: dict[str, str] | None = None,
    ) -> None:
        self.models_cfg = models_cfg or load_models_config()
        self.cache = cache if cache is not None else SQLiteAPICache()
        self._api_key = api_key if api_key is not None else load_openai_api_key(required=False)
        self._client = async_client
        self._custom_async_client = async_client is not None
        self._max_retries = max_retries
        self._timeout_sec = timeout_sec
        self._base_url = base_url
        self.provider_name = provider_name
        self.model_aliases: dict[str, str] = {
            str(k): str(v) for k, v in (model_aliases or {}).items() if str(k).strip() and str(v).strip()
        }
        if fallback_api_keys is not None:
            raw_fallbacks = list(fallback_api_keys)
        elif api_key is None and provider_name == "openai" and async_client is None:
            raw_fallbacks = [val for _, val in load_openai_api_keys()]
        else:
            raw_fallbacks = []
        self._fallback_api_keys: list[str] = [
            k.strip() for k in raw_fallbacks if k and k.strip() and k.strip() != (self._api_key or "").strip()
        ]
        self._semaphore = asyncio.Semaphore(max(1, self.models_cfg.openai.max_concurrency))
        self.usage = UsageTracker()

    def resolve_model(self, model: str) -> str:
        """Resolve logical model ID through optional `model_aliases` (used for provisional relay substitutions)."""
        return self.model_aliases.get(model, model)

    def _rotate_api_key(self) -> bool:
        """Switch to the next backup API key on permanent quota exhaustion; returns True if rotated."""
        if self._custom_async_client or not self._fallback_api_keys:
            return False
        next_key = self._fallback_api_keys.pop(0)
        old_masked = mask_secret(self._api_key)
        self._api_key = next_key
        self._client = None
        logger.warning(
            "Provider '%s' key %s exhausted quota; rotating to backup key %s.",
            self.provider_name,
            old_masked,
            mask_secret(next_key),
        )
        return True

    def _effective_timeout_sec(self) -> float:
        return (
            float(self._timeout_sec)
            if self._timeout_sec is not None
            else float(self.models_cfg.openai.timeout_sec)
        )

    def _get_client(self) -> Any:
        if self._client is None:
            if not self._api_key:
                raise RuntimeError(
                    f"API key not found for provider '{self.provider_name}'. "
                    "Set the corresponding env var or place the key file in Drive secrets/."
                )
            eff_timeout = self._effective_timeout_sec()
            init_kwargs: dict[str, Any] = {
                "api_key": self._api_key,
                "timeout": eff_timeout,
                # Disable nested SDK retries so tenacity owns retry budget cleanly (avoids 3x5=15x timeout hangs).
                "max_retries": 0,
            }
            if self._base_url:
                init_kwargs["base_url"] = self._base_url
            self._client = AsyncOpenAI(**init_kwargs)
        return self._client

    def estimate_cost_usd(self, model: str, prompt_tokens: int, completion_tokens: int) -> float:
        pricing = self.models_cfg.openai.pricing_per_1m_tokens
        rates = pricing.get(model) or pricing.get("default") or {"input": 1.0, "output": 4.0}
        in_cost = (prompt_tokens / 1_000_000.0) * float(rates["input"])
        out_cost = (completion_tokens / 1_000_000.0) * float(rates["output"])
        return round(in_cost + out_cost, 8)

    async def list_models(self) -> list[str]:
        client = self._get_client()
        resp = await client.models.list()
        data = getattr(resp, "data", resp)
        return [getattr(m, "id", str(m)) for m in data]

    async def _call_chat_completion(
        self,
        *,
        model: str,
        messages: list[dict[str, Any]],
        temperature: float,
        seed: int | None,
        max_tokens: int | None,
        response_format: dict[str, Any] | None,
        tools: list[dict[str, Any]] | None,
        tool_choice: Any | None,
        use_cache: bool,
    ) -> LLMCallResult:
        wire_model = self.resolve_model(model)
        cache_payload = {
            "messages": messages,
            "response_format": response_format,
            "tools": tools,
            "tool_choice": tool_choice,
            "max_tokens": max_tokens,
        }
        prompt_hash = compute_prompt_hash(cache_payload)

        if use_cache:
            cached = self.cache.get(
                provider=self.provider_name,
                model=wire_model,
                prompt_hash=prompt_hash,
                temperature=temperature,
                seed=seed,
            )
            if cached is not None:
                c_ptok = int(cached.get("prompt_tokens", 0))
                c_ctok = int(cached.get("completion_tokens", 0))
                est_uncached = self.estimate_cost_usd(wire_model, c_ptok, c_ctok)
                res = LLMCallResult(
                    content=cached.get("content", ""),
                    parsed_json=cached.get("parsed_json"),
                    tool_calls=cached.get("tool_calls", []),
                    model=wire_model,
                    prompt_tokens=c_ptok,
                    completion_tokens=c_ctok,
                    cost_usd=0.0,
                    uncached_cost_usd=est_uncached,
                    elapsed_sec=0.0,
                    from_cache=True,
                )
                self.usage.record(res)
                return res

        outgoing_rf = _prepare_outgoing_response_format(response_format, self.provider_name)
        outgoing_messages = messages
        if (
            response_format is not None
            and response_format.get("type") == "json_schema"
            and outgoing_rf is not None
            and outgoing_rf.get("type") == "json_object"
        ):
            outgoing_messages = _inject_system_hint(messages, _build_schema_keys_hint(response_format))

        kwargs: dict[str, Any] = {
            "model": wire_model,
            "messages": outgoing_messages,
            "temperature": temperature,
        }
        if seed is not None:
            kwargs["seed"] = seed
        # Cap output tokens safely when caller leaves max_tokens=None:
        # - JSON on OpenAI/relay GPT-4/5/6 -> 1536 (blocks 32k loops & New-API ~$0.46 pre-charge holds)
        # - Text/tools on OpenAI relays -> 2048 (prevents New-API 403 insufficient_user_quota when balance < $0.47)
        # - AutoDL / o-series reasoning models -> None so <think> never truncates.
        eff_max_tokens = (
            max_tokens
            if max_tokens is not None
            else (
                _default_json_max_tokens(wire_model, self.provider_name)
                if response_format is not None
                else _default_text_max_tokens(wire_model, self.provider_name)
            )
        )
        if eff_max_tokens is not None:
            if _uses_max_completion_tokens(wire_model, self.provider_name):
                kwargs["max_completion_tokens"] = eff_max_tokens
            else:
                kwargs["max_tokens"] = eff_max_tokens
        if outgoing_rf is not None:
            kwargs["response_format"] = outgoing_rf
        has_tool_history = any(
            isinstance(m, dict) and (m.get("role") == "tool" or m.get("tool_calls"))
            for m in messages
        )
        if tools is not None:
            kwargs["tools"] = tools
        if (
            (tools is not None or has_tool_history)
            and _is_openai_api_provider(self.provider_name)
            and wire_model.lower().startswith(("gpt-5.6", "gpt-6"))
        ):
            # GPT-5.6+ rejects function tools / tool histories on /v1/chat/completions unless reasoning_effort='none'
            kwargs["reasoning_effort"] = "none"
        if tool_choice is not None:
            kwargs["tool_choice"] = tool_choice

        hard_timeout = self._effective_timeout_sec() + 5.0

        async def _create_with_compat(call_kwargs: dict[str, Any]) -> Any:
            client = self._get_client()
            cur = dict(call_kwargs)
            for _ in range(5):
                try:
                    return await asyncio.wait_for(
                        client.chat.completions.create(**cur),
                        timeout=hard_timeout,
                    )
                except BadRequestError as exc:
                    err_l = str(exc).lower()
                    changed = False
                    if "max_tokens" in err_l and "max_tokens" in cur:
                        cur["max_completion_tokens"] = cur.pop("max_tokens")
                        changed = True
                    if "reasoning_effort" in err_l:
                        if cur.get("reasoning_effort") != "none" and "none" in err_l:
                            cur["reasoning_effort"] = "none"
                            changed = True
                        elif "reasoning_effort" in cur:
                            cur.pop("reasoning_effort", None)
                            changed = True
                    if "temperature" in err_l and "temperature" in cur:
                        cur.pop("temperature", None)
                        changed = True
                    if "seed" in err_l and "seed" in cur:
                        cur.pop("seed", None)
                        changed = True
                    if (
                        "response_format" in err_l or "json_schema" in err_l or "json_object" in err_l
                    ) and "response_format" in cur:
                        rf_type = (cur["response_format"] or {}).get("type")
                        if rf_type == "json_schema":
                            cur["response_format"] = {"type": "json_object"}
                        else:
                            cur.pop("response_format", None)
                        changed = True
                    if not changed:
                        raise
            return await asyncio.wait_for(
                client.chat.completions.create(**cur),
                timeout=hard_timeout,
            )

        async def _invoke(override_kwargs: dict[str, Any] | None = None) -> Any:
            base_kw = dict(kwargs if override_kwargs is None else override_kwargs)
            while True:
                try:
                    attempt_num = 0
                    async for attempt in AsyncRetrying(
                        reraise=True,
                        stop=stop_after_attempt(self._max_retries),
                        wait=wait_random_exponential(multiplier=1.0, max=25.0),
                        retry=retry_if_exception(_is_retryable_error),
                    ):
                        with attempt:
                            attempt_num += 1
                            run_kw = dict(base_kw)
                            # On repeated retries of a deterministic JSON call, perturb seed/temperature to escape repetition loops.
                            if attempt_num >= 2 and response_format is not None:
                                run_kw.pop("seed", None)
                                if float(run_kw.get("temperature", 0.0) or 0.0) == 0.0:
                                    run_kw["temperature"] = 0.2
                            try:
                                return await _create_with_compat(run_kw)
                            except _TRANSIENT_ERRORS as exc:
                                if not _is_quota_exhausted_error(exc):
                                    logger.warning(
                                        "Transient error on %s/%s (attempt %d/%d): %s: %s",
                                        self.provider_name,
                                        wire_model,
                                        attempt_num,
                                        self._max_retries,
                                        type(exc).__name__,
                                        str(exc)[:180],
                                    )
                                raise
                except RateLimitError as exc:
                    if _is_quota_exhausted_error(exc) and self._rotate_api_key():
                        continue
                    raise

        t0 = time.perf_counter()
        async with self._semaphore:
            response = await _invoke()
            choice = response.choices[0]
            msg = choice.message
            content = msg.content or ""
            # If gateway returned empty/truncated non-JSON for a JSON request, retry up to twice with higher cap & perturbed sampling
            if response_format is not None:
                for retry_idx in range(2):
                    try:
                        parsed_json = _extract_json_object(content) if content else None
                    except ValueError:
                        parsed_json = None
                    if parsed_json is not None:
                        break
                    logger.warning(
                        "Malformed/empty JSON from %s/%s (retry %d/2, finish_reason=%s, len=%d); re-sending with perturbed sampling.",
                        self.provider_name,
                        wire_model,
                        retry_idx + 1,
                        getattr(choice, "finish_reason", None),
                        len(content),
                    )
                    retry_kw = dict(kwargs)
                    retry_kw.pop("seed", None)
                    retry_kw["temperature"] = max(0.3, float(retry_kw.get("temperature", 0.0) or 0.0))
                    if not _is_openai_api_provider(self.provider_name):
                        retry_kw.pop("max_tokens", None)
                        retry_kw.pop("max_completion_tokens", None)
                    elif "max_completion_tokens" in retry_kw:
                        retry_kw["max_completion_tokens"] = max(4096, int(retry_kw["max_completion_tokens"]))
                    elif "max_tokens" in retry_kw:
                        retry_kw["max_tokens"] = max(4096, int(retry_kw["max_tokens"]))
                    response = await _invoke(retry_kw)
                    choice = response.choices[0]
                    msg = choice.message
                    content = msg.content or ""
        elapsed = time.perf_counter() - t0

        extracted_tool_calls: list[dict[str, Any]] = []
        raw_tcs = getattr(msg, "tool_calls", None) or []
        for tc in raw_tcs:
            fn = getattr(tc, "function", None)
            if fn is not None:
                extracted_tool_calls.append(
                    {
                        "id": getattr(tc, "id", ""),
                        "name": getattr(fn, "name", ""),
                        "arguments": getattr(fn, "arguments", "{}"),
                    }
                )
            elif isinstance(tc, dict):
                extracted_tool_calls.append(tc)

        usage_obj = getattr(response, "usage", None)
        p_tok = int(getattr(usage_obj, "prompt_tokens", 0) or 0)
        c_tok = int(getattr(usage_obj, "completion_tokens", 0) or 0)
        cost = self.estimate_cost_usd(wire_model, p_tok, c_tok)

        parsed_json: dict[str, Any] | None = None
        if response_format is not None and content:
            parsed_json = _extract_json_object(content)

        if use_cache:
            self.cache.set(
                provider=self.provider_name,
                model=wire_model,
                prompt_hash=prompt_hash,
                temperature=temperature,
                seed=seed,
                response={
                    "content": content,
                    "parsed_json": parsed_json,
                    "tool_calls": extracted_tool_calls,
                    "prompt_tokens": p_tok,
                    "completion_tokens": c_tok,
                },
            )

        res = LLMCallResult(
            content=content,
            parsed_json=parsed_json,
            tool_calls=extracted_tool_calls,
            model=wire_model,
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            cost_usd=cost,
            uncached_cost_usd=cost,
            elapsed_sec=elapsed,
            from_cache=False,
        )
        self.usage.record(res)
        return res

    async def complete_json(
        self,
        *,
        model: str,
        messages: list[dict[str, Any]],
        json_schema: dict[str, Any] | None = None,
        schema_name: str = "structured_output",
        temperature: float = 0.0,
        seed: int | None = 42,
        max_tokens: int | None = None,
        use_cache: bool = True,
    ) -> LLMCallResult:
        """Execute a structured JSON chat completion with strict JSON schema when provided."""
        if json_schema is not None:
            response_format: dict[str, Any] = {
                "type": "json_schema",
                "json_schema": {
                    "name": schema_name,
                    "strict": True,
                    "schema": json_schema,
                },
            }
        else:
            response_format = {"type": "json_object"}
        res = await self._call_chat_completion(
            model=model,
            messages=messages,
            temperature=temperature,
            seed=seed,
            max_tokens=max_tokens,
            response_format=response_format,
            tools=None,
            tool_choice=None,
            use_cache=use_cache,
        )
        if res.parsed_json is None and res.content:
            res.parsed_json = _extract_json_object(res.content)
        return res

    async def complete_text(
        self,
        *,
        model: str,
        messages: list[dict[str, Any]],
        temperature: float = 0.2,
        seed: int | None = 42,
        max_tokens: int | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: Any | None = None,
        use_cache: bool = True,
    ) -> LLMCallResult:
        """Execute a standard (optionally tool-enabled) chat completion."""
        return await self._call_chat_completion(
            model=model,
            messages=messages,
            temperature=temperature,
            seed=seed,
            max_tokens=max_tokens,
            response_format=None,
            tools=tools,
            tool_choice=tool_choice,
            use_cache=use_cache,
        )
