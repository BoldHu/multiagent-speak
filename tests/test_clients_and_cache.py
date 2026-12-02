"""Milestone 1 tests: configs, schemas, secrets, SQLite cache, checkpoints, OpenAI & Jev clients, preflight."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from dial_skill.config import (
    find_repo_root,
    load_dial_skill_config,
    load_experiments_config,
    load_models_config,
)
from dial_skill.llm.jev_client import TriageClient
from dial_skill.llm.openai_client import OpenAIClient
from dial_skill.llm.preflight import load_resolved_models, resolve_model_for_role, run_preflight
from dial_skill.schemas import ACTIVE_SKILLS, ChatMessage, SkillCard
from dial_skill.utils.cache import SQLiteAPICache, compute_prompt_hash
from dial_skill.utils.checkpoint import JsonlCheckpointWriter, load_completed_ids, load_jsonl, save_run_metadata
from dial_skill.utils.secrets import load_jev_api_key, load_openai_api_key, mask_secret


class _FakeCompletions:
    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.calls = 0
        self.last_kwargs: dict[str, Any] = {}

    async def create(self, **kwargs: Any) -> Any:
        self.calls += 1
        self.last_kwargs = dict(kwargs)
        idx = min(self.calls - 1, len(self._responses) - 1)
        content = self._responses[idx]
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=content, tool_calls=None))],
            usage=SimpleNamespace(prompt_tokens=200, completion_tokens=50),
        )


class _FakeModelsAPI:
    def __init__(self, model_ids: list[str]) -> None:
        self._model_ids = model_ids

    async def list(self) -> Any:
        return SimpleNamespace(data=[SimpleNamespace(id=m) for m in self._model_ids])


class _FakeAsyncOpenAI:
    def __init__(self, responses: list[str], model_ids: list[str] | None = None) -> None:
        self.chat = SimpleNamespace(completions=_FakeCompletions(responses))
        self.models = _FakeModelsAPI(model_ids or ["gpt-5.6-luna", "gpt-6.1-terra", "gpt-6.1-sol"])


def test_configs_and_seed_skills_validate() -> None:
    models_cfg = load_models_config()
    dial_cfg = load_dial_skill_config()
    exp_cfg = load_experiments_config()

    assert models_cfg.jev.model == "jev-latest"
    assert "gpt-6-luna" in models_cfg.openai.luna_candidates
    assert dial_cfg.gate.lambda_disruption == 1.0
    assert exp_cfg["seed"] == 42

    seed_path = find_repo_root() / "configs" / "seed_skills_v0.json"
    raw = json.loads(seed_path.read_text(encoding="utf-8"))
    assert raw["version"] == 0
    assert set(raw["skills"].keys()) == set(ACTIVE_SKILLS)
    for name, card_dict in raw["skills"].items():
        card = SkillCard.model_validate(card_dict)
        assert card.name == name
        assert len(card.trigger_conditions) <= 5
        assert len(card.veto_conditions) <= 5
        assert len(card.investigation_plan) <= 4


def test_secret_lookup_priority_and_masking(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TYPESAFE_API_KEY", raising=False)
    monkeypatch.delenv("JEV_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    drive_root = tmp_path / "drive"
    (drive_root / "secrets").mkdir(parents=True)
    ws_root = tmp_path / "ws"
    ws_root.mkdir()

    # Local fallback (tier 4)
    (ws_root / "OPENAI_KEY.txt").write_text("OPENAI_API_KEY=sk-local-12345678\n", encoding="utf-8")
    (ws_root / "JEV_API_KEY.txt").write_text("jev-local-12345678\n", encoding="utf-8")
    assert load_openai_api_key(drive_root=drive_root, workspace_root=ws_root) == "sk-local-12345678"
    assert load_jev_api_key(drive_root=drive_root, workspace_root=ws_root) == "jev-local-12345678"

    # Drive secrets override local (tier 2 > tier 4)
    (drive_root / "secrets" / "OPENAI_KEY.txt").write_text("sk-drive-abcdef99\n", encoding="utf-8")
    assert load_openai_api_key(drive_root=drive_root, workspace_root=ws_root) == "sk-drive-abcdef99"

    # Env overrides Drive (tier 1 > tier 2)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-env-override99")
    assert load_openai_api_key(drive_root=drive_root, workspace_root=ws_root) == "sk-env-override99"
    assert mask_secret("sk-env-override99") == "sk-e...de99"
    assert mask_secret(None) == "<missing>"

    # AutoDL multi-line key file parsing (URLs + model names + key line)
    from dial_skill.utils.secrets import load_autodl_api_key

    monkeypatch.delenv("AUTODL_API_KEY", raising=False)
    (drive_root / "secrets" / "AUTODL_KEY.txt").write_text(
        "https://www.autodl.art/api/v1\nDeepSeek-V4.1-Flash\nGLM-5.3-flash\nKEY=sk-autodl-testkey998877\n",
        encoding="utf-8",
    )
    assert load_autodl_api_key(drive_root=drive_root, workspace_root=ws_root) == "sk-autodl-testkey998877"


def test_numbered_openai_key_priority_and_quota_failfast(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from openai import RateLimitError
    from dial_skill.utils.secrets import describe_secret_sources, load_openai_api_keys

    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY_2", raising=False)

    drive_root = tmp_path / "drive"
    (drive_root / "secrets").mkdir(parents=True)
    ws_root = tmp_path / "ws"
    ws_root.mkdir()

    # Local OPENAI_KEY_2.txt overrides local OPENAI_KEY.txt
    (ws_root / "OPENAI_KEY.txt").write_text("sk-local-old-11111111\n", encoding="utf-8")
    (ws_root / "OPENAI_KEY_2.txt").write_text("sk-local-new-22222222\n", encoding="utf-8")
    assert load_openai_api_key(drive_root=drive_root, workspace_root=ws_root) == "sk-local-new-22222222"
    diag_local = describe_secret_sources(drive_root=drive_root, workspace_root=ws_root)
    assert diag_local["openai"]["source"] == "local:OPENAI_KEY_2.txt"

    # Drive OPENAI_KEY_2.txt overrides Drive OPENAI_KEY.txt and local keys
    (drive_root / "secrets" / "OPENAI_KEY.txt").write_text("sk-drive-old-11111111\n", encoding="utf-8")
    (drive_root / "secrets" / "OPENAI_KEY_2.txt").write_text("sk-drive-new-22222222\n", encoding="utf-8")
    assert load_openai_api_key(drive_root=drive_root, workspace_root=ws_root) == "sk-drive-new-22222222"
    diag_drive = describe_secret_sources(drive_root=drive_root, workspace_root=ws_root)
    assert diag_drive["openai"]["source"] == "drive:OPENAI_KEY_2.txt"

    # Higher numbered key (OPENAI_KEY_3.txt) wins automatically
    (drive_root / "secrets" / "OPENAI_KEY_3.txt").write_text("sk-drive-newest-33333333\n", encoding="utf-8")
    assert load_openai_api_key(drive_root=drive_root, workspace_root=ws_root) == "sk-drive-newest-33333333"
    all_keys = load_openai_api_keys(drive_root=drive_root, workspace_root=ws_root)
    assert [src for src, _ in all_keys[:3]] == [
        "drive:OPENAI_KEY_3.txt",
        "drive:OPENAI_KEY_2.txt",
        "drive:OPENAI_KEY.txt",
    ]

    # Permanent 429 credit_balance_exhausted MUST fail fast (1 attempt, NOT 5 retries!)
    calls = {"n": 0}

    class _QuotaExhaustedCompletions:
        async def create(self, **kwargs: Any) -> Any:
            calls["n"] += 1
            req = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
            resp = httpx.Response(429, request=req)
            raise RateLimitError(
                "Error code: 429 - {'error': {'type': 'insufficient_quota', 'code': 'credit_balance_exhausted'}}",
                response=resp,
                body={"error": {"type": "insufficient_quota", "code": "credit_balance_exhausted"}},
            )

    fake_exhausted = SimpleNamespace(chat=SimpleNamespace(completions=_QuotaExhaustedCompletions()))
    cache = SQLiteAPICache(tmp_path / "quota_cache.sqlite")
    client = OpenAIClient(api_key="sk-empty", cache=cache, async_client=fake_exhausted, max_retries=5)
    with pytest.raises(RateLimitError):
        asyncio.run(
            client.complete_text(
                model="gpt-4.1-mini",
                messages=[{"role": "user", "content": "ping"}],
                use_cache=False,
            )
        )
    assert calls["n"] == 1
    cache.close()


def test_openai_strict_schema_sanitization_default_max_tokens_and_cache_compat(tmp_path: Path) -> None:
    from dial_skill.prompts.templates import PROACT_JSON_SCHEMA

    fake_oai = _FakeAsyncOpenAI(
        [
            json.dumps(
                {
                    "breakdown_detected": False,
                    "breakdown_type": "none",
                    "should_intervene": False,
                    "intervention_confidence": 0.12,
                    "target_skill": "none",
                    "rationale": "Routine chat.",
                }
            )
        ]
    )
    cache = SQLiteAPICache(tmp_path / "strict_cache.sqlite")
    client = OpenAIClient(api_key="test-key", cache=cache, async_client=fake_oai)

    res = asyncio.run(
        client.complete_json(
            model="gpt-4.1",
            messages=[{"role": "user", "content": "hi"}],
            json_schema=PROACT_JSON_SCHEMA,
            schema_name="b2_proact_breakdown_gate",
            temperature=0.0,
            seed=42,
        )
    )
    assert res.parsed_json is not None and res.parsed_json["breakdown_type"] == "none"
    sent_kw = fake_oai.chat.completions.last_kwargs
    # Default protective max_tokens=1536 applied to JSON calls without mutating cache key
    assert sent_kw["max_tokens"] == 1536
    sent_props = sent_kw["response_format"]["json_schema"]["schema"]["properties"]
    assert "minimum" not in sent_props["intervention_confidence"]
    assert "maximum" not in sent_props["intervention_confidence"]
    assert "maxLength" not in sent_props["rationale"]
    # Original schema dict untouched
    assert "maxLength" in PROACT_JSON_SCHEMA["properties"]["rationale"]

    # Cache hit works seamlessly with original cache_payload
    res2 = asyncio.run(
        client.complete_json(
            model="gpt-4.1",
            messages=[{"role": "user", "content": "hi"}],
            json_schema=PROACT_JSON_SCHEMA,
            schema_name="b2_proact_breakdown_gate",
            temperature=0.0,
            seed=42,
        )
    )
    assert res2.from_cache is True
    assert fake_oai.chat.completions.calls == 1

    # AutoDL reasoning model (DeepSeek-V4.1-Flash) gets 4096 cap, exact schema key hints on json_object downgrade,
    # and auto-expands to 6144 tokens on truncated JSON retry!
    from dial_skill.prompts.templates import ADVOCATE_JSON_SCHEMA

    fake_adl = _FakeAsyncOpenAI(
        [
            '{"advocate_score": 0.85, "unmitigated_loss": "truncated mid-sentence',
            '<think>reasoning...</think>{"advocate_score": 0.85, "unmitigated_loss": "Open factual question.", '
            '"recommended_skill": "explain", "minimum_effective_channel": "THREAD_BRIEF", "cited_evidence_ids": ["m1"]}',
        ]
    )
    adl_client = OpenAIClient(
        api_key="adl-key",
        cache=cache,
        async_client=fake_adl,
        base_url="https://www.autodl.art/api/v1",
        provider_name="autodl",
    )
    res_adl = asyncio.run(
        adl_client.complete_json(
            model="DeepSeek-V4.1-Flash",
            messages=[
                {"role": "system", "content": "Evaluate as ADVOCATE."},
                {"role": "user", "content": "SLATE"},
            ],
            json_schema=ADVOCATE_JSON_SCHEMA,
            schema_name="dial_skill_advocate",
            temperature=0.0,
            seed=42,
        )
    )
    assert res_adl.parsed_json is not None
    assert res_adl.parsed_json["advocate_score"] == 0.85
    assert fake_adl.chat.completions.calls == 2
    assert "max_tokens" not in fake_adl.chat.completions.last_kwargs
    sys_sent = fake_adl.chat.completions.last_kwargs["messages"][0]["content"]
    assert '"advocate_score"' in sys_sent and '"unmitigated_loss"' in sys_sent
    cache.close()


def test_sqlite_cache_five_tuple_key_and_persistence(tmp_path: Path) -> None:
    db_path = tmp_path / "api_cache.sqlite"
    cache = SQLiteAPICache(db_path)
    ph = compute_prompt_hash({"msg": "hello"})

    assert cache.get("openai", "gpt-6-luna", ph, temperature=0.0, seed=42) is None
    cache.set("openai", "gpt-6-luna", ph, {"ok": True}, temperature=0.0, seed=42)

    assert cache.get("openai", "gpt-6-luna", ph, temperature=0.0, seed=42) == {"ok": True}
    # Changing ANY element of the 5-tuple must miss
    assert cache.get("jev", "gpt-6-luna", ph, temperature=0.0, seed=42) is None
    assert cache.get("openai", "gpt-6.1-terra", ph, temperature=0.0, seed=42) is None
    assert cache.get("openai", "gpt-6-luna", ph, temperature=0.2, seed=42) is None
    assert cache.get("openai", "gpt-6-luna", ph, temperature=0.0, seed=99) is None
    cache.close()

    # Reopen and verify persistence
    cache2 = SQLiteAPICache(db_path)
    assert cache2.get("openai", "gpt-6-luna", ph, temperature=0.0, seed=42) == {"ok": True}
    cache2.close()


def test_atomic_jsonl_checkpoint_resume_and_corrupt_tail(tmp_path: Path) -> None:
    path = tmp_path / "predictions.jsonl"
    writer = JsonlCheckpointWriter(path)
    writer.append({"sample_id": "s1", "val": 1})
    writer.append({"sample_id": "s2", "val": 2})

    # Simulate abrupt Colab disconnect leaving a half-written trailing line
    with path.open("a", encoding="utf-8") as f:
        f.write('{"sample_id": "s3", "val": ')

    completed = load_completed_ids(path)
    assert completed == {"s1", "s2"}
    rows = load_jsonl(path)
    assert len(rows) == 2

    meta_path = save_run_metadata(tmp_path / "run_01", {"mode": "pilot"})
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["config"]["mode"] == "pilot"
    assert "timestamp_utc" in meta


def test_openai_client_structured_json_and_cache_reuse(tmp_path: Path) -> None:
    fake_oai = _FakeAsyncOpenAI(['{"advocate_score": 0.82, "note": "ok"}'])
    cache = SQLiteAPICache(tmp_path / "cache.sqlite")
    client = OpenAIClient(api_key="test-key", cache=cache, async_client=fake_oai)

    async def _run() -> tuple[Any, Any]:
        msgs = [{"role": "user", "content": "score this"}]
        r1 = await client.complete_json(model="gpt-6-luna", messages=msgs, temperature=0.0, seed=42)
        r2 = await client.complete_json(model="gpt-6-luna", messages=msgs, temperature=0.0, seed=42)
        return r1, r2

    r1, r2 = asyncio.run(_run())
    assert r1.parsed_json == {"advocate_score": 0.82, "note": "ok"}
    assert r1.from_cache is False
    assert r1.cost_usd > 0.0
    assert r2.from_cache is True
    assert r2.cost_usd == 0.0
    assert fake_oai.chat.completions.calls == 1
    assert client.usage.api_calls == 1
    assert client.usage.cache_hits == 1

    # Verify <think> tag stripping & separate provider_name cache isolation for AutoDL / non-OpenAI gateways
    fake_think = _FakeAsyncOpenAI(['<think>Let me verify carefully...</think>\n```json\n{"ok": true}\n```'])
    adl_client = OpenAIClient(
        api_key="adl-key",
        cache=cache,
        async_client=fake_think,
        base_url="https://www.autodl.art/api/v1",
        provider_name="autodl",
    )
    r_adl = asyncio.run(
        adl_client.complete_json(
            model="DeepSeek-V4.1-Flash",
            messages=[{"role": "user", "content": "ping"}],
            json_schema={"type": "object", "required": ["ok"], "properties": {"ok": {"type": "boolean"}}},
        )
    )
    assert r_adl.parsed_json == {"ok": True}
    assert adl_client.provider_name == "autodl"

    # Verify GPT-5.6 function tool calls automatically set reasoning_effort='none' for /v1/chat/completions
    fake_tools = _FakeAsyncOpenAI(["Checked DB."])
    oai_tools = OpenAIClient(api_key="test-key", cache=cache, async_client=fake_tools)
    asyncio.run(
        oai_tools.complete_text(
            model="gpt-5.6-luna",
            messages=[{"role": "user", "content": "check invoice"}],
            tools=[{"type": "function", "function": {"name": "ping", "parameters": {"type": "object"}}}],
            use_cache=False,
        )
    )
    assert fake_tools.chat.completions.last_kwargs.get("reasoning_effort") == "none"
    cache.close()


def test_jev_client_success_caching_and_graceful_fallback(tmp_path: Path) -> None:
    msg = ChatMessage(
        msg_id="m_1",
        speaker="alice",
        text="Wait, Stripe shows invoice INV-42 failed—did anyone check why?",
        timestamp="2026-01-01T10:00:00Z",
        channel="#billing",
    )

    # 1. Mocked HTTP Jev success + cache hit
    jev_calls = {"n": 0}

    def _jev_ok_handler(request: httpx.Request) -> httpx.Response:
        jev_calls["n"] += 1
        return httpx.Response(
            200,
            json={
                "answers": {
                    "decision_change": {"probability": 0.88},
                    "stance": {
                        "choice": "need_signal",
                        "probabilities": {
                            "need_signal": 0.85,
                            "defer_or_resolved_signal": 0.05,
                            "scope_risk_signal": 0.05,
                            "background_chatter": 0.05,
                        },
                        "confidence": 0.91,
                    },
                    "skill_hint": {
                        "choice": "diagnose",
                        "probabilities": {"diagnose": 0.7, "check": 0.2, "none": 0.1},
                    },
                    "urgency": {"score": 0.72},
                }
            },
        )

    cache = SQLiteAPICache(tmp_path / "jev_cache.sqlite")
    http_ok = httpx.AsyncClient(transport=httpx.MockTransport(_jev_ok_handler))
    tc_ok = TriageClient(cache=cache, jev_api_key="fake-jev", http_client=http_ok)

    async def _run_ok() -> tuple[Any, Any, Any]:
        t1 = await tc_ok.score_message("#billing", [], msg)
        t2 = await tc_ok.score_message("#billing", [], msg)
        # Sliding-window msg_id shift with identical content MUST hit cache and bind new msg_id!
        shifted_msg = msg.model_copy(update={"msg_id": "m_shifted_99"})
        t3 = await tc_ok.score_message("#billing", [], shifted_msg)
        await http_ok.aclose()
        return t1, t2, t3

    t1, t2, t3 = asyncio.run(_run_ok())
    assert t1.backend == "jev"
    assert t1.stance == "need_signal"
    assert t1.skill_hint == "diagnose"
    assert abs(t1.p_decision_change - 0.88) < 1e-6
    assert t2 == t1
    assert t3.msg_id == "m_shifted_99"
    assert abs(t3.p_decision_change - t1.p_decision_change) < 1e-6
    assert jev_calls["n"] == 1
    assert tc_ok.cache_hits == 2

    # 2. Mocked Jev HTTP 402 quota exhaustion -> graceful OpenAI Luna fallback (Invariant #5)
    fallback_json = json.dumps(
        {
            "p_decision_change": 0.81,
            "stance": "need_signal",
            "stance_probs": {
                "need_signal": 0.80,
                "defer_or_resolved_signal": 0.05,
                "scope_risk_signal": 0.05,
                "background_chatter": 0.10,
            },
            "skill_hint": "diagnose",
            "skill_probs": {
                "find": 0.05,
                "explain": 0.0,
                "analyze": 0.05,
                "check": 0.15,
                "diagnose": 0.70,
                "decide": 0.0,
                "coordinate": 0.0,
                "guard": 0.0,
                "none": 0.05,
            },
            "urgency_score": 0.65,
        }
    )
    fake_oai = _FakeAsyncOpenAI([fallback_json])
    oai_client = OpenAIClient(api_key="test-key", cache=cache, async_client=fake_oai)
    http_402 = httpx.AsyncClient(
        transport=httpx.MockTransport(lambda req: httpx.Response(402, text="quota exceeded"))
    )
    tc_fb = TriageClient(
        cache=SQLiteAPICache(tmp_path / "jev_fb_cache.sqlite"),
        openai_client=oai_client,
        luna_model="gpt-6-luna",
        jev_api_key="fake-jev",
        http_client=http_402,
    )

    async def _run_fb() -> Any:
        item = await tc_fb.score_message("#billing", [], msg)
        await http_402.aclose()
        return item

    fb_item = asyncio.run(_run_fb())
    assert fb_item.backend == "openai_fallback"
    assert fb_item.skill_hint == "diagnose"
    assert fb_item.stance == "need_signal"
    assert tc_fb.fallback_count == 1
    meta = tc_fb.get_run_metadata()
    assert meta["fallback_count"] == 1
    assert meta["jev_circuit_open_reason"] is not None

    # 3. Official typesafe_sdk nouls/choices/scores object schema & timeout fallback
    from dial_skill.llm.jev_client import parse_jev_response_to_triage_item

    sdk_obj = SimpleNamespace(
        nouls={"decision_change": SimpleNamespace(noul=0.91)},
        choices={
            "stance": SimpleNamespace(
                choice="defer_or_resolved_signal",
                probabilities={"need_signal": 0.05, "defer_or_resolved_signal": 0.90, "scope_risk_signal": 0.02, "background_chatter": 0.03},
                confidence=0.94,
            ),
            "skill_hint": SimpleNamespace(
                choice="check",
                probabilities={"check": 0.85, "none": 0.15},
                confidence=0.88,
            ),
        },
        scores={"urgency": SimpleNamespace(score=2.25, legend=["none", "low_async", "medium_thread", "high_immediate"])},
    )
    parsed_sdk = parse_jev_response_to_triage_item(sdk_obj, msg_id="m_sdk", backend="jev")
    assert abs(parsed_sdk.p_decision_change - 0.91) < 1e-6
    assert parsed_sdk.stance == "defer_or_resolved_signal"
    assert parsed_sdk.skill_hint == "check"
    assert abs(parsed_sdk.urgency_score - 0.75) < 1e-6  # 2.25 / 3.0 = 0.75
    assert abs(parsed_sdk.confidence - 0.94) < 1e-6

    # Hanging SDK call MUST time out via asyncio.wait_for and fall back gracefully to OpenAI Luna
    class _HangingSDK:
        async def system_one(self, **kwargs: Any) -> Any:
            await asyncio.sleep(5.0)

    fast_models_cfg = load_models_config()
    tc_timeout = TriageClient(
        models_cfg=fast_models_cfg,
        cache=SQLiteAPICache(tmp_path / "jev_to_cache.sqlite"),
        openai_client=oai_client,
        luna_model="gpt-6-luna",
        jev_api_key="fake-jev",
        sdk_client=_HangingSDK(),
    )
    tc_timeout.models_cfg.jev.timeout_sec = -1.9  # effective wait_for timeout = 0.1s
    to_item = asyncio.run(tc_timeout.score_message("#billing", [], msg))
    assert to_item.backend == "openai_fallback"
    assert tc_timeout.fallback_count == 1
    cache.close()


def test_preflight_resolves_candidates_and_saves_json(tmp_path: Path) -> None:
    fake_oai = _FakeAsyncOpenAI(
        responses=["OK", "OK"],
        model_ids=["gpt-5.6-luna", "gpt-6.1-terra", "gpt-6-astra"],
    )
    cache = SQLiteAPICache(tmp_path / "pf_cache.sqlite")
    oai = OpenAIClient(api_key="test-key", cache=cache, async_client=fake_oai)

    http_ok = httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda req: httpx.Response(
                200,
                json={
                    "answers": {
                        "decision_change": {"probability": 0.9},
                        "stance": {"choice": "need_signal", "probabilities": {"need_signal": 0.9, "background_chatter": 0.1}},
                        "skill_hint": {"choice": "diagnose", "probabilities": {"diagnose": 0.8, "none": 0.2}},
                        "urgency": {"score": 0.7},
                    }
                },
            )
        )
    )
    tc = TriageClient(cache=cache, openai_client=oai, jev_api_key="fake-jev", http_client=http_ok)

    async def _run() -> Any:
        res = await run_preflight(
            drive_root=tmp_path,
            openai_client=oai,
            triage_client=tc,
            probe_chat_completion=True,
        )
        await http_ok.aclose()
        return res

    resolved = asyncio.run(_run())
    assert resolved.luna == "gpt-5.6-luna"
    assert resolved.terra == "gpt-6.1-terra"
    assert resolved.sol == "gpt-6-astra"
    assert resolved.jev_healthy is True
    assert resolved.triage_backend == "jev"

    loaded = load_resolved_models(tmp_path)
    assert loaded is not None
    assert loaded.luna == "gpt-5.6-luna"
    assert resolve_model_for_role("gate", resolved=loaded) == "gpt-5.6-luna"
    assert resolve_model_for_role("executor", resolved=loaded) == "gpt-6.1-terra"
    cache.close()


def test_relay_secret_isolation_model_aliasing_and_layered_replacement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dial_skill.utils.checkpoint import (
        JsonlCheckpointWriter,
        archive_superseded_relay_files,
        load_layered_jsonl,
        stamp_provenance,
        summarize_layer_provenance,
    )
    from dial_skill.utils.secrets import (
        describe_secret_sources,
        load_openai_api_key,
        load_openai_api_keys,
        load_openai_relay_config,
    )

    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY_2", raising=False)
    monkeypatch.delenv("OPENAI_RELAY_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_RELAY_BASE_URL", raising=False)

    drive_root = tmp_path / "drive"
    sec_dir = drive_root / "secrets"
    sec_dir.mkdir(parents=True)
    ws_root = tmp_path / "ws"
    ws_root.mkdir()

    (sec_dir / "OPENAI_KEY.txt").write_text("sk-official-11111111\n", encoding="utf-8")
    (sec_dir / "OPENAI_KEY_2.txt").write_text("sk-official-22222222\n", encoding="utf-8")
    (sec_dir / "OPENAI_KEY_3.txt").write_text(
        'KEY = "sk-relay-33333333"\n'
        'URL_LIST = ["https://ms.snaptokenflow.com", "https://ms.snaptokenflow.com/v1", "https://ms.snaptokenflow.com/v1/chat/completions"]\n'
        'MODEL_LIST = ["gpt-5.4", "gpt-5.6-terra"]\n',
        encoding="utf-8",
    )

    # Official loader MUST skip relay file OPENAI_KEY_3.txt and select OPENAI_KEY_2.txt!
    assert load_openai_api_key(drive_root=drive_root, workspace_root=ws_root) == "sk-official-22222222"
    off_keys = load_openai_api_keys(drive_root=drive_root, workspace_root=ws_root)
    assert [src for src, _ in off_keys] == ["drive:OPENAI_KEY_2.txt", "drive:OPENAI_KEY.txt"]

    # Relay loader MUST extract OPENAI_KEY_3.txt + normalized https://ms.snaptokenflow.com/v1
    relay_cfg = load_openai_relay_config(drive_root=drive_root, workspace_root=ws_root, required=True)
    assert relay_cfg is not None
    assert relay_cfg.api_key == "sk-relay-33333333"
    assert relay_cfg.base_url == "https://ms.snaptokenflow.com/v1"
    assert relay_cfg.source == "drive:OPENAI_KEY_3.txt"

    diag = describe_secret_sources(drive_root=drive_root, workspace_root=ws_root, include_relay=True)
    assert diag["openai"]["source"] == "drive:OPENAI_KEY_2.txt"
    assert diag["openai_relay"]["source"] == "drive:OPENAI_KEY_3.txt"
    assert diag["openai_relay"]["base_url"] == "https://ms.snaptokenflow.com/v1"

    # OpenAIClient with provider_name="openai_relay" + model_aliases keeps strict json_schema & reasoning_effort='none'
    fake_relay = _FakeAsyncOpenAI(['{"status": "ok"}', "Checked."])
    cache = SQLiteAPICache(tmp_path / "relay_cache.sqlite")
    relay_client = OpenAIClient(
        api_key=relay_cfg.api_key,
        base_url=relay_cfg.base_url,
        provider_name="openai_relay",
        model_aliases={"gpt-4.1": "gpt-5.4", "gpt-5.6-terra": "gpt-5.6-terra"},
        cache=cache,
        async_client=fake_relay,
    )
    res_json = asyncio.run(
        relay_client.complete_json(
            model="gpt-4.1",
            messages=[{"role": "user", "content": "check"}],
            json_schema={
                "type": "object",
                "additionalProperties": False,
                "required": ["status"],
                "properties": {"status": {"type": "string", "maxLength": 20}},
            },
        )
    )
    assert res_json.model == "gpt-5.4"
    assert fake_relay.chat.completions.last_kwargs["model"] == "gpt-5.4"
    assert fake_relay.chat.completions.last_kwargs["max_completion_tokens"] == 1536
    assert fake_relay.chat.completions.last_kwargs["response_format"]["type"] == "json_schema"
    assert "maxLength" not in fake_relay.chat.completions.last_kwargs["response_format"]["json_schema"]["schema"]["properties"]["status"]

    res_tool = asyncio.run(
        relay_client.complete_text(
            model="gpt-5.6-terra",
            messages=[{"role": "user", "content": "call ping"}],
            tools=[{"type": "function", "function": {"name": "ping", "parameters": {"type": "object"}}}],
            use_cache=False,
        )
    )
    assert res_tool.model == "gpt-5.6-terra"
    assert fake_relay.chat.completions.last_kwargs.get("max_completion_tokens") == 2048
    assert fake_relay.chat.completions.last_kwargs.get("reasoning_effort") == "none"
    cache.close()

    # Layered JSONL overlay & official replacement verification
    official_p = tmp_path / "official.jsonl"
    relay_p = tmp_path / "relay.jsonl"
    post_off_p = tmp_path / "post_official.jsonl"

    JsonlCheckpointWriter(official_p).append(
        stamp_provenance(
            {"id": "t1", "score": 5.0},
            api_mode="official",
            api_source="official:api.openai.com",
            requested_model="gpt-4.1",
            actual_model="gpt-4.1",
        )
    )
    JsonlCheckpointWriter(relay_p).append(
        stamp_provenance(
            {"id": "t1", "score": 7.0},
            api_mode="relay",
            api_source="relay:https://ms.snaptokenflow.com/v1",
            requested_model="gpt-4.1",
            actual_model="gpt-5.4",
        )
    )
    JsonlCheckpointWriter(relay_p).append(
        stamp_provenance(
            {"id": "t2", "score": 8.0},
            api_mode="relay",
            api_source="relay:https://ms.snaptokenflow.com/v1",
            requested_model="gpt-5.6-terra",
            actual_model="gpt-5.6-terra",
        )
    )

    # NB12 precedence: official overrides relay on t1, relay fills gap t2
    merged_nb12, layers_nb12, src_nb12 = load_layered_jsonl(
        [("relay_provisional", relay_p), ("official", official_p)],
        key_fn=lambda r: r["id"],
    )
    assert merged_nb12["t1"]["score"] == 5.0 and src_nb12["t1"] == "official"
    assert merged_nb12["t2"]["score"] == 8.0 and src_nb12["t2"] == "relay_provisional"
    assert summarize_layer_provenance(src_nb12) == {"official": 1, "relay_provisional": 1}

    # NB11 3-layer precedence: post_official > relay > pre_official
    JsonlCheckpointWriter(post_off_p).append({"id": "t1", "score": 9.0})
    merged_nb11, _, src_nb11 = load_layered_jsonl(
        [("official_pre573", official_p), ("relay_post573", relay_p), ("official_post573", post_off_p)],
        key_fn=lambda r: r["id"],
    )
    assert merged_nb11["t1"]["score"] == 9.0 and src_nb11["t1"] == "official_post573"
    assert merged_nb11["t2"]["score"] == 8.0 and src_nb11["t2"] == "relay_post573"

    # Safe non-destructive archival of superseded relay files
    archived = archive_superseded_relay_files([relay_p], tmp_path / "archive")
    assert len(archived) == 1 and archived[0].is_file() and not relay_p.exists()


def test_gpt5_canonical_reuse_helpers_and_no_gpt41_primary_candidates() -> None:
    from dial_skill.utils.checkpoint import canonicalize_record_model_id, has_expected_primary_judge

    # Primary model candidates must be 100% GPT-5/GPT-6 series (zero retiring gpt-4.1!)
    models_cfg = load_models_config()
    for cand_list in (
        models_cfg.openai.luna_candidates,
        models_cfg.openai.terra_candidates,
        models_cfg.openai.sol_candidates,
    ):
        assert all(not m.startswith("gpt-4.1") for m in cand_list), f"Retiring gpt-4.1 leaked into {cand_list}"

    # Single-backbone provisional relay record normalizes cleanly to its truthful actual_model
    rec_single = {"method": "Reflexion_append_heldout", "model_id": "gpt-4.1", "actual_model": "gpt-5.4"}
    norm_single = canonicalize_record_model_id(rec_single)
    assert norm_single["model_id"] == "gpt-5.4"
    assert rec_single["model_id"] == "gpt-4.1"  # original dict untouched

    # Dual-stage compound model_id ("gpt-4.1+gpt-4.1" -> "gpt-5.4+gpt-5.4", "gpt-4.1-mini+gpt-4.1-mini" -> "gpt-5.4-mini+gpt-5.4-mini")
    rec_dual = {"method": "DIAL_Collab_full", "model_id": "gpt-4.1+gpt-4.1", "actual_model": "gpt-5.4"}
    assert canonicalize_record_model_id(rec_dual)["model_id"] == "gpt-5.4+gpt-5.4"

    rec_mini = {"method": "DIAL_Collab_full", "model_id": "gpt-4.1-mini+gpt-4.1-mini", "actual_model": "gpt-5.4-mini"}
    assert canonicalize_record_model_id(rec_mini)["model_id"] == "gpt-5.4-mini+gpt-5.4-mini"

    # Native record without aliasing stays unchanged
    rec_native = {"method": "DIAL_Collab_full", "model_id": "gpt-5.6-terra+gpt-5.6-terra", "actual_model": "gpt-5.6-terra"}
    assert canonicalize_record_model_id(rec_native)["model_id"] == "gpt-5.6-terra+gpt-5.6-terra"

    # Judge provenance checker keeps deterministic silence & gpt-5.4 judgments, rejects legacy gpt-4.1 judgments
    assert has_expected_primary_judge({"judge_model": "deterministic_silence:gpt-4.1"}, "gpt-5.4") is True
    assert has_expected_primary_judge({"judge_model": "cross_family:gpt-5.4+DeepSeek-V4.1-Flash"}, "gpt-5.4") is True
    assert has_expected_primary_judge({"actual_judge_model": "cross_family:gpt-5.4+DeepSeek-V4.1-Flash"}, "gpt-5.4") is True
    assert has_expected_primary_judge({"judge_model": "cross_family:gpt-4.1+DeepSeek-V4.1-Flash"}, "gpt-5.4") is False
    assert has_expected_primary_judge({"judge_model": "dual2:gpt-4.1"}, "gpt-5.4") is False
