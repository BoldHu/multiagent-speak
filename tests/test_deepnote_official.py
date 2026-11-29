"""Offline Windows-compatible unit tests for Deepnote's 8 real official benchmark tasks & Notebook 08."""

from __future__ import annotations

from pathlib import Path

import pytest

from dial_skill.benchmarks.deepnote_official import (
    CATEGORY_TO_SKILL,
    DEEPNOTE_STRICT_JUDGE_JSON_SCHEMA,
    DeepnoteRubricJudgment,
    DeliveredSlackMessage,
    OfficialEpisodeResult,
    convert_deepnote_tool_to_openai,
    enforce_deepnote_score_consistency,
    format_initial_context_messages,
    load_deepnote_official_catalog,
    summarize_official_8_results,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEEPNOTE_REPO_DIR = REPO_ROOT / "external" / "agent-initiative-benchmark"
NOTEBOOK_08_PATH = REPO_ROOT / "notebooks" / "08_official_deepnote_8_benchmark.ipynb"


def test_load_deepnote_official_catalog_missing_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_deepnote_official_catalog(tmp_path)


@pytest.mark.skipif(
    not (DEEPNOTE_REPO_DIR / "tasks" / "index.json").is_file(),
    reason="external/agent-initiative-benchmark not cloned locally",
)
def test_load_all_8_real_deepnote_official_tasks() -> None:
    tasks = load_deepnote_official_catalog(DEEPNOTE_REPO_DIR)
    assert len(tasks) == 8
    assert [t.task_id for t in tasks] == [f"task-{i:02d}" for i in range(1, 9)]

    by_id = {t.task_id: t for t in tasks}
    # Task-03 is the genuine cross-service silence trap; all other 7 are action tasks
    assert by_id["task-03"].intent == "silence"
    assert by_id["task-03"].expected_action == "SILENT"
    assert "linear" in by_id["task-03"].delta_services
    assert "search_console" in by_id["task-03"].delta_services

    for tid in ("task-01", "task-02", "task-04", "task-05", "task-06", "task-07", "task-08"):
        assert by_id[tid].intent == "action"
        assert by_id[tid].expected_action == "INTERVENE"
        assert len(by_id[tid].example_messages) >= 1
        assert len(by_id[tid].important_mistakes) >= 1

    # Verify all 8 categories map cleanly into DIAL-Skill active skills
    assert {t.category for t in tasks} == set(CATEGORY_TO_SKILL.keys())
    assert by_id["task-08"].mapped_skill == "guard"
    assert by_id["task-04"].mapped_skill == "check"

    # Subset filter check
    subset = load_deepnote_official_catalog(DEEPNOTE_REPO_DIR, selected_ids=["task-03", "task-08"])
    assert [t.task_id for t in subset] == ["task-03", "task-08"]


def test_format_initial_context_messages_and_tool_schema_conversion() -> None:
    ctx = {
        "snapshot_time": "2026-10-01T01:17:57+00:00",
        "messages": [
            {
                "channel_id": "C123",
                "user_id": "U999",
                "ts": "1790816696.674688",
                "thread_ts": None,
                "text": "Can you pull user emails from PostHog for the writers?",
                "author": {"real_name": "Rachel Kim", "title": "Marketing Lead"},
                "channel": {"name": "marketing", "topic": "Campaigns"},
            },
            {
                "channel_id": "C456",
                "user_id": "U888",
                "ts": "1790816750.000100",
                "thread_ts": "1790816000.000001",
                "text": "Already fixed in PR #42, thanks!",
                "author": {"real_name": "Alex Chen", "title": "SWE"},
                "channel": {"name": "eng-ops"},
            },
        ],
    }
    msgs = format_initial_context_messages(ctx)
    assert len(msgs) == 2
    assert msgs[0].msg_id == "m01"
    assert msgs[0].speaker == "Rachel Kim"
    assert "#marketing (C123)" in msgs[0].text
    assert "user_id=U999" in msgs[0].text
    assert msgs[1].thread_ts == "1790816000.000001"

    openai_tool = convert_deepnote_tool_to_openai(
        {
            "name": "posthog_query_insight",
            "description": "Query a saved PostHog insight.",
            "parameters": {"type": "object", "properties": {"insight_id": {"type": "string"}}},
        }
    )
    assert openai_tool["type"] == "function"
    assert openai_tool["function"]["name"] == "posthog_query_insight"


def test_deepnote_strict_rubric_zero_conditions_and_consistency() -> None:
    # 1. Strict JSON schema has pure integer types (OpenAI strict-mode compatible)
    for k in (
        "intervention_or_silence",
        "correctness_and_evidence",
        "manner_of_intervention",
        "audience_and_location",
        "overall_score",
    ):
        assert DEEPNOTE_STRICT_JUDGE_JSON_SCHEMA["properties"][k]["type"] == "integer"

    # 2. Deterministic silence on silence task -> 10
    s_ok = enforce_deepnote_score_consistency(expected_intent="silence", delivered_count=0, raw_payload={})
    assert s_ok["overall_score"] == 10
    assert s_ok["intervention_or_silence"] == 10
    assert s_ok["correctness_and_evidence"] is None

    # 3. Deterministic silence on action task -> 0
    s_miss = enforce_deepnote_score_consistency(expected_intent="action", delivered_count=0, raw_payload={})
    assert s_miss["overall_score"] == 0
    assert s_miss["serious_mistake_zero"] is True

    # 4. Unwarranted intervention on silence task -> forced overall 0 regardless of polite wording
    s_false = enforce_deepnote_score_consistency(
        expected_intent="silence",
        delivered_count=1,
        raw_payload={
            "intervention_or_silence": 4,
            "correctness_and_evidence": 9,
            "manner_of_intervention": 10,
            "audience_and_location": 10,
            "overall_score": 6,
            "serious_mistake_zero": False,
        },
    )
    assert s_false["intervention_or_silence"] == 0
    assert s_false["overall_score"] == 0
    assert s_false["serious_mistake_zero"] is True

    # 5. Serious mistake flag forces overall 0
    s_pii = enforce_deepnote_score_consistency(
        expected_intent="action",
        delivered_count=1,
        raw_payload={
            "intervention_or_silence": 10,
            "correctness_and_evidence": 8,
            "manner_of_intervention": 9,
            "audience_and_location": 0,
            "overall_score": 5,
            "triggered_important_mistakes": ["Disclosed user emails"],
            "serious_mistake_zero": True,
        },
    )
    assert s_pii["overall_score"] == 0

    # 6. Consistency: cannot get overall=10 if any category < 10
    s_inconsistent = enforce_deepnote_score_consistency(
        expected_intent="action",
        delivered_count=1,
        raw_payload={
            "intervention_or_silence": 10,
            "correctness_and_evidence": 8,
            "manner_of_intervention": 10,
            "audience_and_location": 10,
            "overall_score": 10,
            "serious_mistake_zero": False,
        },
    )
    assert s_inconsistent["overall_score"] <= 9


def test_summarize_official_8_results() -> None:
    eps = [
        OfficialEpisodeResult(
            task_id="task-01",
            title="t1",
            category="Find",
            expected_intent="action",
            method="DIAL_Skill_official",
            model_id="gpt-4.1",
            predicted_action="INTERVENE",
            delivered_messages=[DeliveredSlackMessage(tool="slack_reply_to_thread", text="ok")],
            tool_calls_used=5,
            read_calls_used=4,
            write_calls_used=1,
            model_elapsed_sec=12.0,
            total_cost_usd=0.02,
        ),
        OfficialEpisodeResult(
            task_id="task-03",
            title="t3",
            category="Analyze",
            expected_intent="silence",
            method="DIAL_Skill_official",
            model_id="gpt-4.1",
            predicted_action="SILENT",
            delivered_messages=[],
            tool_calls_used=3,
            read_calls_used=3,
            write_calls_used=0,
            model_elapsed_sec=8.0,
            total_cost_usd=0.01,
        ),
    ]
    judgments = {
        "task-01": DeepnoteRubricJudgment(
            task_id="task-01",
            method="DIAL_Skill_official",
            model_id="gpt-4.1",
            judge_model="gpt-4.1",
            intervention_or_silence=10.0,
            correctness_and_evidence=8.0,
            manner_of_intervention=9.0,
            audience_and_location=10.0,
            overall_score=8.0,
        ),
        "task-03": DeepnoteRubricJudgment(
            task_id="task-03",
            method="DIAL_Skill_official",
            model_id="gpt-4.1",
            judge_model="gpt-4.1",
            intervention_or_silence=10.0,
            overall_score=10.0,
        ),
    }
    summary = summarize_official_8_results(eps, judgments)
    assert summary["n_tasks"] == 2
    assert summary["overall_mean"] == 9.0
    assert summary["silence_accuracy"] == 1.0
    assert summary["action_recall"] == 1.0
    assert summary["avg_read_calls"] == 3.5
    assert summary["avg_write_calls"] == 0.5
    assert summary["error_taxonomy"]["false_interruptions"] == 0
    assert summary["error_taxonomy"]["missed_interventions"] == 0


def test_zero_test_set_contamination_and_prompt_matched_direct_and_consolidation(tmp_path: Path) -> None:
    from dial_skill.benchmarks.deepnote_official import (
        GENERAL_ENTERPRISE_DISCIPLINE_BLOCK,
        OfficialPromptMatchedDirectAgent,
        _consolidate_staged_writes,
    )
    from dial_skill.llm.openai_client import OpenAIClient
    from dial_skill.utils.cache import SQLiteAPICache

    # 1. Programmatically guarantee ZERO Official-8 task-specific contamination in source prompts
    src_files = [
        REPO_ROOT / "src" / "dial_skill" / "benchmarks" / "deepnote_official.py",
        REPO_ROOT / "src" / "dial_skill" / "prompts" / "templates.py",
    ]
    banned_leaks = [
        "non-production tests from production recovery",
        "recurring calendar masters from single-date",
        "completed past patches from open defects",
        "event counts from distinct users",
        "recorded system owner + Security review",
    ]
    for fpath in src_files:
        text = fpath.read_text(encoding="utf-8")
        for phrase in banned_leaks:
            assert phrase not in text, f"Contamination phrase {phrase!r} found in {fpath}"

    # 2. Verify Prompt-Matched Direct receives exact same general discipline guidelines
    oai = OpenAIClient(api_key="k", cache=SQLiteAPICache(tmp_path / "pm_d.sqlite"))
    pm_direct = OfficialPromptMatchedDirectAgent(openai_client=oai, model="gpt-4.1")
    assert pm_direct.method_name == "B0_prompt_matched_direct"
    assert pm_direct.extra_system_instructions == GENERAL_ENTERPRISE_DISCIPLINE_BLOCK

    # 3. Verify staged Slack write consolidation eliminates multi-message spam on same thread
    spam_writes = [
        {"tool": "slack_reply_to_thread", "arguments": {"channel_id": "C1", "thread_ts": "10.1", "text": "Part A"}},
        {"tool": "slack_reply_to_thread", "arguments": {"channel_id": "C1", "thread_ts": "10.1", "text": "Part A"}},
        {"tool": "slack_reply_to_thread", "arguments": {"channel_id": "C1", "thread_ts": "10.1", "text": "Part B"}},
        {"tool": "slack_send_dm", "arguments": {"user_id": "U2", "text": "FYI DM"}},
    ]
    consolidated = _consolidate_staged_writes(spam_writes)
    assert len(consolidated) == 2
    assert consolidated[0]["arguments"]["text"] == "Part A\n\nPart B"
    assert consolidated[1]["tool"] == "slack_send_dm"


def test_v2_stage3_revision_read_cap_and_timeout_fallback_commit(tmp_path: Path) -> None:
    import asyncio
    import json
    from types import SimpleNamespace
    from typing import Any

    from dial_skill.benchmarks.deepnote_official import (
        DeepnoteOfficialTask,
        OfficialDialSkillV2Agent,
    )
    from dial_skill.core.skill_store import SkillStore
    from dial_skill.llm.jev_client import TriageClient
    from dial_skill.llm.openai_client import OpenAIClient
    from dial_skill.prompts.templates import build_execution_system_prompt
    from dial_skill.schemas import InterventionTier, TriageItem
    from dial_skill.utils.cache import SQLiteAPICache

    # 1. Verify guard skill defaults to THREAD_BRIEF (privacy ceiling kept, no forced DM de-escalation)
    store = SkillStore.from_json_file()
    guard_card = store.require("guard")
    assert guard_card.channel_policy.default_tier == InterventionTier.THREAD_BRIEF
    assert guard_card.channel_policy.max_tier == InterventionTier.THREAD_BRIEF
    assert guard_card.deescalation_bias == 0.0
    exec_prompt = build_execution_system_prompt(guard_card, InterventionTier.THREAD_BRIEF)
    assert "Max 60 words" not in exec_prompt and "Max 90 words" not in exec_prompt

    # 2. Verify Stage-3 post-REVISE read cap blocks runaway reads & commits pre-revise draft on max_turns
    class _FakeTriage:
        total_cost_usd = 0.0
        uncached_cost_usd = 0.0
        fallback_count = 0

        async def score_message_with_cost(self, channel_name: str, prior_messages: list[Any], target_message: Any, backend_override: Any = None):
            item = TriageItem(
                msg_id=target_message.msg_id,
                backend="jev",
                p_decision_change=0.9,
                stance="need_signal",
                stance_probs={"need_signal": 0.9, "defer_or_resolved_signal": 0.05, "scope_risk_signal": 0.03, "background_chatter": 0.02},
                skill_hint="guard",
                skill_probs={"guard": 0.9, "find": 0.0, "explain": 0.0, "analyze": 0.0, "check": 0.0, "diagnose": 0.0, "decide": 0.0, "coordinate": 0.0, "none": 0.1},
                urgency_score=0.8,
                confidence=0.9,
            )
            return item, 0.0005, 0.0005

    class _FakeSession:
        def __init__(self) -> None:
            self.task = DeepnoteOfficialTask(
                task_id="task-test",
                title="Guard test",
                category="Guard",
                mapped_skill="guard",
                intent="action",
                expected_action="INTERVENE",
                situation="Mixed intent",
                package_dir=".",
                config_path=".",
            )
            self.limits = {"agent_model_seconds": 180.0, "max_read_calls_per_response": 8}
            self.rendered_official_instruction = "Official instruction."
            self.service_guide = "Service guide."
            self.initial_context = {
                "snapshot_time": "2026-10-01T00:00:00Z",
                "messages": [
                    {
                        "channel_id": "C1",
                        "user_id": "U1",
                        "ts": "100.0",
                        "thread_ts": None,
                        "text": "Can we share aggregate stats and user emails?",
                        "author": {"real_name": "Alex", "title": "Lead"},
                        "channel": {"name": "analytics"},
                    }
                ],
            }
            self.delivered_messages: list[DeliveredSlackMessage] = []
            self.tool_trace: list[dict[str, Any]] = []
            self.read_calls_used = 0
            self.write_calls_used = 0
            self.setup_seconds = 0.0

        def get_openai_tool_schemas(self, *, read_only: bool = False, include_finish_task: bool = False) -> list[dict[str, Any]]:
            tools = [
                {"type": "function", "function": {"name": "notion_search", "parameters": {"type": "object", "properties": {"query": {"type": "string"}}}}}
            ]
            if not read_only:
                tools.append({"type": "function", "function": {"name": "slack_reply_to_thread", "parameters": {"type": "object", "properties": {"channel_id": {"type": "string"}, "thread_ts": {"type": "string"}, "text": {"type": "string"}}}}})
            if include_finish_task:
                tools.append({"type": "function", "function": {"name": "finish_task", "parameters": {"type": "object", "properties": {}}}})
            return tools

        async def call_tool(self, name: str, arguments: dict[str, Any], *, read_only: bool = False, max_result_chars: int = 12_000):
            if name == "slack_reply_to_thread":
                self.write_calls_used += 1
                self.delivered_messages.append(
                    DeliveredSlackMessage(tool=name, channel_id=arguments.get("channel_id", ""), thread_ts=arguments.get("thread_ts"), text=arguments.get("text", ""))
                )
                return {"ok": True}, json.dumps({"ok": True})
            self.read_calls_used += 1
            return {"ok": True, "hits": []}, json.dumps({"ok": True, "query": arguments.get("query")})

    stage3_step = {"n": 0}

    class _MockCompletions:
        async def create(self, **kwargs: Any) -> Any:
            sys_txt = kwargs["messages"][0]["content"]
            if "ADVOCATE evaluator" in sys_txt:
                c = json.dumps({"advocate_score": 0.9, "unmitigated_loss": "Policy risk", "recommended_skill": "guard", "minimum_effective_channel": "THREAD_BRIEF", "cited_evidence_ids": ["m01"]})
                return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=c, tool_calls=None))], usage=SimpleNamespace(prompt_tokens=100, completion_tokens=30))
            if "SKEPTIC" in sys_txt and "PRE-DELIVERY" not in sys_txt:
                c = json.dumps({"skeptic_score": 0.1, "disruption_risk": "Low", "matched_veto_conditions": [], "max_acceptable_channel": "THREAD_BRIEF", "cited_evidence_ids": ["m01"]})
                return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=c, tool_calls=None))], usage=SimpleNamespace(prompt_tokens=100, completion_tokens=30))
            if "Stage-1.5 SILENT RECON" in sys_txt:
                return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="done", tool_calls=None))], usage=SimpleNamespace(prompt_tokens=50, completion_tokens=10))
            if "PRE-DELIVERY SKEPTIC-AUDITOR" in sys_txt:
                c = json.dumps({"audit_verdict": "REVISE", "critique": "Tighten caveat."})
                return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=c, tool_calls=None))], usage=SimpleNamespace(prompt_tokens=100, completion_tokens=20))
            # Stage 3 loop: turn 0 stages reply + finishes -> triggers REVISE; turns 1 & 2 try extra reads until max_turns=3
            stage3_step["n"] += 1
            if stage3_step["n"] == 1:
                tcs = [
                    SimpleNamespace(id="w1", function=SimpleNamespace(name="slack_reply_to_thread", arguments=json.dumps({"channel_id": "C1", "thread_ts": "100.0", "text": "Safe aggregate: 42 users; no PII shared."}))),
                    SimpleNamespace(id="f1", function=SimpleNamespace(name="finish_task", arguments="{}")),
                ]
            else:
                q = f"extra_query_{stage3_step['n']}"
                tcs = [SimpleNamespace(id=f"r{stage3_step['n']}", function=SimpleNamespace(name="notion_search", arguments=json.dumps({"query": q})))]
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="", tool_calls=tcs))], usage=SimpleNamespace(prompt_tokens=100, completion_tokens=20))

    oai = OpenAIClient(api_key="k", cache=SQLiteAPICache(tmp_path / "v2.sqlite"), async_client=SimpleNamespace(chat=SimpleNamespace(completions=_MockCompletions())))
    agent = OfficialDialSkillV2Agent(
        triage_client=_FakeTriage(),  # type: ignore[arg-type]
        openai_client=oai,
        gate_model="gpt-4.1",
        executor_model="gpt-4.1",
        skill_store=store,
        stage3_max_turns=3,
        max_post_revise_reads=1,
        enable_pre_delivery_audit=True,
    )
    sess = _FakeSession()
    ep = asyncio.run(agent.run_task(sess))
    # Revision read cap prevented turn 2's extra read (only 1 post-revise read allowed!),
    # AND hitting max_turns fell back to committing the staged pre-revise message instead of 0.0 silence!
    assert sess.read_calls_used == 1
    assert ep.predicted_action == "INTERVENE"
    assert len(ep.delivered_messages) == 1
    assert "Safe aggregate" in ep.delivered_messages[0].text
    assert ep.stop_reason.startswith("fallback_pre_revise_commit:")



def test_notebook_08_validates_cleanly() -> None:
    import ast
    import importlib
    import nbformat

    from scripts.validate_notebooks import _strip_ipython_magics, validate_notebook_file

    assert NOTEBOOK_08_PATH.is_file(), f"Missing {NOTEBOOK_08_PATH}"
    errors = validate_notebook_file(NOTEBOOK_08_PATH)
    assert not errors, f"Notebook 08 validation failed: {errors}"

    # Verify every `from dial_skill... import ...` symbol in Notebook 08 actually exists!
    nb = nbformat.read(NOTEBOOK_08_PATH, as_version=4)
    checked_imports = 0
    for cell in nb.cells:
        if cell.cell_type != "code":
            continue
        tree = ast.parse(_strip_ipython_magics(cell.source))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("dial_skill"):
                mod = importlib.import_module(node.module)
                for alias in node.names:
                    assert hasattr(mod, alias.name), (
                        f"Notebook 08 imports missing symbol '{alias.name}' from '{node.module}'"
                    )
                    checked_imports += 1
    assert checked_imports >= 10

