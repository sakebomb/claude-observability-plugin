from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

FIXTURES = [
    "simple_turn",
    "tool_turn",
    "nested_subagents",
    "async_agent_completed",
    "workflow_subagents",
    "task_notification_task_id_fallback",
]

ALLOWED_FIELDS = {"model", "usage_details", "cost_details", "level", "status_message", "metadata"}
ALLOWED_NAMES = {"Conversational Turn", "LLM Call", "Subagent LLM Call", "Tool", "Subagent", "Workflow agent"}


def _strings(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [leaf for item in value.values() for leaf in _strings(item)]
    if isinstance(value, list):
        return [leaf for item in value for leaf in _strings(item)]
    return []


def _identifying_strings(rows: list[dict[str, Any]]) -> set[str]:
    """Paths, branches, tool names, agent types and every content string in the rows."""
    found: set[str] = set()
    for row in rows:
        for key in ("cwd", "gitBranch"):
            if isinstance(row.get(key), str):
                found.add(row[key])
        message = row.get("message")
        content = message.get("content") if isinstance(message, dict) else None
        if isinstance(content, str):
            found.add(content)
        for block in content if isinstance(content, list) else []:
            if isinstance(block, dict):
                for key in ("text", "thinking", "input", "content", "name"):
                    found.update(_strings(block.get(key)))
    return {text for text in found if len(text) >= 4}


def _all_rows(transcript: Path, read_jsonl) -> list[dict[str, Any]]:
    rows = list(read_jsonl(transcript))
    for path in sorted(transcript.with_suffix("").rglob("*.jsonl")):
        rows.extend(read_jsonl(path))
    for path in sorted(transcript.with_suffix("").rglob("*.meta.json")):
        rows.append({"message": {"content": [{"type": "meta", "content": json.loads(path.read_text())}]}})
    return rows


def _emit(hook_module, fake_langfuse, transcript: Path, name: str) -> None:
    config = hook_module.LangfuseConfig("public", "secret", "https://example.test", "user-1")
    for flush in (False, True):
        hook_module.emit_new_turns_from_transcript(
            fake_langfuse, config, f"session-{name}", transcript, flush_deferred_agent_turns=flush
        )
    assert fake_langfuse.observations, "the fixture emitted nothing, so the test proves nothing"


def _exported_agent_types(fake_langfuse) -> set[str]:
    """Agent types are exported on purpose, and also appear in the Agent tool's input."""
    types = set()
    for observation in fake_langfuse.observations:
        metadata = observation.kwargs.get("metadata") or {}
        types.update(str(metadata[key]) for key in ("agent_type", "subagent_type") if metadata.get(key))
    return types


def _exported(fake_langfuse) -> str:
    return json.dumps(
        [{"name": o.name, "output": o.output, "kwargs": o.kwargs} for o in fake_langfuse.observations],
        default=str,
        ensure_ascii=False,
    )


@pytest.fixture
def hashed(hook_module, monkeypatch):
    monkeypatch.setattr(hook_module, "ATTRIBUTION", "hashed")
    monkeypatch.setattr(hook_module, "HASH_SALT", "test-salt")


@pytest.mark.parametrize("name", FIXTURES)
def test_hashed_export_holds_no_path_branch_name_or_text(
    name, hashed, hook_module, fake_langfuse, fixture_transcript_path, read_fixture_jsonl, isolated_hook_state
):
    transcript = fixture_transcript_path(name)

    _emit(hook_module, fake_langfuse, transcript, name)

    exported = _exported(fake_langfuse)
    for fixed_name in ALLOWED_NAMES:
        # A tool called "Workflow" must not match the fixed name "Workflow agent".
        exported = exported.replace(json.dumps(fixed_name), '""')
    candidates = _identifying_strings(_all_rows(transcript, read_fixture_jsonl)) - ALLOWED_NAMES
    candidates -= _exported_agent_types(fake_langfuse)
    leaked = sorted(text for text in candidates if json.dumps(text, ensure_ascii=False)[1:-1] in exported)
    assert leaked == []
    for observation in fake_langfuse.observations:
        assert set(observation.kwargs) <= ALLOWED_FIELDS, observation.name
        assert observation.name in ALLOWED_NAMES
        assert observation.output is None


def test_hashed_export_keeps_usage_model_and_the_subagent_split(
    hashed, hook_module, fake_langfuse, fixture_transcript_path, isolated_hook_state
):
    _emit(hook_module, fake_langfuse, fixture_transcript_path("workflow_subagents"), "workflow")

    generations = [o for o in fake_langfuse.observations if o.as_type == "generation"]
    assert all(o.kwargs.get("model") for o in generations)
    assert sum(o.kwargs["usage_details"]["output"] for o in generations if o.kwargs.get("usage_details")) > 0
    assert any(o.name == "Workflow agent" for o in fake_langfuse.observations)


def test_hashed_export_keeps_the_agent_type_and_drops_the_description(
    hashed, hook_module, fake_langfuse, fixture_transcript_path, isolated_hook_state
):
    _emit(hook_module, fake_langfuse, fixture_transcript_path("nested_subagents"), "nested")

    subagents = [o for o in fake_langfuse.observations if o.name == "Subagent"]
    assert subagents
    assert all(o.kwargs["metadata"].get("agent_type") for o in subagents)
    assert all("description" not in o.kwargs["metadata"] for o in subagents)
    launching_tools = [o for o in fake_langfuse.observations
                       if o.name == "Tool" and o.kwargs["metadata"].get("subagent_type")]
    assert launching_tools, "the tool span that launched an agent names the agent type"
    assert all("subagent_description" not in o.kwargs["metadata"] for o in launching_tools)


def test_hashed_trace_carries_a_stable_salted_project_hash(
    hashed, hook_module, fake_langfuse, fixture_transcript_path, isolated_hook_state, monkeypatch
):
    _emit(hook_module, fake_langfuse, fixture_transcript_path("simple_turn"), "simple")

    root = next(o for o in fake_langfuse.observations if o.name == "Conversational Turn")
    project_hash = root.kwargs["metadata"]["project_hash"]
    assert project_hash == hook_module.get_project_hash("/repo")
    assert "repo" not in project_hash
    monkeypatch.setattr(hook_module, "HASH_SALT", "another-salt")
    assert hook_module.get_project_hash("/repo") != project_hash, "the salt must change the hash"
    assert set(root.kwargs["metadata"]) <= hook_module.HASHED_METADATA_KEYS


def test_only_sessions_under_a_listed_path_are_hashed(
    hook_module, fake_langfuse, fixture_transcript_path, isolated_hook_state, monkeypatch
):
    monkeypatch.setattr(hook_module, "HASH_SALT", "test-salt")
    monkeypatch.setattr(hook_module, "HASHED_PATHS", ["/elsewhere/work"])

    _emit(hook_module, fake_langfuse, fixture_transcript_path("simple_turn"), "simple")

    root = next(o for o in fake_langfuse.observations if o.name == "Conversational Turn")
    assert root.kwargs["metadata"]["cwd"] == "/repo", "a session outside the listed paths keeps full attribution"
    assert "input" in root.kwargs


@pytest.mark.parametrize("cwd,expected", [
    ("/home/u/work", True),
    ("/home/u/work/repo/src", True),
    ("/home/u/workshop", False),
    ("/home/u/personal", False),
    ("", True),
])
def test_listed_path_matches_whole_path_segments_and_fails_closed(hook_module, monkeypatch, cwd, expected):
    monkeypatch.setattr(hook_module, "HASHED_PATHS", ["/home/u/work"])

    assert hook_module.is_hashed_cwd(cwd) is expected


@pytest.mark.parametrize("value", ["hashed", "HASHED", "hash", "off", "anything-unknown"])
def test_any_attribution_value_other_than_full_is_hashed(hook_module, monkeypatch, value):
    monkeypatch.setattr(hook_module, "ATTRIBUTION", hook_module.parse_attribution(value))

    assert hook_module.is_hashed_cwd("/repo") is True


def test_full_attribution_is_the_default(hook_module):
    assert hook_module.parse_attribution("") == "full"
    assert hook_module.is_hashed_cwd("/repo") is False


def test_hashed_tags_drop_skill_names(hashed, hook_module, fake_langfuse, isolated_hook_state, monkeypatch):
    captured: dict[str, Any] = {}

    def fake_propagate(**kwargs: Any):
        captured.update(kwargs)
        import contextlib
        return contextlib.nullcontext()

    monkeypatch.setattr(hook_module, "propagate_attributes", fake_propagate)
    monkeypatch.setattr(hook_module, "collect_skill_tags", lambda turn: ["skill:secret-project-skill"])
    turn = hook_module.Turn(
        user_msg={"cwd": "/repo", "uuid": "u1", "timestamp": "2026-01-01T00:00:00Z"},
        assistant_msgs=[{"message": {"content": [], "role": "assistant"}, "timestamp": "2026-01-01T00:00:01Z"}],
        tool_results_by_id={}, tool_use_timestamps_by_id={}, injected_by_tool_id={}, rows=[],
    )

    hook_module.emit_turn(fake_langfuse, "session", 1, turn, Path("t.jsonl"))

    assert captured["tags"] == ["claude-code", "attribution:hashed"]
