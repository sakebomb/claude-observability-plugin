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

MIN_LEAK_CHARS = 12


def _text_leaves(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [leaf for item in value.values() for leaf in _text_leaves(item)]
    if isinstance(value, list):
        return [leaf for item in value for leaf in _text_leaves(item)]
    return []


def _content_strings(rows: list[dict[str, Any]]) -> set[str]:
    """Prompt, reply, thinking, tool input and tool result text in transcript rows."""
    found: set[str] = set()
    for row in rows:
        message = row.get("message")
        content = message.get("content") if isinstance(message, dict) else None
        if isinstance(content, str):
            found.add(content)
        for block in content if isinstance(content, list) else []:
            if not isinstance(block, dict):
                continue
            for key in ("text", "thinking", "input", "content"):
                found.update(_text_leaves(block.get(key)))
    return {text for text in found if len(text) >= MIN_LEAK_CHARS}


def _all_rows(transcript: Path, read_jsonl) -> list[dict[str, Any]]:
    rows = list(read_jsonl(transcript))
    for path in sorted(transcript.with_suffix("").rglob("*.jsonl")):
        rows.extend(read_jsonl(path))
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


@pytest.mark.parametrize("name", FIXTURES)
def test_content_off_exports_no_transcript_text(
    name, hook_module, fake_langfuse, fixture_transcript_path, read_fixture_jsonl, isolated_hook_state, monkeypatch
):
    monkeypatch.setattr(hook_module, "CAPTURE_CONTENT", False)
    transcript = fixture_transcript_path(name)

    _emit(hook_module, fake_langfuse, transcript, name)

    exported = _exported(fake_langfuse)
    candidates = _content_strings(_all_rows(transcript, read_fixture_jsonl)) - _exported_agent_types(fake_langfuse)
    leaked = sorted(text for text in candidates if json.dumps(text, ensure_ascii=False)[1:-1] in exported)
    assert leaked == []
    for observation in fake_langfuse.observations:
        assert "input" not in observation.kwargs, observation.name
        assert "output" not in observation.kwargs, observation.name
        assert observation.output is None, observation.name


@pytest.mark.parametrize("name", FIXTURES)
def test_content_on_still_exports_transcript_text(
    name, hook_module, fake_langfuse, fixture_transcript_path, read_fixture_jsonl, isolated_hook_state
):
    """The leak check above must be able to see text: with capture on it does."""
    transcript = fixture_transcript_path(name)

    _emit(hook_module, fake_langfuse, transcript, name)

    exported = _exported(fake_langfuse)
    seen = [text for text in _content_strings(_all_rows(transcript, read_fixture_jsonl))
            if json.dumps(text, ensure_ascii=False)[1:-1] in exported]
    assert seen, "no transcript text reached the export with capture on"


def test_content_off_keeps_usage_and_model(
    hook_module, fake_langfuse, fixture_transcript_path, isolated_hook_state, monkeypatch
):
    monkeypatch.setattr(hook_module, "CAPTURE_CONTENT", False)

    _emit(hook_module, fake_langfuse, fixture_transcript_path("workflow_subagents"), "workflow")

    generations = [o for o in fake_langfuse.observations if o.as_type == "generation"]
    assert generations
    assert all(o.kwargs.get("model") for o in generations)
    assert sum(o.kwargs["usage_details"]["output"] for o in generations if o.kwargs.get("usage_details")) > 0


def test_content_off_keeps_subagent_attribution(
    hook_module, fake_langfuse, fixture_transcript_path, isolated_hook_state, monkeypatch
):
    monkeypatch.setattr(hook_module, "CAPTURE_CONTENT", False)

    _emit(hook_module, fake_langfuse, fixture_transcript_path("nested_subagents"), "nested")

    subagents = [o for o in fake_langfuse.observations if o.as_type == "span" and o.name.startswith("Subagent")]
    assert subagents
    assert all(o.name == "Subagent" for o in subagents), "the description is model-written text"
    assert all(o.kwargs["metadata"].get("agent_type") for o in subagents)
    assert all("description" not in o.kwargs["metadata"] for o in subagents)
    root = next(o for o in fake_langfuse.observations if o.name == "Conversational Turn")
    assert root.kwargs["metadata"]["session_id"] == "session-nested"


def test_content_off_replaces_error_text_and_keeps_the_level(hook_module, fake_langfuse, monkeypatch):
    monkeypatch.setattr(hook_module, "CAPTURE_CONTENT", False)

    observation = hook_module._start_backdated(
        fake_langfuse, name="Tool: Bash", as_type="tool", start_time=None,
        input={"command": "cat /etc/secret-file"}, level="ERROR",
        status_message="cat: /etc/secret-file: permission denied",
        metadata={"tool_name": "Bash", "output_meta": {"truncated": True, "sha256": "abc"}},
    )

    assert observation.kwargs["level"] == "ERROR"
    assert "secret-file" not in json.dumps(observation.kwargs)
    assert observation.kwargs["metadata"] == {"tool_name": "Bash", "output_meta": {"truncated": True}}
