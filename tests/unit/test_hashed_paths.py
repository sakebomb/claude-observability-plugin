from __future__ import annotations

import contextlib
import os
from pathlib import Path
from typing import Any

import pytest


def _turn(hook_module, user_cwd: str, later_cwds: tuple[str, ...] = ()):
    assistant = {"message": {"content": [], "role": "assistant"}, "timestamp": "2026-01-01T00:00:01Z"}
    later = [{"cwd": cwd, "type": "user"} for cwd in later_cwds]
    return hook_module.Turn(
        user_msg={"cwd": user_cwd, "uuid": "u1", "timestamp": "2026-01-01T00:00:00Z"},
        assistant_msgs=[assistant],
        tool_results_by_id={}, tool_use_timestamps_by_id={}, injected_by_tool_id={},
        rows=later,
    )


@pytest.fixture
def work(tmp_path, hook_module, monkeypatch) -> Path:
    listed = tmp_path / "work"
    listed.mkdir()
    monkeypatch.setattr(hook_module, "HASHED_PATHS", [str(listed)])
    return listed


def test_symlink_into_a_listed_directory_is_hashed(work, hook_module, tmp_path):
    (work / "repo").mkdir()
    link = tmp_path / "shortcut"
    link.symlink_to(work / "repo")

    assert hook_module.is_hashed_cwd(str(link)) is True


def test_listed_directory_given_as_a_symlink_is_hashed(hook_module, tmp_path, monkeypatch):
    real = tmp_path / "real-work"
    (real / "repo").mkdir(parents=True)
    link = tmp_path / "work-link"
    link.symlink_to(real)
    monkeypatch.setattr(hook_module, "HASHED_PATHS", [str(link)])

    assert hook_module.is_hashed_cwd(str(real / "repo")) is True


def test_worktree_outside_the_listed_directory_of_a_repo_inside_it_is_hashed(work, hook_module, tmp_path):
    main = work / "widget"
    (main / ".git" / "worktrees" / "feature-x").mkdir(parents=True)
    worktree = tmp_path / "scratch" / "feature-x"
    worktree.mkdir(parents=True)
    (worktree / ".git").write_text(f"gitdir: {main / '.git' / 'worktrees' / 'feature-x'}\n", encoding="utf-8")

    assert hook_module.is_hashed_cwd(str(worktree)) is True


def test_relative_directory_is_hashed_when_paths_are_listed(work, hook_module):
    assert hook_module.is_hashed_cwd("some/relative/dir") is True


def test_listing_the_filesystem_root_hashes_everything(hook_module, monkeypatch):
    monkeypatch.setattr(hook_module, "HASHED_PATHS", [os.sep])

    assert hook_module.is_hashed_cwd("/anywhere/at/all") is True


def test_listed_paths_expand_environment_variables(hook_module, monkeypatch, tmp_path):
    monkeypatch.setenv("WORK_ROOT", str(tmp_path))

    assert hook_module.parse_hashed_paths("$WORK_ROOT/work") == [str(tmp_path / "work")]


def test_unrelated_directory_keeps_full_attribution(work, hook_module, tmp_path):
    other = tmp_path / "personal"
    other.mkdir()

    assert hook_module.is_hashed_cwd(str(other)) is False


def test_turn_that_moves_into_a_listed_directory_is_hashed(work, hook_module, tmp_path):
    outside = tmp_path / "personal"
    outside.mkdir()

    assert hook_module.is_hashed_turn(_turn(hook_module, str(outside), later_cwds=(str(work),))) is True
    assert hook_module.is_hashed_turn(_turn(hook_module, str(outside), later_cwds=(str(outside),))) is False


def test_hashed_turn_does_not_send_the_user_id(hook_module, fake_langfuse, isolated_hook_state, monkeypatch):
    monkeypatch.setattr(hook_module, "ATTRIBUTION", "hashed")
    monkeypatch.setattr(hook_module, "HASH_SALT", "test-salt")
    captured: dict[str, Any] = {}

    def fake_propagate(**kwargs: Any):
        captured.update(kwargs)
        return contextlib.nullcontext()

    monkeypatch.setattr(hook_module, "propagate_attributes", fake_propagate)

    hook_module.emit_turn(fake_langfuse, "session", 1, _turn(hook_module, "/repo"), Path("t.jsonl"),
                          user_id="person@example.test")

    assert captured["user_id"] is None
    assert captured["session_id"] == "session"


def test_full_turn_still_sends_the_user_id(hook_module, fake_langfuse, isolated_hook_state, monkeypatch):
    captured: dict[str, Any] = {}

    def fake_propagate(**kwargs: Any):
        captured.update(kwargs)
        return contextlib.nullcontext()

    monkeypatch.setattr(hook_module, "propagate_attributes", fake_propagate)

    hook_module.emit_turn(fake_langfuse, "session", 1, _turn(hook_module, "/repo"), Path("t.jsonl"),
                          user_id="person@example.test")

    assert captured["user_id"] == "person@example.test"


def test_relative_worktree_pointer_resolves_to_the_main_repository(hook_module, tmp_path):
    main = tmp_path / "widget"
    (main / ".git" / "worktrees" / "wt").mkdir(parents=True)
    worktree = main / "trees" / "wt"
    worktree.mkdir(parents=True)
    (worktree / ".git").write_text("gitdir: ../../.git/worktrees/wt\n", encoding="utf-8")

    assert hook_module.get_repo_name(str(worktree)) == "widget"


def test_symlink_inside_a_listed_directory_that_points_out_is_hashed(work, hook_module, tmp_path):
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (work / "out").symlink_to(elsewhere)

    assert hook_module.is_hashed_cwd(str(work / "out")) is True


def test_turn_is_hashed_when_a_subagent_worked_in_a_listed_directory(work, hook_module, tmp_path):
    outside = tmp_path / "personal"
    outside.mkdir()
    agent_file = tmp_path / "agent-a.jsonl"
    agent_file.write_text('{"type": "user", "cwd": "%s"}\n{bad json\n' % work, encoding="utf-8")
    other_file = tmp_path / "agent-b.jsonl"
    other_file.write_text('{"type": "user", "cwd": "%s"}\n' % outside, encoding="utf-8")
    turn = _turn(hook_module, str(outside))

    assert hook_module.is_hashed_turn(turn, {"tool-1": {"path": agent_file}}) is True
    workflows = hook_module.WorkflowAgentTranscriptsByRunId(tmp_path / "session.jsonl")
    run_dir = tmp_path / "session" / "subagents" / "workflows" / "wf_1"
    run_dir.mkdir(parents=True)
    (run_dir / "agent-r1.jsonl").write_text(agent_file.read_text(encoding="utf-8"), encoding="utf-8")
    assert hook_module.is_hashed_turn(turn, None, workflows) is True
    assert hook_module.is_hashed_turn(turn, {"tool-2": {"path": other_file}}) is False


@pytest.mark.parametrize("listed", ["$UNSET_WORK_ROOT_VARIABLE/work", "relative/work"])
def test_unusable_listed_path_hashes_everything(hook_module, monkeypatch, listed):
    monkeypatch.delenv("UNSET_WORK_ROOT_VARIABLE", raising=False)
    paths = hook_module.parse_hashed_paths(listed)

    assert hook_module.resolve_attribution("full", paths) == "hashed"
    assert hook_module.resolve_attribution("full", ["/abs/work"]) == "full"
    assert hook_module.resolve_attribution("", []) == "full"


def test_unreadable_agent_transcript_hashes_the_turn_and_never_raises(work, hook_module, tmp_path):
    outside = tmp_path / "personal"
    outside.mkdir()
    deep = tmp_path / "agent-deep.jsonl"
    deep.write_text("[" * 100000 + "\n", encoding="utf-8")
    turn = _turn(hook_module, str(outside))

    assert hook_module.is_hashed_turn(turn, {"tool-1": {"path": deep}}) is True
    assert hook_module.is_hashed_turn(turn, {"tool-1": {"path": "bad\x00path"}}) is True


def test_agent_transcript_is_read_again_on_each_check(work, hook_module, tmp_path):
    outside = tmp_path / "personal"
    outside.mkdir()
    agent_file = tmp_path / "agent-a.jsonl"
    agent_file.write_text('{"type": "user", "cwd": "%s"}\n' % outside, encoding="utf-8")
    turn = _turn(hook_module, str(outside))
    assert hook_module.is_hashed_turn(turn, {"tool-1": {"path": agent_file}}) is False

    with agent_file.open("a", encoding="utf-8") as handle:
        handle.write('{"type": "user", "cwd": "%s"}\n' % work)

    assert hook_module.is_hashed_turn(turn, {"tool-1": {"path": agent_file}}) is True
