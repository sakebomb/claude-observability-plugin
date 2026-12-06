from __future__ import annotations

from pathlib import Path


def _turn(hook_module, cwd: Path):
    return hook_module.Turn(
        user_msg={"cwd": str(cwd), "gitBranch": "main"},
        assistant_msgs=[],
        tool_results_by_id={},
        tool_use_timestamps_by_id={},
        injected_by_tool_id={},
        rows=[],
    )


def _metadata(hook_module, cwd: Path) -> dict:
    return hook_module.build_trace_metadata("session", 1, _turn(hook_module, cwd), Path("t.jsonl"), {})


def test_repo_is_the_git_root_name_from_a_subdirectory(hook_module, tmp_path):
    root = tmp_path / "widget"
    (root / ".git").mkdir(parents=True)
    nested = root / "src" / "pkg"
    nested.mkdir(parents=True)

    metadata = _metadata(hook_module, nested)

    assert metadata["repo"] == "widget"
    assert metadata["project"] == "pkg", "project keeps its meaning: the last part of cwd"


def test_repo_of_a_linked_worktree_is_the_main_checkout(hook_module, tmp_path):
    main = tmp_path / "widget"
    (main / ".git" / "worktrees" / "feature-x").mkdir(parents=True)
    worktree = tmp_path / "scratch" / "feature-x"
    worktree.mkdir(parents=True)
    (worktree / ".git").write_text(f"gitdir: {main / '.git' / 'worktrees' / 'feature-x'}\n", encoding="utf-8")

    assert _metadata(hook_module, worktree)["repo"] == "widget"


def test_no_repo_key_outside_a_git_checkout(hook_module, tmp_path):
    plain = tmp_path / "notes"
    plain.mkdir()

    assert "repo" not in _metadata(hook_module, plain)


def test_no_repo_key_when_the_directory_is_gone(hook_module, tmp_path):
    assert "repo" not in _metadata(hook_module, tmp_path / "deleted-worktree")
