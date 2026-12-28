"""OS containment of agent commands (macOS only; skipped where Seatbelt is unavailable)."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path

import pytest

from anvil.sandbox import contain
from anvil.sandbox.worktree import WorktreeSandbox

pytestmark = pytest.mark.skipif(not contain._seatbelt_works(), reason="no OS sandbox here")


def _repo(path: Path) -> Path:
    path.mkdir()
    for args in (["init", "-q"], ["config", "user.email", "t@t"], ["config", "user.name", "t"],
                 ["commit", "-q", "--allow-empty", "-m", "base"]):
        subprocess.run(["git", *args], cwd=path, check=True)
    return path


@pytest.fixture()
def sandbox(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("ANVIL_NO_CONTAINMENT", raising=False)
    box = WorktreeSandbox(_repo(tmp_path / "repo"), tmp_path / "work")
    yield box
    box.close()


@pytest.fixture()
def outside():
    """A directory outside every location a command may write to."""
    path = Path(tempfile.mkdtemp(prefix=".containment-", dir=Path(__file__).parent)).resolve()
    if str(path).startswith(("/private/", "/tmp/", "/var/")):
        shutil.rmtree(path)
        pytest.skip("the checkout is itself in a temporary directory")
    yield path
    shutil.rmtree(path, ignore_errors=True)


def test_writing_inside_the_work_directory_and_using_git_work(sandbox):
    result = sandbox.exec("echo hi > a.txt && git add a.txt && git stash && git status --short")
    assert result.exit_code == 0, result.stderr


def test_writing_outside_is_blocked(sandbox, outside):
    result = sandbox.exec(f"echo x > '{outside}/escaped'")
    assert result.exit_code != 0
    assert not (outside / "escaped").exists()


@pytest.mark.parametrize("cmd", [
    'git config core.fsmonitor "touch /tmp/x"',
    'echo x > "$(git rev-parse --git-common-dir)/hooks/pre-commit"',
    "echo 'gitdir: /tmp' > .git",
    'd="$(git rev-parse --git-common-dir)"; mv "$d" "$d.moved"',
])
def test_git_data_the_harness_trusts_cannot_be_changed(sandbox, cmd):
    assert sandbox.exec(cmd).exit_code != 0


def test_containment_can_be_turned_off(sandbox, outside, monkeypatch):
    monkeypatch.setenv("ANVIL_NO_CONTAINMENT", "1")
    assert sandbox.exec(f"echo x > '{outside}/allowed'").exit_code == 0
