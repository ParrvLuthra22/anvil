"""OS-level write containment for agent commands (macOS Seatbelt).

A command may write to the work directory, temporary directories, package caches and the repository's git data, and
nowhere else. Credential directories cannot be read. The network stays open (dependency installs need it), so this
limits damage; it is not a full security boundary. ``ANVIL_NO_CONTAINMENT=1`` turns it off.
"""

from __future__ import annotations

import functools
import logging
import os
import subprocess
from pathlib import Path

log = logging.getLogger(__name__)

_SANDBOX_EXEC = "/usr/bin/sandbox-exec"

_TEMP_DIRS = ("/tmp", "/var/tmp", "/var/folders", "/dev")

# Relative to $HOME: what package managers need in order to install dependencies.
_CACHE_DIRS = (
    ".cache", "Library/Caches", ".local/share/uv", ".npm", ".yarn", "Library/pnpm", "go/pkg",
    ".cargo/registry", ".cargo/git", ".cargo/.package-cache", ".m2", ".gradle",
)

# Relative to $HOME: credentials a repository's code has no reason to read.
_SECRET_PATHS = (
    ".ssh", ".aws", ".gnupg", ".netrc", ".git-credentials", ".config/gh", ".config/gcloud", ".kube",
    ".docker/config.json", ".pypirc",
)


@functools.lru_cache(maxsize=1)
def _seatbelt_works() -> bool:
    """True if sandbox-exec can be used here (it cannot from inside another sandbox)."""
    try:
        probe = subprocess.run(
            [_SANDBOX_EXEC, "-p", "(version 1)(allow default)", "/usr/bin/true"],
            capture_output=True,
            timeout=10,
        )
        ok = probe.returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        ok = False
    if not ok:
        log.warning("No OS sandbox available: agent commands can write anywhere your user can.")
    return ok


def _quote(path: str) -> str:
    return '"' + path.replace("\\", "\\\\").replace('"', '\\"') + '"'


def _rules(kind: str, paths: list[str]) -> str:
    return " ".join(f"({kind} {_quote(p)})" for p in paths)


def seatbelt_profile(work_dir: Path, git_dirs: list[Path]) -> str:
    """The Seatbelt profile for commands run in *work_dir*, whose git data lives in *git_dirs*."""
    home = os.path.realpath(os.path.expanduser("~"))
    work = os.path.realpath(work_dir)
    gits = [os.path.realpath(d) for d in git_dirs]
    writable = [work, *gits, *(os.path.realpath(d) for d in _TEMP_DIRS)]
    writable += [os.path.join(home, d) for d in _CACHE_DIRS]
    if os.environ.get("TMPDIR"):
        writable.append(os.path.realpath(os.environ["TMPDIR"]))

    # The harness runs git on these outside the sandbox, so a command must not be able to make that git run a program
    # of its choosing: no editing config or hooks, and no swapping a git directory (or a parent of one) for another.
    fixed: set[str] = {os.path.join(work, ".git")} if os.path.isfile(os.path.join(work, ".git")) else set()
    for git_dir in gits:
        fixed.update(os.path.join(git_dir, name) for name in ("config", "config.worktree", "commondir", "gitdir"))
        fixed.add(git_dir)
        fixed.update(str(parent) for parent in Path(git_dir).parents)
    hooks = [os.path.join(git_dir, "hooks") for git_dir in gits]

    return "\n".join([
        "(version 1)",
        "(allow default)",
        "(deny file-write*)",
        f"(allow file-write* {_rules('subpath', writable)})",
        f"(deny file-write* {_rules('literal', sorted(fixed))})",
        f"(deny file-write* {_rules('subpath', hooks)})" if hooks else "",
        f"(deny file-read* {_rules('subpath', [os.path.join(home, p) for p in _SECRET_PATHS])})",
        # Ways of asking another, unconfined process to do the work.
        "(deny appleevent-send)",
        "(deny lsopen)",
        '(deny network-outbound (remote unix-socket (path-regex #"/docker[^/]*\\.sock$")))',
    ])


def contained_argv(cmd: str, work_dir: Path, git_dirs: list[Path]) -> list[str] | None:
    """The argv that runs shell command *cmd* contained, or None if containment is off or unavailable."""
    if os.environ.get("ANVIL_NO_CONTAINMENT") == "1" or not _seatbelt_works():
        return None
    return [_SANDBOX_EXEC, "-p", seatbelt_profile(work_dir, git_dirs), "/bin/sh", "-c", cmd]
