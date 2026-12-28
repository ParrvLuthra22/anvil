"""Pytest configuration for the ANVIL test suite.

Sets asyncio_mode = "auto" so that all ``async def test_*`` functions
are automatically treated as asyncio tests without needing an explicit
``@pytest.mark.asyncio`` decorator on each one.
"""

import os

import pytest

# Tests make commits in scratch repositories; a clean CI machine has no git identity for them.
for _role in ("AUTHOR", "COMMITTER"):
    os.environ.setdefault(f"GIT_{_role}_NAME", "anvil-tests")
    os.environ.setdefault(f"GIT_{_role}_EMAIL", "tests@localhost")


def pytest_configure(config: pytest.Config) -> None:
    """Register custom markers and set asyncio mode."""
    config.addinivalue_line(
        "markers",
        "asyncio: mark test as asyncio (used by pytest-asyncio)",
    )
    # Enable auto-mode for pytest-asyncio so async test functions run
    # under asyncio without needing @pytest.mark.asyncio on each one.
    config.option.__dict__.setdefault("asyncio_mode", "auto")


# Ensure pytest-asyncio uses auto mode via ini option (preferred way)
# This is read before any collection starts.
collect_ignore_glob: list[str] = []
