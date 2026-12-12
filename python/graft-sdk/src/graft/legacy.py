"""Names from before the product was renamed. They are read, never written: `LEAXER_*` environment
variables and the `[tool.leaxer]` table of an old plugin's pyproject.toml keep working. This is the one
place in the Python tree that spells the old name (the Rust side is `graft_types::legacy`)."""

from __future__ import annotations

import os

_OLD_ENV_PREFIX = "LEAXER_"
_NEW_ENV_PREFIX = "GRAFT_"
OLD_TOOL_TABLE = "leaxer"


def old_env_name(name: str) -> str | None:
    """The pre-rename name of a `GRAFT_*` variable, or None."""
    return _OLD_ENV_PREFIX + name[len(_NEW_ENV_PREFIX):] if name.startswith(_NEW_ENV_PREFIX) else None


def getenv(name: str, default: str | None = None) -> str | None:
    """`os.environ.get(name)`, falling back to the old name of a `GRAFT_*` variable."""
    value = os.environ.get(name)
    if value is None:
        old = old_env_name(name)
        value = os.environ.get(old) if old else None
    return default if value is None else value
