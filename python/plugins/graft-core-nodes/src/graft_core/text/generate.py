"""LLM generation entry points (prompt enhancers, captioners). Stubs until T4 lands: calling them raises `NotReady`."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from graft_core.text.api import NotReady


def load_llm(path: Any, *, device: Any = "auto", storage: Any = None, mmproj: Any = None) -> Any:
    raise NotReady("the LLM runtime lands in T4")


def generate(llm: Any, ids: Any, sampling: dict, stop: list[str] | None = None, on_token: Callable[[str], None] | None = None) -> str:
    raise NotReady("the LLM runtime lands in T4")
