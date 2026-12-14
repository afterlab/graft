"""Text runtime entry points. Stubs until T1 (the text lane) lands: calling them raises `NotReady`."""

from __future__ import annotations

from typing import Any

from graft_core.text.spec import EncoderSpec, Recipe, TextOutput


class NotReady(NotImplementedError):
    """The text runtime is not there yet."""


def load(spec: EncoderSpec, path: Any, *, device: Any = "cpu", storage: Any = None) -> Any:
    raise NotReady("text runtime lands in T1")


def encode(module: Any, recipe: Recipe, prompts: list[str], images: list[Any] | None = None) -> TextOutput:
    raise NotReady("text runtime lands in T1")
