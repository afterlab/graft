"""Executor: Hello → Init (import plugins, verify manifest hashes) → Ready → Execute loop.
Node calls run on the executor thread under torch.inference_mode(). Exceptions map to error kinds:
OutOfMemoryError → out_of_memory (after emptying the cache), leaxer.Cancelled → cancelled,
leaxer.UserError → invalid_input, ImportError/leaxer.Dependency → dependency. The worker exits
when stdin reaches EOF."""

from __future__ import annotations

from typing import BinaryIO


def run(stdin: BinaryIO, out: BinaryIO) -> int:
    raise NotImplementedError("workers lane: worker main loop")
