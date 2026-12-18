"""Where output nodes write: the sink's output folder with the same prefix rules as the core SaveImage."""

from __future__ import annotations

from pathlib import Path

import graft as g
from graft_core.image.save import SAVE_FOLDER, next_path, safe_prefix  # noqa: F401  (one implementation of the prefix and numbering rules)


def output_path(ctx: g.Context, node: str, prefix: str, ext: str) -> Path:
    """The next free `<prefix>_NNNNN.<ext>` in the output folder (created exclusively)."""
    sink = ctx.sink()
    if sink is None:
        raise g.UserError(f"{node} is an output node; the host gave it no output folder")
    sub, stem = safe_prefix(prefix, sink.get("filename_prefix") or "graft")
    out = Path(sink["output_dir"])
    return next_path(out / sub if sub else out, stem, ext)
