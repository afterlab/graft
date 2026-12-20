"""Descriptors of the FLUX components the loader nodes return (node-catalog.md 4.3, 4.6): plain JSON that rebuilds
the module through its registered loader, plus the facts nodes read without loading anything (sampling block,
memory mode, encoder placement). Shared helpers (`component`, `handle`, identities) are the SDXL ones.
"""

from __future__ import annotations

import hashlib
from typing import Any

import graft as g

from graft_core.loading.storage import estimate_bytes, storage_dtype
from graft_core.sdxl.descriptors import component, file_identity, handle

TRANSFORMER_LOADER = "graft_core.flux_transformer"
ENCODER_LOADER = "graft_core.flux_encoders"


def flow_sampling(variant: str) -> dict[str, Any]:
    """dev embeds distilled guidance and shifts with the image size; schnell has neither."""
    if variant == "dev":
        return {"kind": "flow", "guidance": True, "shift": {"mode": "dynamic", "base_shift": 0.5, "max_shift": 1.15}}
    return {"kind": "flow", "guidance": False, "shift": {"mode": "none"}}


def pair_identity(*parts: str) -> str:
    return hashlib.sha256("|".join(parts).encode()).hexdigest()


__all__ = ["ENCODER_LOADER", "TRANSFORMER_LOADER", "component", "estimate_bytes", "file_identity", "flow_sampling", "handle", "g",
           "pair_identity", "storage_dtype"]
