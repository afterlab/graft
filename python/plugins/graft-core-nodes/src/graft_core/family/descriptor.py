"""Model descriptors (node-catalog.md 4.3): the plain JSON a loader node returns and the model manager rebuilds a
module from. The key names the weights only, so a descriptor derived from another (`ClipSetLastLayer`,
`SetFlowShift`, a LoRA patch) keeps the key and the module stays shared.

Descriptor keys every family uses the same way: `DESCRIPTOR_KEYS`.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import graft as g
import torch

# loader, key, arch, family, variant, name, bytes, path | components{name: {path, sha256}}, sha256, dtype, storage, compute_dtype,
# quant{format, ...}, memory_mode, residency, sampling{...}, latent{...}, patches, patched_key, lora_role, attention, compile,
# sampler_hooks[{id, ...}] (sampling/extensions.py)
DESCRIPTOR_KEYS = ("loader", "key", "arch", "family", "variant", "name", "bytes", "path", "components", "sha256", "dtype", "storage",
                   "compute_dtype", "quant", "memory_mode", "residency", "sampling", "latent", "patches", "patched_key", "lora_role",
                   "attention", "compile", "sampler_hooks")

_DTYPES = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}


def torch_dtype(label: str) -> torch.dtype:
    return _DTYPES[label]


def file_identity(ref: g.ModelFileRef, path: Path) -> str:
    """The file's content hash from the registry, else a hash of its path, size and modification time."""
    if ref.sha256:
        return ref.sha256
    stat = path.stat()
    return hashlib.sha256(f"{path}|{stat.st_size}|{stat.st_mtime_ns}".encode()).hexdigest()


def component(loader: str, part: str, *, ref: g.ModelFileRef, path: Path, identity: str, dtype: str, arch: str,
              nbytes: int, **extra: Any) -> dict[str, Any]:
    """One component descriptor; `part` tells a single-file checkpoint's network, text encoders and VAE apart."""
    return {
        "loader": loader,
        "key": f"{loader}:{identity}:{dtype}",
        "arch": arch,
        "name": f"{ref.name} ({part})" if ref.name else part,
        "bytes": nbytes,
        "path": str(path),
        "sha256": identity,
        "dtype": dtype,
        **extra,
    }


def handle(descriptor: dict[str, Any]) -> g.ModelHandle:
    return g.ModelHandle(descriptor=descriptor, key=descriptor["key"], arch=descriptor["arch"])


def derive(source: g.ModelHandle, **changes: Any) -> g.ModelHandle:
    """A handle on the same weights with a changed descriptor; the source is never mutated."""
    return handle({**source.descriptor, **changes})
