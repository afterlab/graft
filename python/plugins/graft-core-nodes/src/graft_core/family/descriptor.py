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
# sampler_hooks[{id, ...}] (sampling/extensions.py), settings{name: {title, value}} (sampling/settings.py)
DESCRIPTOR_KEYS = ("loader", "key", "arch", "family", "variant", "name", "bytes", "path", "components", "sha256", "dtype", "storage",
                   "compute_dtype", "quant", "memory_mode", "residency", "sampling", "latent", "patches", "patched_key", "lora_role",
                   "attention", "compile", "sampler_hooks", "settings")

_DTYPES = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}


def torch_dtype(label: str) -> torch.dtype:
    """The dtype of a `dtype` choice: `fp16`, `bf16` or `fp32`."""
    return _DTYPES[label]


def file_identity(ref: g.ModelFileRef, path: Path) -> str:
    """The file's content hash from the registry, else a hash of its path, size and modification time."""
    if ref.sha256:
        return ref.sha256
    stat = path.stat()
    return hashlib.sha256(f"{path}|{stat.st_size}|{stat.st_mtime_ns}".encode()).hexdigest()


def component(loader: str, part: str, *, ref: g.ModelFileRef, path: Path, identity: str, dtype: str, arch: str, nbytes: int,
              family: str | None = None, variant: str | None = None, sampling: dict[str, Any] | None = None, weight_dtype: str | None = None,
              compute_dtype: str | None = None, storage: str | None = None, file_storage: str | None = None, quant: Any = None,
              memory_mode: str | None = None, device: str | None = None, encoder: str | None = None, subtype: str | None = None,
              slot: str | None = None, layers: int | None = None, vision: str | None = None, mmproj: str | None = None,
              vae: str | None = None, standalone: bool | None = None, options: dict[str, Any] | None = None) -> dict[str, Any]:
    """One component descriptor; `part` tells a single-file checkpoint's network, text encoders and VAE apart. The optional keys
    mean the same in every family and are left out when None:

    - `family`, `variant`, `sampling` (the block the samplers read), `weight_dtype` (the storage the user asked for);
    - `compute_dtype`, `storage` (how the linears are held), `file_storage` (how the file holds them), `quant` (its quantisation);
    - `memory_mode` (`gpu | model_offload | sequential_offload`, else the worker's), `device` (`auto | gpu | stream | cpu`);
    - text encoders: `encoder` (the runtime's name of the network), `subtype`, `slot`, `layers` (the ones built), `vision`, `mmproj`;
    - VAEs: `vae` (the registered id), `standalone` (from a file of its own).

    `options` holds what only this family's loader and nodes read."""
    shared = {"family": family, "variant": variant, "sampling": sampling, "weight_dtype": weight_dtype, "compute_dtype": compute_dtype,
              "storage": storage, "file_storage": file_storage, "quant": quant, "memory_mode": memory_mode, "device": device,
              "encoder": encoder, "subtype": subtype, "slot": slot, "layers": layers, "vision": vision, "mmproj": mmproj, "vae": vae,
              "standalone": standalone}
    return {
        "loader": loader,
        "key": f"{loader}:{identity}:{dtype}",
        "arch": arch,
        "name": f"{ref.name} ({part})" if ref.name else part,
        "bytes": nbytes,
        "path": str(path),
        "sha256": identity,
        "dtype": dtype,
        **{key: value for key, value in shared.items() if value is not None},
        **(options or {}),
    }


def handle(descriptor: dict[str, Any]) -> g.ModelHandle:
    """The handle a loader node returns for a `component` descriptor."""
    return g.ModelHandle(descriptor=descriptor, key=descriptor["key"], arch=descriptor["arch"])


def derive(source: g.ModelHandle, **changes: Any) -> g.ModelHandle:
    """A handle on the same weights with a changed descriptor; the source is never mutated."""
    return handle({**source.descriptor, **changes})
