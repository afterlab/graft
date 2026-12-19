"""SeedVR2 files: descriptors from the header and the model loaders (transformer and VAE).

Transformers: the repackaged single files (3B, 7B, 7B sharp; fp16, fp8 e4m3fn, int8 ConvRot, nvfp4, mxfp8), which also
carry the release's precomputed text embeddings (`positive_conditioning` 58 x 5120, `negative_conditioning` 64 x 5120;
the release's `pos_emb.pt` / `neg_emb.pt`). Quantised and fp8 linears keep their storage (Q1's loader), everything else
computes in the chosen dtype. The VAE: the release's `ema_vae` as safetensors.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import graft as g
import torch
import torch.nn as nn

from graft_core.family.descriptor import file_identity
from graft_core.loading.meta import LoadError, assign_weights, empty_module
from graft_core.loading.state_dict import open_state_dict, read_header
from graft_restore.seedvr2.config import COND_KEYS, DiTConfig, VAEConfig, dit_config, ignored_keys, is_dit, is_vae, vae_config

DIT_LOADER = "graft_restore.seedvr2.dit"
VAE_LOADER = "graft_restore.seedvr2.vae"
ARCH = "seedvr2"
VAE_ARCH = "seedvr2_vae"
DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
_BYTES = {"F8_E4M3": 1, "F8_E5M2": 1, "I8": 1, "U8": 1, "BF16": 2, "F16": 2, "F32": 4, "I32": 4, "I64": 8}


def _dtype(choice: str) -> str:
    if choice == "auto":
        return "bf16" if torch.cuda.is_available() else "fp32"  # the release computes in bf16
    if choice not in DTYPES:
        raise g.UserError(f"dtype must be auto or one of {list(DTYPES)}, got {choice!r}")
    return choice


def _nbytes(header: dict[str, Any]) -> int:
    return sum(torch.Size(t.shape).numel() * _BYTES.get(t.dtype, 2) for t in header.values())


def variant(cfg: DiTConfig) -> str:
    return "3B" if cfg.version == 2 else "7B"


def describe_dit(path: Path, *, ref: g.ModelFileRef | None = None, dtype: str = "auto") -> dict[str, Any]:
    path = Path(path)
    header, _ = read_header(path)
    if not is_dit(header):
        raise g.ModelLoadError(f"{path.name} is not a SeedVR2 transformer (no vid_in / emb_in / txt_in tensors)")
    if COND_KEYS[0] not in header:
        raise g.Unsupported(f"{path.name} carries no text conditioning (positive_conditioning); use a repackaged single-file "
                            "SeedVR2 checkpoint that includes it (the declared downloads do)")
    try:
        cfg = dit_config(header)
    except (KeyError, ValueError) as err:
        raise g.ModelLoadError(f"{path.name}: {err}") from err
    dt = _dtype(dtype)
    identity = file_identity(ref, path) if ref is not None else str(path)
    return {"loader": DIT_LOADER, "key": f"{DIT_LOADER}:{identity}:{dt}", "arch": ARCH, "name": (ref.name if ref else None) or path.name,
            "bytes": _nbytes(header), "path": str(path), "sha256": identity, "dtype": dt, "variant": variant(cfg), "config": cfg.to_json()}


def describe_vae(path: Path, *, ref: g.ModelFileRef | None = None, dtype: str = "auto") -> dict[str, Any]:
    path = Path(path)
    header, _ = read_header(path)
    if not is_vae(header):
        raise g.ModelLoadError(f"{path.name} is not the SeedVR2 video VAE (no 3-D decoder.conv_in / upscale_conv tensors)")
    cfg = vae_config(header)
    if not cfg.has_encoder:
        raise g.Unsupported(f"{path.name} holds only the decoder; SeedVR2 encodes its input, so the full VAE is needed")
    dt = _dtype(dtype)
    identity = file_identity(ref, path) if ref is not None else str(path)
    nbytes = sum(torch.Size(t.shape).numel() for t in header.values()) * DTYPES[dt].itemsize
    return {"loader": VAE_LOADER, "key": f"{VAE_LOADER}:{identity}:{dt}", "arch": VAE_ARCH, "name": (ref.name if ref else None) or path.name,
            "bytes": nbytes, "path": str(path), "sha256": identity, "dtype": dt, "config": cfg.to_json()}


def load_dit_from(path: str | Path, cfg: DiTConfig, dtype: torch.dtype, name: str = "SeedVR2") -> nn.Module:
    from graft_core.components.quant import read_quant_state
    from graft_core.loading.quant import load_quantized
    from graft_restore.seedvr2.dit import NaDiT

    module = empty_module(lambda: NaDiT(cfg, dtype))
    state = read_quant_state(path)
    pos = state.pop(COND_KEYS[0])
    neg = state.pop(COND_KEYS[1], None)
    skip = ignored_keys(state)
    try:
        report = load_quantized(module, {k: v for k, v in state.items() if k not in skip}, device="cpu", compute_dtype=dtype)
    except LoadError as err:
        raise g.ModelLoadError(f"{name}: {err}") from err
    module.register_buffer("positive", pos.to(dtype), persistent=False)
    module.register_buffer("negative", (neg if neg is not None else torch.zeros_like(pos)).to(dtype), persistent=False)
    module.load_report = report.summary()
    return module.eval().requires_grad_(False)


@g.model_loader(DIT_LOADER)
def load_dit(descriptor: dict[str, Any]) -> nn.Module:
    return load_dit_from(descriptor["path"], DiTConfig.from_json(descriptor["config"]), DTYPES[descriptor["dtype"]], descriptor.get("name", "SeedVR2"))


def load_vae_from(path: str | Path, cfg: VAEConfig, dtype: torch.dtype, name: str = "SeedVR2 VAE") -> nn.Module:
    from graft_restore.seedvr2.vae import SeedVR2VAE

    module = empty_module(lambda: SeedVR2VAE(cfg))
    try:
        assign_weights(module, open_state_dict(path), device="cpu", dtype=dtype)
    except LoadError as err:
        raise g.ModelLoadError(f"{name}: {err}") from err
    return module.eval().requires_grad_(False)


@g.model_loader(VAE_LOADER)
def load_vae(descriptor: dict[str, Any]) -> nn.Module:
    return load_vae_from(descriptor["path"], VAEConfig.from_json(descriptor["config"]), DTYPES[descriptor["dtype"]], descriptor.get("name", "SeedVR2 VAE"))
