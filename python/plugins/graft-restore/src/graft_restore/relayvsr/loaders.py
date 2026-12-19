"""RelayVSR files: descriptors from the header and the model loaders (reference model and decoder).

The reference model is read through Q1's quantised loader (int8 ConvRot linears of the repackaged files keep their
storage, everything else computes in the chosen dtype); the release's diffusers-named files are renamed to the original
Wan names on the way in. The fixed prompt embedding stored in the file becomes the `prompt` buffer.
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
from graft_restore.relayvsr.config import PROMPT, FlashConfig, WanConfig, flash_config, is_flash, is_wan, original_name, wan_config

WAN_LOADER = "graft_restore.relayvsr.wan"
FLASH_LOADER = "graft_restore.relayvsr.flash"
ARCH = "relayvsr"
FLASH_ARCH = "relayvsr_decoder"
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


def describe_wan(path: Path, *, ref: g.ModelFileRef | None = None, dtype: str = "auto") -> dict[str, Any]:
    path = Path(path)
    header, meta = read_header(path)
    if not is_wan(header):
        raise g.ModelLoadError(f"{path.name} is not a RelayVSR reference model (no low-quality projection lq_proj_in / lq_proj); "
                               "a plain Wan 2.2 TI2V-5B file cannot upscale")
    if PROMPT not in header and "prompt_embeds" not in header:
        raise g.Unsupported(f"{path.name} carries no prompt embedding (positive_conditioning); use a RelayVSR file that includes it")
    try:
        cfg = wan_config(header, meta)
    except (KeyError, ValueError) as err:
        raise g.ModelLoadError(f"{path.name}: {err}") from err
    dt = _dtype(dtype)
    identity = file_identity(ref, path) if ref is not None else str(path)
    return {"loader": WAN_LOADER, "key": f"{WAN_LOADER}:{identity}:{dt}", "arch": ARCH, "name": (ref.name if ref else None) or path.name,
            "bytes": _nbytes(header), "path": str(path), "sha256": identity, "dtype": dt, "scale": cfg.scale, "config": cfg.to_json()}


def describe_flash(path: Path, *, ref: g.ModelFileRef | None = None, dtype: str = "auto") -> dict[str, Any]:
    path = Path(path)
    header, meta = read_header(path)
    if not is_flash(header):
        raise g.ModelLoadError(f"{path.name} is not a RelayVSR decoder (no lr_encoder / condition_key / residual_projection tensors)")
    cfg = flash_config(header, meta, name=path.name)
    dt = _dtype(dtype)
    identity = file_identity(ref, path) if ref is not None else str(path)
    nbytes = sum(torch.Size(t.shape).numel() for t in header.values()) * DTYPES[dt].itemsize
    return {"loader": FLASH_LOADER, "key": f"{FLASH_LOADER}:{identity}:{dt}", "arch": FLASH_ARCH, "name": (ref.name if ref else None) or path.name,
            "bytes": nbytes, "path": str(path), "sha256": identity, "dtype": dt, "scale": cfg.scale, "config": cfg.to_json()}


def wan_state(state: dict[str, Any]) -> tuple[dict[str, Any], torch.Tensor]:
    """The file's tensors under the network's names, and the prompt embedding `[L, text_dim]`."""
    out = {}
    for key, value in state.items():
        name = original_name(key)
        if name.startswith("lq_proj_in.norm") and getattr(value, "dim", lambda: 0)() == 3:
            value = value.flatten()  # the release's RMSNorm2d stores [C, 1, 1]
        out[name] = value
    prompt = out.pop(PROMPT)
    return out, prompt.reshape(-1, prompt.shape[-1])


def load_wan_from(path: str | Path, cfg: WanConfig, dtype: torch.dtype, name: str = "RelayVSR") -> nn.Module:
    from graft_core.components.quant import read_quant_state
    from graft_core.loading.quant import load_quantized
    from graft_restore.relayvsr.wan import RelayWan

    module = empty_module(lambda: RelayWan(cfg))
    state, prompt = wan_state(read_quant_state(path))
    try:
        report = load_quantized(module, state, device="cpu", compute_dtype=dtype)
    except LoadError as err:
        raise g.ModelLoadError(f"{name}: {err}") from err
    module.register_buffer("prompt", prompt.to(dtype), persistent=False)
    module.load_report = report.summary()
    return module.eval().requires_grad_(False)


@g.model_loader(WAN_LOADER)
def load_wan(descriptor: dict[str, Any]) -> nn.Module:
    return load_wan_from(descriptor["path"], WanConfig.from_json(descriptor["config"]), DTYPES[descriptor["dtype"]], descriptor.get("name", "RelayVSR"))


def load_flash_from(path: str | Path, cfg: FlashConfig, dtype: torch.dtype, name: str = "RelayVSR decoder") -> nn.Module:
    from graft_restore.relayvsr.flash import RelayFlash

    module = empty_module(lambda: RelayFlash(cfg))
    try:
        assign_weights(module, open_state_dict(path), device="cpu", dtype=dtype)
    except LoadError as err:
        raise g.ModelLoadError(f"{name}: {err}") from err
    return module.eval().requires_grad_(False)


@g.model_loader(FLASH_LOADER)
def load_flash(descriptor: dict[str, Any]) -> nn.Module:
    return load_flash_from(descriptor["path"], FlashConfig.from_json(descriptor["config"]), DTYPES[descriptor["dtype"]],
                           descriptor.get("name", "RelayVSR decoder"))


__all__ = ["ARCH", "DTYPES", "FLASH_ARCH", "describe_flash", "describe_wan", "load_flash", "load_wan"]
