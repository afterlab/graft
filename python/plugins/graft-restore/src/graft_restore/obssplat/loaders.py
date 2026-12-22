# SPDX-License-Identifier: Apache-2.0
"""ObsSplat files: the self-describing weights file (format `obssplat` v1, the model configuration in its metadata), the descriptor and
the loader; LoRA adapters are merged in FP32 at load (a model with an adapter is a model of its own in the cache)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import graft as g
import torch

from graft_core.toolkit.descriptors import file_identity
from graft_core.toolkit.weights import LoadError, assign_weights, empty_module, open_state_dict, read_header
from graft_restore.obssplat import lora
from graft_restore.obssplat.network import ObsSplat, ObsSplatConfig

LOADER = "graft_restore.obssplat.network"
ARCH = "obssplat"
FORMAT, FORMAT_VERSION = "obssplat", "1"


def config_from_shapes(shapes: dict[str, tuple[int, ...]], base: ObsSplatConfig | None = None) -> ObsSplatConfig:
    """The sizes the tensor shapes fix, over `base` (the release's configuration by default) for what they cannot say."""
    from dataclasses import replace

    trunk = [k for k in shapes if k.startswith("motion.trunk.") and k.endswith(".weight")]
    return replace(base or ObsSplatConfig(), feat_ch=shapes["encoder.rvrt.conv_before_upsampler.weight"][0],
                   motion_width=shapes["motion.coeff.weight"][1], motion_depth=len(trunk) + 1, num_knots=shapes["motion.coeff.weight"][0] // 2,
                   vis_knots=shapes["motion.vis.weight"][0] - 1, payload_ch=shapes["payload.payload.2.weight"][0],
                   fusion_embed=shapes["fusion.embed.0.weight"][0], decoder_width=shapes["decoder.inp.weight"][0],
                   decoder_blocks=1 + max(int(k.split(".")[2]) for k in shapes if k.startswith("decoder.blocks.")),
                   knots="learned" if "spline.centres" in shapes else "uniform",
                   exposure_cond="global" if "encoder.cond_in.weight" in shapes else "none",
                   scale_head="learned" if "scale_head.proj.weight" in shapes else "bicubic")


def read_config(path: Path) -> ObsSplatConfig:
    """The model configuration of an ObsSplat file; g.ModelLoadError with a sentence for any other file."""
    path = Path(path)
    try:
        _, meta = read_header(path)
    except g.ModelLoadError:
        raise
    except (OSError, ValueError) as err:
        raise g.ModelLoadError(f"{path.name}: not a safetensors file ({err})") from err
    meta = meta or {}
    if meta.get("format") != FORMAT:
        raise g.ModelLoadError(f"{path.name} is not an ObsSplat model: its metadata says format {meta.get('format')!r}, an ObsSplat file "
                               f"says {FORMAT!r} (the release's obssplat.safetensors)")
    if meta.get("format_version") != FORMAT_VERSION:
        raise g.ModelLoadError(f"{path.name}: ObsSplat format version {meta.get('format_version')!r}; this version of Graft reads version "
                               f"{FORMAT_VERSION}")
    try:
        cfg = ObsSplatConfig.from_dict(json.loads(meta["model_config"]))
        cfg.check()
        shaped = config_from_shapes({k: tuple(v.shape) for k, v in read_header(path)[0].items()}, cfg)
    except (KeyError, TypeError, ValueError) as err:
        raise g.ModelLoadError(f"{path.name}: its model_config cannot be used ({err})") from err
    if shaped != cfg:
        wrong = {k: (v, getattr(shaped, k)) for k, v in cfg.to_dict().items() if getattr(shaped, k) != v}
        raise g.ModelLoadError(f"{path.name}: its model_config and its tensors disagree (config, tensors: {wrong})")
    return cfg


def describe(path: Path, ref: g.ModelFileRef | None = None) -> dict[str, Any]:
    path = Path(path)
    cfg = read_config(path)
    header, meta = read_header(path)
    identity = file_identity(ref, path) if ref is not None else str(path)
    count = sum(torch.Size(v.shape).numel() for v in header.values())
    return {"loader": LOADER, "key": f"{LOADER}:{identity}", "arch": ARCH, "name": (ref.name if ref else None) or path.name,
            "bytes": count * 4, "path": str(path), "sha256": identity, "dtype": "fp32", "config": cfg.to_dict(),
            "release": (meta or {}).get("version", "")}


def with_lora(descriptor: dict[str, Any], path: Path, strength: float, identity: str) -> dict[str, Any]:
    """The descriptor of the model with an adapter merged in (its own cache key); the adapter's header is checked here."""
    try:
        lora.read_metadata(path)
    except (OSError, ValueError) as err:
        raise g.UserError(str(err)) from err
    return {**descriptor, "key": f"{descriptor['key']}+lora:{identity}:{float(strength):g}", "lora": [str(path), float(strength)]}


def load_from(path: str | Path, cfg: ObsSplatConfig, name: str = "ObsSplat", adapter: tuple[str, float] | None = None) -> ObsSplat:
    module = empty_module(lambda: ObsSplat(cfg))
    state = open_state_dict(path)
    if adapter is not None:
        try:
            state = lora.merge(state, adapter[0], adapter[1], cfg)
        except (OSError, ValueError) as err:
            raise g.ModelLoadError(f"{name}: {err}") from err
    try:
        assign_weights(module, state, device="cpu", dtype=torch.float32)
    except LoadError as err:
        raise g.ModelLoadError(f"{name}: {err}") from err
    return module.eval().requires_grad_(False)


@g.model_loader(LOADER)
def load(descriptor: dict[str, Any]) -> ObsSplat:
    adapter = tuple(descriptor["lora"]) if descriptor.get("lora") else None
    return load_from(descriptor["path"], ObsSplatConfig.from_dict(descriptor["config"]), descriptor.get("name", "ObsSplat"), adapter)
