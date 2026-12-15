"""SD 1.x single-file checkpoints (LDM layout): detection, prediction type, and the three components.

Layout: `model.diffusion_model.*` (UNet, input_blocks / middle_block / output_blocks), `cond_stage_model.transformer.*`
(CLIP-L, Hugging Face names), `first_stage_model.*` (KL VAE). SD 2.x files (OpenCLIP text tower, 1024-wide context) are
refused with their reason. eps is the default; v-prediction SD 1.x files say so with a `v_pred` marker tensor or a sidecar
YAML (`parameterization: "v"`) next to the checkpoint.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from pathlib import Path

import torch

from graft_core.families.sd15.config import CONTEXT_DIM, unet_config
from graft_core.loading import sdxl as base
from graft_core.loading.sdxl import Prediction, UnsupportedCheckpoint

UNET_PREFIX = base.UNET_PREFIX
VAE_PREFIX = base.VAE_PREFIX
CLIP_PREFIX = "cond_stage_model.transformer."
_CROSS_KEY = UNET_PREFIX + "input_blocks.1.1.transformer_blocks.0.attn2.to_k.weight"
_PROJ_KEY = UNET_PREFIX + "input_blocks.1.1.proj_in.weight"
_OPEN_CLIP = "cond_stage_model.model."
_SDXL_MARK = "conditioner.embedders."


def is_sd15(shapes: Mapping[str, tuple[int, ...]]) -> bool:
    """True for an SD 1.x checkpoint: an LDM UNet with a 768-wide cross attention and a CLIP-L text tower."""
    cross = shapes.get(_CROSS_KEY)
    return cross is not None and len(cross) == 2 and cross[1] == CONTEXT_DIM and any(k.startswith(CLIP_PREFIX) for k in shapes)


def claims(shapes: Mapping[str, tuple[int, ...]]) -> bool:
    """A file with the LDM `cond_stage_model` text tower is an SD 1.x / 2.x file (SDXL names it `conditioner`): this
    family answers for it, loading SD 1.x and refusing SD 2.x with the reason."""
    return any(k.startswith("cond_stage_model.") for k in shapes)


def check_sd15(shapes: Mapping[str, tuple[int, ...]]) -> None:
    """Refuse anything that is not an SD 1.x checkpoint, with the reason."""
    if any(k.startswith(_SDXL_MARK) for k in shapes):
        raise UnsupportedCheckpoint("this is an SDXL checkpoint, not SD 1.x")
    if any(k.startswith(_OPEN_CLIP) for k in shapes):
        raise UnsupportedCheckpoint("SD 2.x checkpoints (OpenCLIP text tower, 1024-wide context) are not supported")
    cross = shapes.get(_CROSS_KEY)
    if cross is None:
        raise UnsupportedCheckpoint("no SD 1.x UNet (model.diffusion_model.input_blocks.1.1) in this file")
    if cross[1] != CONTEXT_DIM:
        raise UnsupportedCheckpoint(f"cross attention takes {cross[1]} inputs, SD 1.x takes {CONTEXT_DIM}")
    for name, prefix in (("text encoder", CLIP_PREFIX), ("VAE", VAE_PREFIX)):
        if not any(k.startswith(prefix) for k in shapes):
            raise UnsupportedCheckpoint(f"checkpoint has no {name} weights ({prefix}*)")


def linear_projection(shapes: Mapping[str, tuple[int, ...]]) -> bool:
    """proj_in is a 2-D weight in linear-projection checkpoints, a 1x1 convolution in the original ones."""
    return len(shapes.get(_PROJ_KEY, ())) == 2


_V_YAML = re.compile(r"^\s*parameterization\s*:\s*['\"]?v['\"]?\s*(#.*)?$", re.MULTILINE)


def yaml_prediction(path: str | Path) -> str | None:
    """`"v"` / `"eps"` from the sidecar YAML of a checkpoint (`name.yaml` or `name.yml`, the A1111 convention),
    None without one or when it does not say."""
    p = Path(path)
    for ext in (".yaml", ".yml"):
        side = p.with_suffix(ext)
        if side.is_file():
            try:
                text = side.read_text(encoding="utf-8", errors="replace")
            except OSError:
                return None
            if _V_YAML.search(text):
                return "v"
            if re.search(r"^\s*parameterization\s*:", text, re.MULTILINE):
                return "eps"
    return None


def detect_prediction(shapes: Mapping[str, tuple[int, ...]], path: str | Path | None = None) -> Prediction:
    """v when the file carries a `v_pred` marker or its YAML says `parameterization: "v"`; else eps."""
    marked = base.detect_prediction(shapes)
    if marked.kind == "v":
        return marked
    if path is not None and yaml_prediction(path) == "v":
        return Prediction("v")
    return Prediction("eps")


def base_channels(shapes: Mapping[str, tuple[int, ...]]) -> int:
    """Width of the first UNet level (conv_in's output channels)."""
    return int(shapes[UNET_PREFIX + "input_blocks.0.0.weight"][0])


def config_of(shapes: Mapping[str, tuple[int, ...]]) -> dict:
    return unet_config(linear_projection=linear_projection(shapes), base_channels=base_channels(shapes))


def build_unet(ldm: Mapping[str, torch.Tensor], *, device, dtype):
    """The SD 1.x UNet from LDM keys (with the `model.diffusion_model.` prefix)."""
    return base.build_unet(ldm, device=device, dtype=dtype, config=config_of({k: tuple(v.shape) for k, v in ldm.items()}))


def build_clip_l(state: Mapping[str, torch.Tensor], *, device, dtype):
    """CLIP-L from the `cond_stage_model.transformer.` tensors (prefix kept or already stripped)."""
    from transformers import CLIPTextConfig, CLIPTextModel

    from graft_core.configs import load_config
    from graft_core.loading.meta import assign_weights, empty_module

    stripped = {(k[len(CLIP_PREFIX):] if k.startswith(CLIP_PREFIX) else k): v for k, v in state.items()}
    layers = {int(m.group(1)) for k in stripped if (m := re.search(r"encoder\.layers\.(\d+)\.", k))}
    config = CLIPTextConfig.from_dict({**load_config("clip-l"), "num_hidden_layers": len(layers)})
    model = empty_module(lambda: CLIPTextModel(config))
    assign_weights(model, base.adapt_text_keys(model, stripped), device=device, dtype=dtype, ignore_unexpected=base._POSITION_IDS)
    return model.eval().requires_grad_(False)
