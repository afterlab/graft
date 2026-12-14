"""LoRA targets of SD 1.x: the UNet by LDM (kohya `lora_unet_input_blocks_*`) and diffusers names, CLIP-L as `te1`
(kohya `lora_te_` / `lora_te1_`, `text_encoder.`), traced from the base file's own key list like SDXL's."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from graft_core.families.sd15.config import unet_config
from graft_core.loading.keymap import module_map, trace_ldm_unet
from graft_core.loading.state_dict import read_header
from graft_core.loras import targets as t

_UNET = "model.diffusion_model."


def _shapes(linear: bool, channels: int) -> dict[str, tuple[int, ...]]:
    from diffusers import UNet2DConditionModel

    from graft_core.loading.meta import empty_module

    return t.weight_shapes(empty_module(lambda: UNet2DConditionModel.from_config(unet_config(linear_projection=linear, base_channels=channels))))


def model_index(base: Path) -> t.ComponentIndex:
    from graft_core.families.sd15.checkpoint import config_of

    header, _ = read_header(base)
    unet = {k[len(_UNET):]: v.shape for k, v in header.items() if k.startswith(_UNET)}
    config = config_of({_UNET + k: s for k, s in unet.items()})
    linear, channels = config["use_linear_projection"], config["block_out_channels"][0]
    shapes = t._cached(("shapes", "sd15-unet", linear, channels), lambda: _shapes(linear, channels))

    def build() -> t.ComponentIndex:
        traced = module_map(trace_ldm_unet(unet, config))
        index = t.direct_index("unet", shapes)
        for ldm, diffusers in traced.items():
            if diffusers in shapes:
                index.add((ldm,), index.sources[diffusers])
        return index

    return t._cached(t._model_key("sd15", base), build)


def lora(arch: str, base: Path | None) -> dict[str, Any]:
    return {"te1": t._clip_l_index()} if base is None else {"model": model_index(base)}
