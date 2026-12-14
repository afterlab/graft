"""Model loaders of the SD 1.x components: rebuild a module from its descriptor, reading only its own tensors."""

from __future__ import annotations

from typing import Any

import graft as g
from torch import nn

from graft_core.families.sd15 import checkpoint as ckpt
from graft_core.families.sd15.descriptors import CLIP_LOADER, UNET_LOADER, torch_dtype
from graft_core.loading.state_dict import open_state_dict


class Sd15TextEncoder(nn.Module):
    """The CLIP-L tower of an SD 1.x checkpoint (attribute `clip_l`, the name LoRA text indexes target)."""

    def __init__(self, clip_l: nn.Module):
        super().__init__()
        self.clip_l = clip_l


@g.model_loader(UNET_LOADER)
def load_unet(descriptor: dict[str, Any]) -> nn.Module:
    state = open_state_dict(descriptor["path"], prefixes=[ckpt.UNET_PREFIX])
    return ckpt.build_unet(state, device="cpu", dtype=torch_dtype(descriptor["dtype"]))


@g.model_loader(CLIP_LOADER)
def load_text_encoder(descriptor: dict[str, Any]) -> Sd15TextEncoder:
    state = open_state_dict(descriptor["path"], prefixes=[ckpt.CLIP_PREFIX])
    return Sd15TextEncoder(ckpt.build_clip_l(state, device="cpu", dtype=torch_dtype(descriptor["dtype"])))
