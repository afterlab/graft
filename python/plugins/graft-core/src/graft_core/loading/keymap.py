"""LDM -> diffusers name maps traced from diffusers' own single-file converters.

Hand-written rename tables drift from the converters that actually load the weights. Instead the
converter is run over the checkpoint's own key list with one meta tensor per key (no data, correct
shapes) and each tensor is followed by identity to the name it lands under. Renames keep identity, so
the result is the exact map the loader applies; any key the converter transforms instead of renaming
(none for the SDXL UNet) simply has no entry and is reported by the caller.
"""

from __future__ import annotations

from collections.abc import Mapping

import torch

UNET_PREFIX = "model.diffusion_model."


def trace_ldm_unet(shapes: Mapping[str, tuple[int, ...]], config: dict) -> dict[str, str]:
    """LDM UNet parameter name (without `model.diffusion_model.`) -> diffusers parameter name.

    `shapes` holds the checkpoint's UNet keys (with or without the prefix) and their shapes.
    """
    from diffusers.loaders.single_file_utils import convert_ldm_unet_checkpoint

    probes: dict[str, torch.Tensor] = {}
    for key, shape in shapes.items():
        bare = key[len(UNET_PREFIX) :] if key.startswith(UNET_PREFIX) else key
        probes[UNET_PREFIX + bare] = torch.empty(shape, device="meta")
    origin = {id(t): k[len(UNET_PREFIX) :] for k, t in probes.items()}
    converted = convert_ldm_unet_checkpoint(probes, config)
    return {origin[id(t)]: new for new, t in converted.items() if id(t) in origin}


def module_map(param_map: Mapping[str, str]) -> dict[str, str]:
    """Collapse a parameter map to modules: `a.b.weight -> x.y.weight` gives `a.b -> x.y`."""
    out: dict[str, str] = {}
    for old, new in param_map.items():
        old_mod, _, old_leaf = old.rpartition(".")
        new_mod, _, new_leaf = new.rpartition(".")
        if old_leaf == new_leaf and old_mod and new_mod:
            out[old_mod] = new_mod
    return out


def underscored(name: str) -> str:
    """Module path in the flattened form kohya-style adapter files use (`a.b_c.0` -> `a_b_c_0`)."""
    return name.replace(".", "_")
