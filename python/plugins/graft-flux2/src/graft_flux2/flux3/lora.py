"""LoRA targets of the FLUX 3 transformer (`FamilySpec.lora`): every live module under its diffusers name, plus the BFL
names (`single_blocks.0.q_proj`, `content_mode_blocks.image.0.mlp_in`, ...) traced row by row through diffusers' FLUX 3
converter as the FLUX.2 index does (`graft_flux2.lora`), so ComfyUI / BFL, diffusers / ai-toolkit and kohya names all
land, and `final_layer.image.adaLN_modulation.1` reaches `norm_out.linear` with scale and shift swapped. Text encoder
adapters are not applied."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from graft_core.loading.state_dict import read_header, strip_prefixes
from graft_core.loras import targets as t


def model_index(arch: str, base: Path) -> t.ComponentIndex:
    from graft_flux2.flux3 import network
    from graft_flux2.lora import transformer_index

    def build_index() -> t.ComponentIndex:
        header, _ = read_header(base)
        return transformer_index({k: tuple(v.shape) for k, v in strip_prefixes(header, network.PREFIXES).items()}, network)

    return t._cached(t._model_key(arch, base), build_index)


def lora(arch: str, base: Path | None) -> dict[str, Any]:
    return {} if base is None else {"model": model_index(arch, base)}
