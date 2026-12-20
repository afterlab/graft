"""SDXL single-file checkpoints: one read, split by prefix, diffusers' converters, meta init + assign.

`from_single_file()` is not used: it re-reads the file per component and fetches configs from a hub
without a local config. Here the file is read once, split into its four components and each one is
built from the vendored configs. Prediction type comes from the checkpoint's marker keys
(`v_pred`, `ztsnr`), which community v-prediction checkpoints carry as empty tensors.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

import torch

from graft_core.configs import load_config
from graft_core.loading.meta import assign_weights, empty_module
from graft_core.loading.state_dict import dequantize_scaled_fp8, open_state_dict, read_header, split_by_prefix
from graft_core.loading.vae import VaeLayout, load_vae

UNET_PREFIX = "model.diffusion_model."
VAE_PREFIX = "first_stage_model."
CLIP_L_PREFIX = "conditioner.embedders.0.transformer."
CLIP_G_PREFIX = "conditioner.embedders.1.model."
PREFIXES = {"unet": UNET_PREFIX, "vae": VAE_PREFIX, "clip_l": CLIP_L_PREFIX, "clip_g": CLIP_G_PREFIX}
MARKER_KEYS = ("v_pred", "ztsnr")
# Keys that identify an SDXL base UNet (ADM label embedding over pooled text + size ids).
_SDXL_UNET_KEY = UNET_PREFIX + "label_emb.0.0.weight"
_SDXL_ADM_IN = 2816
_POSITION_IDS = ("text_model.embeddings.position_ids", "embeddings.position_ids")


class UnsupportedCheckpoint(ValueError):
    """The file is not an SDXL single-file checkpoint."""


@dataclass(frozen=True)
class Prediction:
    """What a checkpoint's network predicts: `kind` is `eps` (noise) or `v` (velocity); `ztsnr`: trained to zero terminal SNR."""

    kind: str  # "eps" | "v"
    ztsnr: bool = False

    @property
    def label(self) -> str:
        return "v_ztsnr" if self.ztsnr else self.kind

    @classmethod
    def parse(cls, label: str) -> Prediction:
        table = {"eps": cls("eps"), "v": cls("v"), "v_ztsnr": cls("v", True)}
        if label not in table:
            raise ValueError(f"prediction must be one of {sorted(table)}, got {label!r}")
        return table[label]


def detect_prediction(keys: Iterable[str]) -> Prediction:
    """`v` when the `v_pred` marker exists, plus zero-terminal-SNR when `ztsnr` exists; else eps."""
    present = set(keys) & set(MARKER_KEYS)
    if "v_pred" in present:
        return Prediction("v", "ztsnr" in present)
    return Prediction("eps")


def check_sdxl(shapes: Mapping[str, tuple[int, ...]]) -> None:
    """Refuse anything that is not a full SDXL base checkpoint, with the reason."""
    if _SDXL_UNET_KEY not in shapes:
        raise UnsupportedCheckpoint(
            "no SDXL UNet (model.diffusion_model.label_emb) in this file: another model family "
            "or a UNet-only file, not loadable as an SDXL checkpoint"
        )
    if shapes[_SDXL_UNET_KEY][1] != _SDXL_ADM_IN:
        raise UnsupportedCheckpoint(f"label_emb takes {shapes[_SDXL_UNET_KEY][1]} inputs, SDXL base takes 2816")
    for name in ("vae", "clip_l", "clip_g"):
        if not any(k.startswith(PREFIXES[name]) for k in shapes):
            raise UnsupportedCheckpoint(f"checkpoint has no {name} weights ({PREFIXES[name]}*)")


@dataclass
class SdxlCheckpoint:
    unet: torch.nn.Module
    clip_l: torch.nn.Module
    clip_g: torch.nn.Module
    vae: torch.nn.Module
    vae_layout: VaeLayout
    prediction: Prediction
    unet_ldm_shapes: dict[str, tuple[int, ...]]


def inspect_checkpoint(path: str | Path) -> tuple[dict[str, tuple[int, ...]], Prediction]:
    """Header-only facts: every tensor shape and the detected prediction type (validated as SDXL)."""
    tensors, _ = read_header(path)
    shapes = {k: v.shape for k, v in tensors.items()}
    check_sdxl(shapes)
    return shapes, detect_prediction(shapes)


def load_sdxl_checkpoint(
    path: str | Path,
    *,
    device: str | torch.device,
    unet_dtype: torch.dtype = torch.float16,
    text_dtype: torch.dtype = torch.float16,
    vae_dtype: torch.dtype = torch.bfloat16,
    prediction: str = "auto",
) -> SdxlCheckpoint:
    """Load all four components of an SDXL checkpoint, reading the file once."""
    shapes, detected = inspect_checkpoint(path)
    pred = detected if prediction == "auto" else Prediction.parse(prediction)
    state = open_state_dict(path)
    parts, rest = split_by_prefix(state, PREFIXES, strip=False)
    del state
    unexpected = sorted(set(rest) - set(MARKER_KEYS))
    if unexpected:
        raise UnsupportedCheckpoint(f"unknown top-level keys: {unexpected[:10]}")

    unet = build_unet(parts.pop("unet"), device=device, dtype=unet_dtype)
    clip_l = build_clip_l(strip_prefix(parts.pop("clip_l"), CLIP_L_PREFIX), device=device, dtype=text_dtype)
    clip_g = build_clip_g(parts.pop("clip_g"), device=device, dtype=text_dtype)
    vae, layout = load_vae(strip_prefix(parts.pop("vae"), VAE_PREFIX), device=device, dtype=vae_dtype)
    unet_shapes = {k[len(UNET_PREFIX) :]: s for k, s in shapes.items() if k.startswith(UNET_PREFIX) and not k.endswith(".weight_scale")}
    return SdxlCheckpoint(unet, clip_l, clip_g, vae, layout, pred, unet_shapes)


def build_unet(ldm: Mapping[str, torch.Tensor], *, device, dtype, config: dict | None = None):
    """UNet from LDM keys (with the `model.diffusion_model.` prefix) via diffusers' converter; `config` is the
    diffusers config of the network (default: SDXL's vendored one). Attention runs through the shared call site."""
    from diffusers import UNet2DConditionModel
    from diffusers.loaders.single_file_utils import convert_ldm_unet_checkpoint

    from graft_core.sdxl.attention import route_through_attention

    config = config or load_config("sdxl", "unet")
    converted = convert_ldm_unet_checkpoint(dequantize_scaled_fp8(ldm, dtype), config)  # a merge saved with the fp8 store
    unet = empty_module(lambda: UNet2DConditionModel.from_config(config))
    assign_weights(unet, converted, device=device, dtype=dtype)
    return route_through_attention(unet.eval().requires_grad_(False))


def build_clip_l(hf: Mapping[str, torch.Tensor], *, device, dtype):
    """CLIP-L text model; SDXL checkpoints already use Hugging Face names under the prefix."""
    from transformers import CLIPTextConfig, CLIPTextModel

    config = CLIPTextConfig.from_dict(load_config("clip-l"))
    model = empty_module(lambda: CLIPTextModel(config))
    # Position ids are a non-persistent buffer in current transformers; older exports stored them.
    assign_weights(model, adapt_text_keys(model, hf), device=device, dtype=dtype, ignore_unexpected=_POSITION_IDS)
    return model.eval().requires_grad_(False)


def build_clip_g(open_clip: Mapping[str, torch.Tensor], *, device, dtype):
    """OpenCLIP bigG text tower (fused in_proj split, text_projection transposed) via diffusers."""
    from diffusers.loaders.single_file_utils import convert_open_clip_checkpoint
    from transformers import CLIPTextConfig, CLIPTextModelWithProjection

    config = CLIPTextConfig.from_dict(load_config("clip-g"))
    model = empty_module(lambda: CLIPTextModelWithProjection(config))
    converted = convert_open_clip_checkpoint(model, dict(open_clip), prefix=CLIP_G_PREFIX)
    assign_weights(
        model, adapt_text_keys(model, converted), device=device, dtype=dtype, ignore_unexpected=_POSITION_IDS
    )
    return model.eval().requires_grad_(False)


def text_tower(model):
    """The CLIP text transformer: `model.text_model` where the class wraps it, else the model itself
    (transformers 5 flattened `CLIPTextModel`; `CLIPTextModelWithProjection` still wraps it)."""
    return getattr(model, "text_model", model)


def adapt_text_keys(model, state: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Hugging Face CLIP names are `text_model.*`; drop that prefix when the class has no wrapper."""
    if hasattr(model, "text_model"):
        return dict(state)
    tag = "text_model."
    return {(k[len(tag) :] if k.startswith(tag) else k): v for k, v in state.items()}


def strip_prefix(state: Mapping[str, torch.Tensor], prefix: str) -> dict[str, torch.Tensor]:
    return {k[len(prefix) :]: v for k, v in state.items()}
