"""Vision towers, built with transformers classes on the meta device and filled through the quant interface.

VL towers (`attach`): the vision tower of a Qwen2.5-VL, Qwen3-VL (deepstack) or Qwen3.5 encoder file, attached to the
decoder-LLM encoder built by `text.load`. The tower and the text model are wrapped in the release's multimodal model
class (`Qwen2_5_VLModel`, `Qwen3VLModel`, `Qwen3_5Model`) so the picture features, their placement at the pad tokens,
deepstack and the 3-axis rotary positions are transformers' own. Sizes come from the header; the rest from the
vendored release config.

Image encoders (`load_image_encoder`, `encode_images`): CLIP ViT (`vision_model.*` + `visual_projection`; ViT-H/14
for Wan I2V/FLF2V/Animate), SigLIP (Conv patch embedding, fixed grid; so400m-patch14-384: 729 tokens) and SigLIP2
(linear patch embedding, NaFlex variable grid; Z-Image Omni), each with its release's image processor
(`configs/{clip-vit-h,siglip,siglip2}/preprocessor_config.json`).
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from graft import module_device
from torch import nn

from graft_core.configs import config_dir, load_config

# encoder family -> (multimodal model class, its config class, vendored config folder)
VL_CLASSES = {"qwen3_vl": ("Qwen3VLModel", "Qwen3VLConfig", "qwen3-vl"),
              "qwen2_5_vl": ("Qwen2_5_VLModel", "Qwen2_5_VLConfig", "qwen2.5-vl"),
              "qwen3_5": ("Qwen3_5Model", "Qwen3_5Config", "qwen3.5"),
              "qwen4_moe": ("Qwen4MoeModel", "Qwen4MoeConfig", "qwen4")}
# (depth, deepstack mergers) -> indexes of the vision blocks feeding them (Qwen3-VL releases: 2B/4B 24 blocks, 8B/32B 27).
DEEPSTACK = {(24, 3): [5, 11, 17], (27, 3): [8, 16, 24]}
TOKEN_KEYS = ("image_token_id", "video_token_id", "vision_start_token_id", "vision_end_token_id")


def _shape(v: Any) -> tuple[int, ...]:
    shape = getattr(v, "shape", None)
    if shape is None and isinstance(v, (tuple, list)):
        shape = v[1]
    return tuple(shape or ())


def vision_prefix(header: dict[str, Any]) -> str | None:
    """The prefix of a VL file's vision tower (`visual.` or `model.visual.`), None without one."""
    keys = [k for k in header if k.endswith("patch_embed.proj.weight") and "visual." in k]
    return min(keys, key=len)[: -len("patch_embed.proj.weight")] if keys else None


def vision_config(family: str, header: dict[str, Any], prefix: str) -> dict[str, Any]:
    """The release's vision config with the sizes of the file's tower."""
    raw = load_config(VL_CLASSES[family][2])["vision_config"]
    v = {k[len(prefix):]: s for k, s in header.items() if k.startswith(prefix)}
    blocks = sorted({int(m.group(1)) for k in v for m in [re.match(r"blocks\.(\d+)\.", k)] if m})
    if not blocks:
        raise ValueError(f"no vision blocks under {prefix!r}")
    patch = _shape(v["patch_embed.proj.weight"])
    hidden = patch[0]
    raw.update(depth=len(blocks), hidden_size=hidden, patch_size=patch[-1], temporal_patch_size=patch[2])
    raw["num_heads"] = 16 if hidden in (1024, 1152, 1280) else max(1, hidden // 64)
    if family == "qwen2_5_vl":
        raw.update(intermediate_size=_shape(v["blocks.0.mlp.gate_proj.weight"])[0], out_hidden_size=_shape(v["merger.mlp.2.weight"])[0])
        raw.pop("model_type", None)
    else:
        raw.update(intermediate_size=_shape(v["blocks.0.mlp.linear_fc1.weight"])[0], out_hidden_size=_shape(v["merger.linear_fc2.weight"])[0],
                   num_position_embeddings=_shape(v["pos_embed.weight"])[0],
                   spatial_merge_size=int(round(math.sqrt(_shape(v["merger.linear_fc1.weight"])[1] / hidden))))
        mergers = len({int(m.group(1)) for k in v for m in [re.match(r"deepstack_merger_list\.(\d+)\.", k)] if m})
        if mergers == 0:
            raw["deepstack_visual_indexes"] = []
        elif (len(blocks), mergers) in DEEPSTACK:
            raw["deepstack_visual_indexes"] = DEEPSTACK[(len(blocks), mergers)]
        elif len(raw.get("deepstack_visual_indexes", [])) != mergers:
            raise ValueError(f"{mergers} deepstack mergers on a {len(blocks)}-block tower: no known layer indexes")
        raw.pop("model_type", None)
    return raw


def build_vl(encoder: Any, header: dict[str, Any], prefix: str) -> nn.Module:
    """The multimodal wrapper on the meta device around `encoder.model` (the built text model)."""
    import transformers

    from graft_core.components.attention import hf_impl
    from graft_core.loading.meta import empty_module

    family = encoder.info.family
    model_cls, config_cls, folder = VL_CLASSES[family]
    raw = load_config(folder)
    text = encoder.model.config
    # Qwen4: the wrapper is made with a text model of one layer and no n-gram table (80 GB before it would go to the meta device); the built
    # one takes its place, and its config that of the wrapper.
    small = {"num_hidden_layers": 1, "layer_types": text.layer_types[:1], "ple_layer_ids": []} if family == "qwen4_moe" else {}
    config = getattr(transformers, config_cls)(text_config={**text.to_dict(), **small}, vision_config=vision_config(family, header, prefix),
                                               **{k: raw[k] for k in TOKEN_KEYS if k in raw})
    for c in (config, config.text_config, config.vision_config):
        c._attn_implementation = hf_impl()
    vl = empty_module(lambda: getattr(transformers, model_cls)(config))
    vl.language_model = encoder.model
    if small:
        vl.config.text_config = text
    return vl


def attach(encoder: Any, path: str | Path | None = None) -> Any:
    """Load the vision tower of `path` (default: the file the encoder was built from) next to `encoder.model`, on the
    encoder's device. Idempotent; returns the encoder."""
    from graft_core.loading.meta import LoadError
    from graft_core.loading.quant import load_quantized
    from graft_core.text.gguf import read_header, read_quant_state

    if getattr(encoder, "visual", None) is not None:
        return encoder
    if encoder.info.family not in VL_CLASSES:
        raise ValueError(f"{encoder.info.family} encoders have no vision tower")
    path = Path(path or encoder.source)
    header, _meta = read_header(path)
    prefix = vision_prefix(header)
    if prefix is None:
        raise LoadError(f"{path.name} has no vision tower (visual.*); use a VL encoder file that ships one")
    vl = build_vl(encoder, header, prefix)
    state = {k[len(prefix):]: t for k, t in read_quant_state(path, prefixes=[prefix]).items() if k.startswith(prefix)}
    expected = set(vl.visual.state_dict().keys())
    missing, unexpected = sorted(expected - set(state)), sorted(set(state) - expected)
    if missing or unexpected:
        raise LoadError(f"{path.name}: {encoder.info.family} vision tower does not match ({len(missing)} missing {missing[:6]}, "
                        f"{len(unexpected)} unexpected {unexpected[:6]})")
    device = module_device(encoder.model)
    load_quantized(vl.visual, state, device=device, compute_dtype=encoder.compute_dtype)
    vl.visual.eval().requires_grad_(False)
    encoder.visual = vl.visual
    object.__setattr__(encoder, "vl", vl)  # not a submodule: its parts are registered on the encoder already
    return encoder


def dry_vision(family: str, header: dict[str, Any]) -> tuple[list[str], list[str], int]:
    """(missing, unexpected, deepstack mergers) of a file's vision tower against the module built on meta."""
    import transformers

    from graft_core.components.attention import hf_impl
    from graft_core.loading.meta import empty_module

    prefix = vision_prefix(header)
    if prefix is None:
        return [], [], 0
    model_cls, config_cls, folder = VL_CLASSES[family]
    cfg = vision_config(family, header, prefix)
    vcls = type(getattr(transformers, config_cls)().vision_config)
    vcfg = vcls(**cfg)
    vcfg._attn_implementation = hf_impl()
    module = empty_module(lambda: transformers.AutoModel.from_config(vcfg))
    expected = set(module.state_dict().keys())
    have = {k[len(prefix):] for k in header if k.startswith(prefix)}
    have = {k for k in have if not k.endswith(_SCALE_SUFFIXES)}
    return sorted(expected - have), sorted(have - expected), len(cfg.get("deepstack_visual_indexes", []))


_SCALE_SUFFIXES = (".scale_weight", ".scale_input", ".weight_scale", ".input_scale", ".comfy_quant", ".weight_scale_2")


# ---- stand-alone image encoders --------------------------------------------------------------------------------

@dataclass
class ImageEncoderInfo:
    kind: str  # clip | siglip | siglip2
    prefix: str  # the file's prefix of the vision transformer ("vision_model.")
    layers: int
    hidden: int
    intermediate: int
    heads: int
    patch: int
    positions: int
    projection: int | None = None  # CLIP visual_projection width
    head: bool = False  # SigLIP attention-pooling head present
    storage: str = ""
    ignored: list[str] = field(default_factory=list)

    @property
    def tokens(self) -> int:
        return self.positions


# kind -> (transformers model class, config class, vendored folder)
IMAGE_ENCODERS = {"clip": ("CLIPVisionModelWithProjection", "CLIPVisionConfig", "clip-vit-h"),
                  "siglip": ("SiglipVisionModel", "SiglipVisionConfig", "siglip"),
                  "siglip2": ("Siglip2VisionModel", "Siglip2VisionConfig", "siglip2")}


def detect_image_encoder(header: dict[str, Any]) -> ImageEncoderInfo:
    """CLIP / SigLIP / SigLIP2 vision transformer from a header (Hugging Face names under `vision_model.`)."""
    keys = [k for k in header if k.endswith("embeddings.patch_embedding.weight")]
    if not keys:
        raise ValueError("no embeddings.patch_embedding.weight: not a CLIP / SigLIP vision encoder")
    key = min(keys, key=len)
    prefix = key[: -len("embeddings.patch_embedding.weight")]
    v = {k[len(prefix):]: s for k, s in header.items() if k.startswith(prefix)}
    layers = 1 + max(int(m.group(1)) for k in v for m in [re.match(r"encoder\.layers\.(\d+)\.", k)] if m)
    pe = _shape(v["embeddings.patch_embedding.weight"])
    hidden = pe[0]
    if "embeddings.class_embedding" in v:
        kind, patch = "clip", pe[-1]
    elif len(pe) == 4:
        kind, patch = "siglip", pe[-1]
    else:
        kind, patch = "siglip2", int(round(math.sqrt(pe[1] / 3)))
    root = prefix[: -len("vision_model.")] if prefix.endswith("vision_model.") else prefix
    proj = header.get(root + "visual_projection.weight")
    dtypes = [str(getattr(s, "dtype", None) or (s[0] if isinstance(s, (tuple, list)) else "")) for k, s in v.items() if k.endswith("fc1.weight")]
    known = {prefix + k for k in v} | ({root + "visual_projection.weight"} if proj is not None else set())
    return ImageEncoderInfo(kind=kind, prefix=prefix, layers=layers, hidden=hidden, intermediate=_shape(v["encoder.layers.0.mlp.fc1.weight"])[0],
                            heads=12 if hidden == 768 else 16, patch=patch, positions=_shape(v["embeddings.position_embedding.weight"])[0],
                            projection=_shape(proj)[0] if proj is not None else None, head="head.probe" in v,
                            storage=dtypes[0] if dtypes else "", ignored=sorted(set(header) - known))


def image_encoder_config(info: ImageEncoderInfo) -> Any:
    import transformers

    from graft_core.components.attention import hf_impl

    _cls, config_cls, folder = IMAGE_ENCODERS[info.kind]
    raw = load_config(folder)
    raw = raw.get("vision_config", raw)
    for k in ("architectures", "_name_or_path", "torch_dtype", "transformers_version", "model_type"):
        raw.pop(k, None)
    raw.update(hidden_size=info.hidden, intermediate_size=info.intermediate, num_hidden_layers=info.layers, num_attention_heads=info.heads,
               patch_size=info.patch)
    side = int(round(math.sqrt(info.positions - (1 if info.kind == "clip" else 0))))  # patches per side
    if (int(raw.get("image_size", 0)) // info.patch) != side:  # the release's image size when the grid matches (384 // 14 = 27)
        raw["image_size"] = side * info.patch
    if info.kind == "clip":
        raw.update(projection_dim=info.projection or raw.get("projection_dim", 512))
        if info.hidden == 1024 and info.layers == 24:
            raw["hidden_act"] = "quick_gelu"  # OpenAI ViT-L/14 (the LAION ViT-H/G use gelu)
    elif info.kind == "siglip":
        raw.update(vision_use_head=info.head)
    else:
        raw.pop("image_size", None)
        raw.update(num_patches=info.positions, vision_use_head=info.head)
    config = getattr(transformers, config_cls)(**raw)
    config._attn_implementation = hf_impl()
    return config


class ImageEncoder(nn.Module):
    def __init__(self, model: nn.Module, info: ImageEncoderInfo, dtype: torch.dtype):
        super().__init__()
        self.model = model
        self.info = info
        self.compute_dtype = dtype


def load_image_encoder(path: str | Path, *, device: str | torch.device = "cpu", dtype: torch.dtype | None = None) -> ImageEncoder:
    """Build the CLIP / SigLIP / SigLIP2 vision encoder of `path` (`dtype`: compute dtype, default float32 on the
    CPU and the file's dtype on an accelerator)."""
    import transformers

    from graft_core.components.quant import is_quant_weight, read_quant_state
    from graft_core.loading.meta import LoadError, assign_weights, empty_module
    from graft_core.loading.quant import load_quantized
    from graft_core.loading.state_dict import read_header

    header, _meta = read_header(path)
    info = detect_image_encoder(header)
    config = image_encoder_config(info)
    if info.kind == "clip" and info.projection is None:
        model_cls = "CLIPVisionModel"
    else:
        model_cls = IMAGE_ENCODERS[info.kind][0]
    model = empty_module(lambda: getattr(transformers, model_cls)(config))
    root = info.prefix[: -len("vision_model.")] if info.prefix.endswith("vision_model.") else info.prefix
    expected = set(model.state_dict().keys())
    into = module_prefix(expected)
    state = {}
    for k, t in read_quant_state(path, prefixes=[info.prefix, root + "visual_projection."]).items():
        if k.startswith(info.prefix):
            state[into + k[len(info.prefix):]] = t
        elif k == root + "visual_projection.weight":
            state["visual_projection.weight"] = t
    state.pop(into + "embeddings.position_ids", None)  # a non-persistent buffer in transformers
    missing, unexpected = sorted(expected - set(state)), sorted(set(state) - expected)
    if missing or unexpected:
        raise LoadError(f"{Path(path).name}: {info.kind} vision encoder does not match ({len(missing)} missing {missing[:6]}, "
                        f"{len(unexpected)} unexpected {unexpected[:6]})")
    if dtype is None:
        dtype = torch.float32 if torch.device(device).type == "cpu" else {"F16": torch.float16, "BF16": torch.bfloat16}.get(info.storage, torch.float16)
    if any(is_quant_weight(t) for t in state.values()):
        load_quantized(model, state, device=device, compute_dtype=dtype)
    else:  # plain floats: cast to the compute dtype (the reference runs the whole tower in one dtype)
        assign_weights(model, state, device=device, dtype=dtype)
    model = model.eval().requires_grad_(False)
    return ImageEncoder(model, info, dtype)


def module_prefix(keys: set[str]) -> str:
    """Where the vision transformer sits in a transformers image-encoder module (`vision_model.` for CLIP; SigLIP's
    vision models hold it at the top)."""
    return "vision_model." if any(k.startswith("vision_model.") for k in keys) else ""


def image_encoder_processor(kind: str) -> Any:
    from transformers import AutoImageProcessor

    return AutoImageProcessor.from_pretrained(str(config_dir(IMAGE_ENCODERS[kind][2])), local_files_only=True)


@torch.inference_mode()
def encode_images(encoder: ImageEncoder, images: list[Any], *, hidden_layer: int | None = None, **processor_kwargs: Any) -> dict[str, Any]:
    """Encode pictures (one processor call, one forward). Returns `last_hidden_state` `[N, T, D]`, `pooled` (CLIP: the
    post-norm class token; SigLIP: the attention-pooled head output when present), `image_embeds` (CLIP projection),
    `hidden` (`hidden_states[hidden_layer]` when asked, e.g. -2 for Wan's penultimate CLIP layer) and, for SigLIP2,
    `spatial_shapes` (patch rows and columns per picture; tokens past `rows * cols` are padding)."""
    from graft_core.text.vision.processing import to_pil

    proc = image_encoder_processor(encoder.info.kind)
    pics = [to_pil(i).convert("RGB") for i in images]
    inputs = proc(images=pics, return_tensors="pt", **processor_kwargs)
    device = module_device(encoder.model)
    kwargs = {k: (v.to(device, encoder.compute_dtype) if k == "pixel_values" else v.to(device)) for k, v in inputs.items()}
    out = encoder.model(**kwargs, output_hidden_states=hidden_layer is not None)
    result: dict[str, Any] = {"last_hidden_state": out.last_hidden_state}
    pooled = getattr(out, "pooler_output", None)
    if pooled is not None:
        result["pooled"] = pooled
    if getattr(out, "image_embeds", None) is not None:
        result["image_embeds"] = out.image_embeds
    if hidden_layer is not None:
        result["hidden"] = out.hidden_states[hidden_layer]
    if "spatial_shapes" in inputs:
        result["spatial_shapes"] = inputs["spatial_shapes"]
    return result
