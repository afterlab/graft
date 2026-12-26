"""Unlimited-SVG folders (header and config only) and the model loader.

The release folder (baidu/Unlimited-SVG): one bf16 safetensors file with its index, config.json (architectures
UnlimitedSVGForCausalLM), the tokenizer (tokenizer.json) and the processor's files. The network's sizes come from the tensors' shapes
and the heads from config.json. The copies made for other runtimes are refused with a sentence: GGUF (llama.cpp), MLX and fp8. Its
.py files are never run.
"""

from __future__ import annotations

import functools
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import graft as g
import torch

from graft_core.families.unlimited_svg import encoder as E
from graft_core.families.unlimited_svg.decoder import DecoderConfig, UnlimitedSVG, _Tokens
from graft_core.families.unlimited_svg.processing import IMAGE_TOKEN

ARCH = "unlimited_svg"
TITLE = "Unlimited-SVG"
LOADER = "graft_core.unlimited_svg"
ARCHITECTURE = "UnlimitedSVGForCausalLM"
RELEASE = "baidu/Unlimited-SVG"
MARKERS = ("model.sam_model.blocks.0.attn.rel_pos_h", "model.sam_model.net_3.weight", "model.vision_model.embeddings.class_embedding",
           "model.projector.layers.weight", "model.image_newline", "model.view_seperator", "model.layers.0.self_attn.q_proj.weight",
           "lm_head.weight")
FILES = ("config.json", "tokenizer.json")
_EXPERT = ".mlp.experts."


class NotUnlimitedSVG(ValueError):
    pass


@dataclass(frozen=True)
class FolderInfo:
    folder: Path
    encoder: E.EncoderConfig
    decoder: DecoderConfig
    bos: int
    eos: int
    nbytes: int


def _refuse_copies(folder: Path, header: dict[str, Any], config: dict[str, Any]) -> None:
    get = f"Graft runs the release's bf16 file: download {TITLE} in Graft, or the folder of {RELEASE}"
    if any(folder.glob("*.gguf")):
        raise NotUnlimitedSVG(f"{folder.name} is a GGUF copy of {TITLE} (for llama.cpp). {get}")
    if "quantization" in config or any(k.endswith((".scales", ".biases")) for k in header) or (
            header and not any(k.startswith("model.") for k in header)):
        raise NotUnlimitedSVG(f"{folder.name} is an MLX copy of {TITLE} (for Apple's MLX). {get}")
    kinds = {str(getattr(v, "dtype", "")) for v in header.values()}
    if any(k.startswith("F8") for k in kinds) or any(k.endswith(("weight_scale", "weight_scale_inv", "input_scale")) for k in header):
        raise NotUnlimitedSVG(f"{folder.name} is an fp8 copy of {TITLE}. {get}")
    if kinds - {"BF16", "F16", "F32"}:
        raise NotUnlimitedSVG(f"{folder.name} holds quantised tensors ({', '.join(sorted(kinds - {'BF16', 'F16', 'F32'}))}): not the release "
                              f"of {TITLE}. {get}")


def _encoder(shapes: dict[str, tuple[int, ...]], vision: dict[str, Any], embed: int) -> E.EncoderConfig:
    sam, clip = vision.get("sam_vit_b", {}), vision.get("clip-l-14-224", {})
    blocks = sorted({int(k.split(".")[3]) for k in shapes if k.startswith("model.sam_model.blocks.")})
    tables = {i: shapes[f"model.sam_model.blocks.{i}.attn.rel_pos_h"][0] for i in blocks}
    grid = shapes["model.sam_model.pos_embed"][1]
    windows = {t for t in tables.values() if t != 2 * grid - 1}
    if len(windows) > 1:
        raise NotUnlimitedSVG(f"SAM blocks with relative-position tables of {sorted(windows)} rows: not one window size")
    window = (next(iter(windows)) + 1) // 2 if windows else 0
    clip_layers = {int(k.split(".")[4]) for k in shapes if k.startswith("model.vision_model.transformer.layers.")}
    positions = shapes["model.vision_model.embeddings.position_embedding.weight"][0]
    return E.EncoderConfig(
        sam_width=shapes["model.sam_model.patch_embed.proj.weight"][0], sam_depth=len(blocks), sam_heads=int(sam.get("heads", 12)),
        sam_patch=shapes["model.sam_model.patch_embed.proj.weight"][-1], sam_grid=grid,
        sam_mlp=shapes["model.sam_model.blocks.0.mlp.lin1.weight"][0], window=window,
        global_blocks=tuple(i for i in blocks if tables[i] == 2 * grid - 1), neck=shapes["model.sam_model.neck.0.weight"][0],
        down=(shapes["model.sam_model.net_2.weight"][0], shapes["model.sam_model.net_3.weight"][0]),
        clip_width=shapes["model.vision_model.embeddings.class_embedding"][0], clip_depth=len(clip_layers),
        clip_heads=int(clip.get("heads", 16)), clip_mlp=shapes["model.vision_model.transformer.layers.0.mlp.fc1.weight"][0],
        clip_patch=shapes["model.vision_model.embeddings.patch_embedding.weight"][-1], clip_grid=int(round((positions - 1) ** 0.5)),
        embed=embed)


def _decoder(shapes: dict[str, tuple[int, ...]], cfg: dict[str, Any]) -> DecoderConfig:
    layers = sorted({int(k.split(".")[2]) for k in shapes if k.startswith("model.layers.")})
    vocab, hidden = shapes["model.embed_tokens.weight"]
    heads = int(cfg.get("num_attention_heads", 10))
    kv_heads = int(cfg.get("num_key_value_heads") or heads)
    moe = [i for i in layers if f"model.layers.{i}.mlp.gate.weight" in shapes]
    first = moe[0] if moe else len(layers)
    experts = shapes[f"model.layers.{first}.mlp.gate.weight"][0] if moe else 0
    shared = f"model.layers.{first}.mlp.shared_experts.gate_proj.weight"
    inner = shapes[f"model.layers.{first}.mlp.experts.0.gate_proj.weight"][0] if moe else int(cfg.get("moe_intermediate_size", 896))
    dense = next((shapes[f"model.layers.{i}.mlp.gate_proj.weight"][0] for i in layers if i not in moe), int(cfg.get("intermediate_size", 6848)))
    if cfg.get("use_mla") or cfg.get("kv_lora_rank") or cfg.get("q_lora_rank"):
        raise NotUnlimitedSVG("a DeepSeek-V2 decoder with multi-head latent attention: Unlimited-SVG's has none")
    if cfg.get("topk_method", "greedy") != "greedy" or cfg.get("scoring_func", "softmax") != "softmax":
        raise NotUnlimitedSVG(f"routing {cfg.get('topk_method')} / {cfg.get('scoring_func')}: Unlimited-SVG routes greedily on softmax scores")
    if cfg.get("rope_scaling"):
        raise NotUnlimitedSVG("rope_scaling is set: Unlimited-SVG has plain rotary positions")
    return DecoderConfig(
        vocab=vocab, hidden=hidden, layers=len(layers), heads=heads, kv_heads=kv_heads,
        head_dim=shapes["model.layers.0.self_attn.q_proj.weight"][0] // heads, dense=dense, moe=inner, experts=experts,
        top_k=int(cfg.get("num_experts_per_tok") or 0), shared=shapes[shared][0] // inner if shared in shapes else 0, first_dense=first,
        moe_every=int(cfg.get("moe_layer_freq", 1)), rope_theta=float(cfg.get("rope_theta", 10000.0)), eps=float(cfg.get("rms_norm_eps", 1e-6)),
        scaling=float(cfg.get("routed_scaling_factor", 1.0)), norm_topk=bool(cfg.get("norm_topk_prob", False)))


_BYTES = {"BF16": 2, "F16": 2, "F32": 4}


def inspect(path: str | Path) -> FolderInfo:
    """The folder's network (sizes, special tokens, bytes once loaded in bf16); a sentence for anything that is not the release."""
    from graft_core.loading.state_dict import read_header

    path = Path(path)
    folder = path if path.is_dir() else path.parent
    if path.suffix == ".gguf":
        raise NotUnlimitedSVG(f"{path.name} is a GGUF copy of {TITLE} (for llama.cpp). Graft runs the release's bf16 file: download "
                              f"{TITLE} in Graft, or the folder of {RELEASE}")
    config_file = folder / "config.json"
    config = json.loads(config_file.read_text(encoding="utf-8")) if config_file.is_file() else {}
    header = {} if any(folder.glob("*.gguf")) or not any(folder.glob("*.safetensors")) else read_header(folder)[0]
    _refuse_copies(folder, header, config)
    if not header:
        raise NotUnlimitedSVG(f"{folder.name} has no safetensors weights: pick the folder of {RELEASE}")
    if ARCHITECTURE not in config.get("architectures", []):
        what = "DeepSeek-OCR" if "DeepseekOCRForCausalLM" in config.get("architectures", []) else "not Unlimited-SVG"
        raise NotUnlimitedSVG(f"{folder.name}: its config.json says {what} (architectures {config.get('architectures')}); this loader takes "
                              f"the folder of {RELEASE}")
    missing = [m for m in MARKERS if m not in header]
    if missing:
        raise NotUnlimitedSVG(f"{folder.name} is not the {TITLE} release: {missing[0]} is missing")
    lacking = [f for f in FILES if not (folder / f).is_file()]
    if lacking:
        raise NotUnlimitedSVG(f"{folder.name}: {', '.join(lacking)} missing; the release's folder has them beside the weights")
    shapes = {k: tuple(int(s) for s in v.shape) for k, v in header.items()}
    language = {**config, **config.get("language_config", {})}
    dec = _decoder(shapes, language)
    enc = _encoder(shapes, config.get("vision_config", {}).get("width", {}), dec.hidden)
    nbytes = sum(2 * int(torch.Size(v.shape).numel()) for v in header.values())
    return FolderInfo(folder, enc, dec, int(language.get("bos_token_id", 0)), int(language.get("eos_token_id", 1)), nbytes)


@functools.lru_cache(maxsize=4)
def tokenizer(folder: str) -> _Tokens:
    from tokenizers import Tokenizer

    tok = _Tokens(Tokenizer.from_file(str(Path(folder) / "tokenizer.json")))
    if tok.token_id(IMAGE_TOKEN) is None:
        raise NotUnlimitedSVG(f"{Path(folder).name}: the tokenizer has no {IMAGE_TOKEN} token: not the {TITLE} tokenizer")
    return tok


def state(info: FolderInfo, dtype: torch.dtype) -> dict[str, torch.Tensor]:
    """The folder's tensors in `dtype`, the experts of every layer stacked (`experts.N.gate_proj.weight` -> `experts.gate_proj`)."""
    from safetensors import safe_open

    from graft_core.loading.state_dict import shards

    out: dict[str, torch.Tensor] = {}
    experts: dict[tuple[str, str], dict[int, torch.Tensor]] = {}
    for shard in shards(info.folder):
        with safe_open(str(shard), framework="pt", device="cpu") as f:
            for key in f.keys():
                value = f.get_tensor(key)
                value = value.to(dtype) if value.is_floating_point() else value
                if _EXPERT in key:
                    base, rest = key.split(_EXPERT)
                    n, proj, _ = rest.split(".")
                    experts.setdefault((base, proj), {})[int(n)] = value
                else:
                    out[key] = value
    for (base, proj), parts in experts.items():
        if sorted(parts) != list(range(len(parts))):
            raise NotUnlimitedSVG(f"{base}: experts {sorted(set(range(max(parts) + 1)) - set(parts))[:3]} are missing")
        out[f"{base}.mlp.experts.{proj}"] = torch.stack([parts.pop(i) for i in range(len(parts))])
    return out


def assemble(info: FolderInfo, tensors: dict[str, torch.Tensor], dtype: torch.dtype) -> UnlimitedSVG:
    """The network of `info` with `tensors` (the names `state` gives) assigned; refused when they do not fit."""
    from graft_core.loading.meta import empty_module

    tok = tokenizer(str(info.folder)) if (info.folder / "tokenizer.json").is_file() else None
    model = empty_module(lambda: UnlimitedSVG(info.encoder, info.decoder, tokenizer=tok, bos=info.bos, eos=info.eos,
                                              image_token=None if tok is None else tok.token_id(IMAGE_TOKEN), dtype=dtype))
    expected = model.state_dict()
    missing = sorted(set(expected) - set(tensors))
    extra = sorted(set(tensors) - set(expected))
    wrong = [k for k in expected if k in tensors and tuple(expected[k].shape) != tuple(tensors[k].shape)]
    if missing or extra or wrong:
        raise NotUnlimitedSVG(f"not an {TITLE} file this config fits: {len(missing)} missing ({missing[:3]}), {len(extra)} unexpected "
                              f"({extra[:3]}), {len(wrong)} of the wrong shape ({wrong[:3]})")
    model.load_state_dict(tensors, strict=True, assign=True)
    return model.eval().requires_grad_(False)


def build(path: str | Path, dtype: torch.dtype = torch.bfloat16) -> UnlimitedSVG:
    info = inspect(path)
    return assemble(info, state(info, dtype), dtype)


@g.model_loader(LOADER)
def load_network(descriptor: dict[str, Any]) -> UnlimitedSVG:
    from graft_core.family.descriptor import compute_dtype

    try:
        return build(descriptor["path"], compute_dtype(str(descriptor.get("compute_dtype", "auto"))))
    except NotUnlimitedSVG as err:
        raise g.ModelLoadError(str(err)) from err
