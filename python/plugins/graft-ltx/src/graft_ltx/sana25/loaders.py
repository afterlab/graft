"""SANA-Video 2.5 files and the network call: what a transformer file holds (header only), the model loader, the VAE entries
in SANA's latent spaces and the adapter the Sampler calls.

Files: the release's single files (NVIDIA's base and few-step, bf16) and their ComfyUI repacks (comfy_quant int8, fp8 and the
other formats Graft's quant interface reads), as stored: the tensors under their bare names (`video.*`, `audio.*`). Any other
layout is refused with a sentence. The few-step file is told by its tensors (the time-gap embedders); its metadata and its
name are checked against them.
"""

from __future__ import annotations

import logging
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import graft as g
import torch
from torch import nn

from graft_core.toolkit.family import find_family, register_vae, vae_for
from graft_core.toolkit.sampling import compute_dtype
from graft_core.toolkit.weights import FILE_DTYPES

from graft_ltx.sana25 import family as F
from graft_ltx.sana25.network import NetConfig, SanaVideo25, config_from
from graft_ltx.vae import model as ltx_vae

LOG = logging.getLogger("graft.ltx.sana25")
LOADER = "graft_ltx.sana_video25_transformer"
MARKERS = ("video.x_embedder.proj.weight", "audio.x_embedder.weight", "video.attn_res.final_proj.weight")
FEWSTEP_KEY = "video.delta_embedder.mlp.0.weight"
_STORAGE = {"auto": None, "bf16": torch.bfloat16, "fp8_e4m3fn": torch.float8_e4m3fn}
_SHORT = {"bfloat16": "bf16", "float16": "fp16", "float32": "fp32", "int8": "int8"}


def _label(top: str) -> str:
    """The storage of most of a file's tensors as Graft names it (bf16, fp8_e4m3fn, int8, ...)."""
    name = {**FILE_DTYPES, "I8": "int8"}.get(top, top.lower())
    return _SHORT.get(name, name.replace("float8", "fp8"))


class NotSanaVideo25(ValueError):
    pass


@dataclass(frozen=True)
class FileInfo:
    variant: str  # fewstep | base (by the tensors)
    storage: str  # the block linears' format: bf16, int8, fp8_e4m3fn, ...
    quant: str | None  # comfy_quant | scaled | None
    config: NetConfig
    told: str  # what else says the variant: "metadata", "file name" or ""
    disagrees: str  # a sentence when the metadata or the name says the other variant


def _said(meta: dict[str, Any], name: str) -> tuple[str | None, str]:
    """The variant the metadata says (Yebisu's repacks name their base checkpoint), else the file name, else None."""
    text = " ".join(str(meta.get(k, "")) for k in ("variant", "base_checkpoint", "base_model")).lower()
    if "fewstep" in text or "few_step" in text:
        return "fewstep", "metadata"
    if text.strip() and ".safetensors" in text:
        return "base", "metadata"
    key = name.lower().replace("-", "_")
    if any(w in key for w in F.FEWSTEP_WORDS):
        return "fewstep", "file name"
    return None, ""


def detect(header: dict[str, Any], meta: dict[str, Any], name: str = "") -> FileInfo:
    if not all(m in header for m in MARKERS):
        for prefix in ("model.diffusion_model.", "diffusion_model.", "transformer.", "model."):
            if all(prefix + m in header for m in MARKERS):
                raise NotSanaVideo25(f"a SANA-Video 2.5 transformer under {prefix!r}: this loader reads the release's layout (bare "
                                     "video.* and audio.* names), as NVIDIA and the ComfyUI repacks store it")
        if any(k.startswith(("transformer_blocks.", "blocks.0.")) for k in header):
            raise NotSanaVideo25("not the single-file SANA-Video 2.5 layout (no video.x_embedder / audio.x_embedder): a diffusers or "
                                 "SANA-Video 2.0 file? Load the release's single file")
        raise NotSanaVideo25("not a SANA-Video 2.5 transformer (no video.x_embedder, audio.x_embedder and video.attn_res)")
    shapes = {k: tuple(v.shape) for k, v in header.items() if not k.endswith((".weight_scale", ".comfy_quant", ".input_scale"))}
    try:
        cfg = config_from(shapes)
    except (KeyError, ValueError, IndexError) as err:
        raise NotSanaVideo25(f"a SANA-Video 2.5 file without the sizes of its towers ({err})") from err
    kinds = Counter(str(v.dtype) for k, v in header.items() if k.startswith("video.blocks.") and k.endswith(".weight") and len(v.shape) == 2)
    top = kinds.most_common(1)[0][0] if kinds else "BF16"
    quant = "comfy_quant" if any(k.endswith(".comfy_quant") for k in header) else "scaled" if any(k.endswith(".weight_scale") for k in header) else None
    variant = "fewstep" if FEWSTEP_KEY in header else "base"
    said, told = _said(meta, name)
    disagrees = ""
    if said is not None and said != variant:
        disagrees = (f"its {told} says {said}, its tensors are the {variant} model's "
                     f"({'with' if variant == 'fewstep' else 'without'} the time-gap embedders): loaded as {variant}")
    return FileInfo(variant, _label(top), quant, cfg, told if said == variant else "", disagrees)


def inspect(path: str | Path) -> FileInfo:
    from graft_core.toolkit.weights import read_header

    header, meta = read_header(path)
    return detect(header, meta, Path(path).name)


def build(path: str, *, storage: str = "auto", compute: torch.dtype = torch.bfloat16, device: str = "cpu") -> nn.Module:
    from graft_core.toolkit.weights import empty_module, load_quantized, read_quant_state

    info = inspect(path)
    model = empty_module(lambda: SanaVideo25(info.config))
    state = read_quant_state(path)
    load_quantized(model, state, device=device, compute_dtype=compute, storage=_STORAGE[storage])
    return model.eval().requires_grad_(False)


@g.model_loader(LOADER)
def load_transformer(descriptor: dict[str, Any]) -> nn.Module:
    return build(descriptor["path"], storage=descriptor.get("weight_dtype", "auto"))


# --- VAEs ------------------------------------------------------------------------------------------------------------------


def _decode_video(module: Any, samples: torch.Tensor, **kw: Any) -> torch.Tensor:
    """The LTX-2.5 decode, without the last frame of a clip: 8n+1 frames hold n seconds x 24 and the frame that closes the last
    second (the release drops it; its sound is n seconds long)."""
    out = ltx_vae.decode(module, samples, **kw)
    return out[:, :, :-1] if out.ndim == 5 and out.shape[2] > 1 else out


register_vae(F.VIDEO_VAE_ID, detect=lambda shapes: None, load=ltx_vae.LOADER, encode=ltx_vae.encode, decode=_decode_video,
             layout=lambda arch: F.VIDEO, workspace=ltx_vae.workspace, reads=ltx_vae.VAE_ID)

H3_AUDIO = "h3_audio"  # the MiniMax H3 audio VAE of the core pack
find_family("h3")  # registers the core families, the H3 audio VAE with them
_h3 = vae_for({"vae": H3_AUDIO})
register_vae(F.AUDIO_VAE_ID, detect=lambda shapes: None, load=_h3.load, encode=_h3.encode, decode=_h3.decode, layout=lambda arch: F.AUDIO,
             reads=H3_AUDIO)


# --- the network call ------------------------------------------------------------------------------------------------------


def _sigmas(t: Any, b: int, device: torch.device) -> torch.Tensor:
    t = torch.as_tensor(t, dtype=torch.float32).reshape(-1)
    return (t.expand(b) if t.numel() == 1 else t[:b]).to(device)


class SanaAdapter:
    """One call per conditioning entry: the video part `[B, 128, T, h, w]` and the audio part `[B, 64, L]` (as tokens `[B, L, 64]`), both
    parts' sigmas, the entry's text features (every token valid); the few-step model is asked for the clean latents (target sigma 0).
    Both predictions are Graft's flow velocity as they are."""

    reads = ()

    def __init__(self, module: nn.Module, device: torch.device, descriptor: dict[str, Any]):
        self.module, self.device = module, device
        self.dtype = compute_dtype("flow", module, descriptor)
        module.compute_dtype = self.dtype

    def __call__(self, x_in: Any, t: Any, entries: list[Any], extra: dict[str, Any] | None = None) -> dict[str, torch.Tensor]:
        video, audio = x_in["video"], x_in["audio"]
        nb = video.shape[0]
        b = nb // len(entries)
        dev = self.device
        sv, sa = _sigmas(t["video"], b, dev), _sigmas(t["audio"], b, dev)
        fps = torch.full((b,), float(F.FPS), device=dev)
        targets = {"target_video_sigma": torch.zeros(b, device=dev), "target_audio_sigma": torch.zeros(b, device=dev)} if self.module.fewstep else {}
        outs_v, outs_a = [], []
        for i, entry in enumerate(entries):
            text = entry.cross_attn
            if text.shape[-1] != self.module.config.text_channels:
                raise g.UserError(f"the prompt has {text.shape[-1]} features a token, this SANA-Video 2.5 model reads "
                                  f"{self.module.config.text_channels}: encode it with SANA's Qwen3-VL-4B-Instruct and Text encode (SANA-Video 2.5)")
            text = (text.expand(b, *text.shape[1:]) if text.shape[0] == 1 else text[:b]).to(dev, self.dtype)
            mask = torch.ones(text.shape[:2], dtype=torch.bool, device=dev)
            v = video[i * b:(i + 1) * b].to(dev, self.dtype)
            a = audio[i * b:(i + 1) * b].to(dev, self.dtype).transpose(1, 2)
            pv, pa = self.module(v, a, sv, sa, text, mask, fps, **targets)
            outs_v.append(pv)
            outs_a.append(pa.transpose(1, 2))
        return {"video": torch.cat(outs_v).float(), "audio": torch.cat(outs_a).float()}
