"""Harness file of RelayVSR for `python -m graft_core_dev.check_family relayvsr` (the toy family is the reference).

Tiny random checkpoints in the repackaged layouts: an x4 and an x2 reference model (original Wan names, the release's
config in the metadata with a small spatial window so the local-attention bands run on tiny grids), an int8 ConvRot copy
of the x4 one (comfy_quant layers, no metadata: the default window), the release-named (diffusers) copy of the x4 one,
and the two decoders. The chains upscale a 10-frame 20 x 28 clip (padded to the token grid and cropped back) through each
pair, with a short window so the clip spans several reference windows. `dry` dry-loads the captured headers
(`$GRAFT_SCRATCH_DIR/headers/relayvsr/`: the repackaged x4 / x2 int8 files and decoders, the release's x4 and x2 files).
"""

from __future__ import annotations

import json
from pathlib import Path

NAME = "relayvsr"
PLUGIN = "python/plugins/graft-restore"
EXAMPLES: list[str] = []  # the examples need graft.media (video load / save): validate them with graft-media in GRAFT_PLUGIN_DIRS
MODEL_FOLDER = "diffusion_models"
DRY = ("wan_x4", "wan_x2", "wan_int8", "wan_release", "flash_x4", "flash_x2")
H, W, F = 20, 28, 10
SHAPES = {"x4": {"up.video": (F, 4 * H, 4 * W, 3)}, "x4_seed2": {"up.video": (F, 4 * H, 4 * W, 3)},
          "x4_int8": {"up.video": (F, 4 * H, 4 * W, 3)}, "x4_release": {"up.video": (F, 4 * H, 4 * W, 3)},
          "x4_one_window": {"up.video": (F, 4 * H, 4 * W, 3)}, "x4_scale3": {"up.video": (F, 3 * H, 3 * W, 3)},
          "x2": {"up.video": (F, 2 * H, 2 * W, 3)}}
EQUAL = [("x4", "up.video", "x4_release", "up.video")]  # the same weights under the release's names
DIFFERENT = [("x4", "up.video", "x4_seed2", "up.video"), ("x4", "up.video", "x4_one_window", "up.video")]
SPARSE = {"wan_x4": {"kind": "diffusion_model", "arch": "wan22.relayvsr"}, "flash_x4": {"kind": "vae", "arch": "relayvsr_decoder"}}


def _wan_cfg(scale: int):
    from graft_restore.relayvsr.config import WanConfig

    return WanConfig(dim=256, heads=8, layers=2, ffn=512, text_dim=64, lq_in=768 if scale == 4 else 192, lq_hidden1=32, lq_hidden2=64,
                     window=(2, 3), scale=scale)


def _flash_cfg(scale: int):
    from graft_restore.relayvsr.config import FlashConfig

    return FlashConfig(dim=128, depth=2, heads=2, kv_heads=1, hidden=128, encoder=(8, 16, 16), head_dim_out=64, video_window=(4, 4),
                       start_window=(4, 4), end_window=(4, 4), condition_window=(6, 6), scale=scale)


def _random(module, gen, scale: float = 0.08) -> dict:
    import torch

    out = {}
    for k, v in module.state_dict().items():
        r = torch.randn(v.shape, generator=gen) * scale
        if (k.endswith(".weight") and v.ndim == 1) or "norm" in k:  # norm scales around 1
            r = 1 + r
        out[k] = r
    return out


def _wan_meta(cfg) -> dict[str, str]:
    config = {"num_attention_heads": cfg.heads, "spatial_window_size": list(cfg.window), "temporal_context_frames": cfg.context,
              "temporal_rope": {"policy": "fixed_end", "training_frames": cfg.training_frames}}
    if cfg.scale == 2:
        return {"format": "relayvsr-wan-x2-v1", "config": json.dumps({**config, "upscale_factor": 2})}
    return {"format": "refvsr-wan-v1", "config": json.dumps(config)}


def _flash_meta(cfg) -> dict[str, str]:
    spatial = {"type": "query_centered", "video_window_size": list(cfg.video_window), "start_condition_window_size": list(cfg.start_window),
               "end_condition_window_size": list(cfg.end_window), "condition_self_window_size": list(cfg.condition_window)}
    config = {"variant": "S", "condition_mode": "endpoints", "upscale_factor": cfg.scale, "window_size": cfg.history,
              "temporal_rope_policy": "current_relative", "spatial_attention": spatial}
    return {"format": "relayvsr-flash-x2-v1" if cfg.scale == 2 else "refvsr-flash-v1", "config": json.dumps(config)}


def _release_names(sd: dict) -> dict:
    """The original-named state under the release's diffusers names (the inverse of config.original_name)."""
    import re

    rules = [(r"^blocks\.(\d+)\.self_attn\.o\.", r"blocks.\1.attn1.to_out.0."), (r"^blocks\.(\d+)\.cross_attn\.o\.", r"blocks.\1.attn2.to_out.0."),
             (r"^blocks\.(\d+)\.self_attn\.([qkv])\.", r"blocks.\1.attn1.to_\2."), (r"^blocks\.(\d+)\.cross_attn\.([qkv])\.", r"blocks.\1.attn2.to_\2."),
             (r"^blocks\.(\d+)\.self_attn\.norm_", r"blocks.\1.attn1.norm_"), (r"^blocks\.(\d+)\.cross_attn\.norm_", r"blocks.\1.attn2.norm_"),
             (r"^blocks\.(\d+)\.norm3\.", r"blocks.\1.norm2."), (r"^blocks\.(\d+)\.ffn\.0\.", r"blocks.\1.ffn.net.0.proj."),
             (r"^blocks\.(\d+)\.ffn\.2\.", r"blocks.\1.ffn.net.2."), (r"^blocks\.(\d+)\.modulation$", r"blocks.\1.scale_shift_table"),
             (r"^text_embedding\.0\.", "condition_embedder.text_embedder.linear_1."), (r"^text_embedding\.2\.", "condition_embedder.text_embedder.linear_2."),
             (r"^time_embedding\.0\.", "condition_embedder.time_embedder.linear_1."), (r"^time_embedding\.2\.", "condition_embedder.time_embedder.linear_2."),
             (r"^time_projection\.1\.", "condition_embedder.time_proj."), (r"^head\.head\.", "proj_out."), (r"^head\.modulation$", "scale_shift_table"),
             (r"^lq_proj_in\.linear\.", "lq_proj.out_proj."), (r"^lq_proj_in\.", "lq_proj."), (r"^positive_conditioning$", "prompt_embeds")]
    out = {}
    for k, v in sd.items():
        for a, b in rules:
            new, n = re.subn(a, b, k)
            if n:
                k = new
                break
        if k.startswith("lq_proj.norm"):
            v = v.view(-1, 1, 1)
        if k == "prompt_embeds":
            v = v[None]
        out[k] = v
    return out


def write(root: Path, seed: int, repo: Path) -> dict[str, Path]:
    import torch

    from graft_core_dev.tiny import writers
    from graft_restore.relayvsr.flash import RelayFlash
    from graft_restore.relayvsr.wan import RelayWan

    root.mkdir(parents=True, exist_ok=True)
    gen = torch.Generator().manual_seed(seed)
    files = {}
    for scale in (4, 2):
        cfg = _wan_cfg(scale)
        sd = _random(RelayWan(cfg), gen)
        sd["positive_conditioning"] = torch.randn(7, cfg.text_dim, generator=gen)
        files[f"wan_x{scale}"] = writers.write_safetensors(root / f"relayvsr_x{scale}_tiny_bf16.safetensors", sd, dtype=torch.bfloat16,
                                                          metadata=_wan_meta(cfg))
        if scale == 4:
            layers = [k[:-len(".weight")] for k in sd if k.startswith("blocks.") and k.endswith(".weight") and sd[k].ndim == 2]
            files["wan_int8"] = writers.write_quantized(root / "relayvsr_x4_tiny_int8_convrot.safetensors", sd, "int8", layers=layers, convrot=256)
            files["wan_release"] = writers.write_safetensors(root / "relayvsr_x4_tiny_release_bf16.safetensors", _release_names(sd),
                                                             dtype=torch.bfloat16, metadata=_wan_meta(cfg))
        fcfg = _flash_cfg(scale)
        files[f"flash_x{scale}"] = writers.write_safetensors(root / f"relayvsr_flash_x{scale}_tiny_fp32.safetensors", _random(RelayFlash(fcfg), gen, 0.05),
                                                            dtype=torch.float32, metadata=_flash_meta(fcfg))
    return files


def _video():
    import graft as g
    import torch
    from graft_worker import _protocol as p

    t = torch.linspace(0, 1, F)[:, None, None]
    yy, xx = torch.meshgrid(torch.linspace(0, 1, H), torch.linspace(0, 1, W), indexing="ij")
    frames = torch.stack([(xx[None] + 0.3 * t) % 1, yy[None].expand(F, -1, -1), ((xx * yy)[None] * (0.6 + 0.4 * t))], dim=-1)
    return p.ValueDesc(ty="Video", repr=p.ValueReprInline(value=g.VideoValue(frames=frames.clamp(0, 1).contiguous(), fps=12.0)))


def _file(path: Path, kind: str, arch: str) -> dict:
    return {"path": str(path), "name": path.name, "kind": kind, "arch": arch}


def chains(files: dict[str, Path]) -> dict[str, list[dict]]:
    video = _video()

    def up(wan: str, flash: str, seed: int = 3, window: int = 4, **extra) -> list[dict]:
        return [{"id": "wan", "node": "LoadRelayVSRModel", "inputs": {"file": _file(files[wan], "diffusion_model", "wan22.relayvsr"), "dtype": "auto"}},
                {"id": "flash", "node": "LoadRelayVSRDecoder", "inputs": {"file": _file(files[flash], "vae", "relayvsr_decoder"), "dtype": "auto"}},
                {"id": "up", "node": "RelayVSRUpscaleVideo", "inputs": {"model": {"$from": "wan.model"}, "decoder": {"$from": "flash.decoder"},
                                                                        "video": video, "window": window, "seed": seed, **extra}}]

    return {
        "loaders": up("wan_x4", "flash_x4")[:2] + [{**up("wan_int8", "flash_x2")[0], "id": "wan_int8"}, {**up("wan_x2", "flash_x2")[1], "id": "flash_x2"}],
        "x4": up("wan_x4", "flash_x4"),
        "x4_seed2": up("wan_x4", "flash_x4", seed=4),
        "x4_int8": up("wan_int8", "flash_x4"),
        "x4_release": up("wan_release", "flash_x4"),
        "x4_one_window": up("wan_x4", "flash_x4", window=16),
        "x4_scale3": up("wan_x4", "flash_x4", scale=3.0),
        "x2": up("wan_x2", "flash_x2"),
    }


def dry(header: dict):
    """The reference model or the decoder on meta, sized from the header (the prompt embedding is not a weight)."""
    from graft_core_dev.tiny.dry import DryReport, dry_load
    from graft_restore.relayvsr import config as C

    if C.is_flash(header):
        from graft_restore.relayvsr.flash import RelayFlash

        return dry_load(header, lambda s: RelayFlash(C.flash_config(header)))
    if not C.is_wan(header):
        return DryReport(error="not a RelayVSR reference model or decoder")
    from graft_restore.relayvsr.wan import RelayWan

    def convert(shapes: dict) -> dict:
        out = {}
        for k, v in shapes.items():
            name = C.original_name(k)
            if name == C.PROMPT:
                continue
            out[name] = (v[0],) if name.startswith("lq_proj_in.norm") and len(v) == 3 else v
        return out

    return dry_load(header, lambda s: RelayWan(C.wan_config(header)), convert)
