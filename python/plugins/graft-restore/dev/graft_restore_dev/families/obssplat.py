"""Harness file of ObsSplat for `python -m graft_core_dev.check_family obssplat`.

A tiny random file in the release's layout (format obssplat v1, the configuration in the metadata, fp32 tensors; the encoder keeps the
release's fixed RVRT-128 and RAFT-large sizes, the heads, fusion and decoder are small) and a LoRA adapter of the release's format. The
chains upscale a 6-frame 20 x 28 clip with a hard cut after the third frame: x4, x8 with time x2 (the cut held), x2, in tiles, a region at x8,
with the adapter and with a known exposure. `dry` dry-loads the captured header of the real file (`$GRAFT_SCRATCH_DIR/headers/obssplat/`).
"""

from __future__ import annotations

import json
from pathlib import Path

NAME = "obssplat"
PLUGIN = "python/plugins/graft-restore"
EXAMPLES: list[str] = []  # the examples need graft.media (video load / save): validate them with graft-media in GRAFT_PLUGIN_DIRS
MODEL_FOLDER = "diffusion_models"
DRY = ("model",)
NO_REGIONAL = True  # the regional-prompt check masks a picture prompt; this family has no prompt
H, W, F = 20, 28, 6
CONFIG = {"feat_ch": 16, "motion_width": 16, "motion_depth": 3, "num_knots": 6, "vis_knots": 4, "payload_ch": 4, "fusion_embed": 8,
          "decoder_width": 16, "decoder_blocks": 2, "raft_iters": 2}
SHAPES = {"x4": {"up.video": (F, 4 * H, 4 * W, 3)}, "x8_time2": {"up.video": ((F - 1) * 2 + 1, 8 * H, 8 * W, 3)},
          "x2": {"up.video": (F, 2 * H, 2 * W, 3)}, "tiled": {"up.video": (F, 4 * H, 4 * W, 3)},
          "region": {"up.video": (F, 8 * 10, 8 * 14, 3)}, "lora": {"up.video": (F, 4 * H, 4 * W, 3)},
          "exposure": {"up.video": (F, 4 * H, 4 * W, 3)}}
# LoRA strength 0 = no LoRA; tiles of 16 px whose 16 px of context cover the whole frame give the untiled frames once blended
EQUAL = [("x4", "up.video", "lora_off", "up.video"), ("x4", "up.video", "tiled", "up.video")]
DIFFERENT = [("x4", "up.video", "lora", "up.video"), ("x4", "up.video", "exposure", "up.video")]
SPARSE = {"model": {"kind": "diffusion_model", "arch": "obssplat"}, "lora": {"kind": "lora", "arch": "obssplat"}}


def write(root: Path, seed: int, repo: Path) -> dict[str, Path]:
    import torch

    from graft_core_dev.tiny import writers
    from graft_restore.obssplat.network import ObsSplat, ObsSplatConfig

    root.mkdir(parents=True, exist_ok=True)
    gen = torch.Generator().manual_seed(seed)
    cfg = ObsSplatConfig(**CONFIG)
    model = ObsSplat(cfg)
    sd = {}
    for k, v in model.state_dict().items():
        if not v.dtype.is_floating_point:
            sd[k] = v
            continue
        r = torch.randn(v.shape, generator=gen) * (0.8 / max(1, v[0].numel()) ** 0.5 if v.ndim > 1 else 0.05)
        sd[k] = (1 + r) if ("norm" in k and k.endswith("weight")) or k.endswith("running_var") else r
    sd = {k: (v.abs() if k.endswith("running_var") else v) for k, v in sd.items()}
    meta = {"format": "obssplat", "format_version": "1", "model_config": json.dumps(cfg.to_dict()), "name": "ObsSplat", "version": "tiny"}
    files = {"model": writers.write_safetensors(root / "obssplat-tiny.safetensors", sd, dtype=torch.float32, metadata=meta)}
    conv = sd["decoder.inp.weight"]
    adapter = {"decoder.inp.lora_A": torch.randn(4, conv.shape[1], 1, 1, generator=gen) * 0.1,
               "decoder.inp.lora_B": torch.randn(conv.shape[0], 4, 1, 1, generator=gen) * 0.1}
    lora_meta = {"format": "obssplat_lora", "format_version": "1", "lora_config": json.dumps({"rank": 4, "alpha": 4.0, "targets": ["default"]}),
                 "base_model_config": json.dumps(cfg.to_dict())}
    files["lora"] = writers.write_safetensors(root / "obssplat-tiny.lora.safetensors", adapter, dtype=torch.float32, metadata=lora_meta)
    return files


def _video():
    import graft as g
    import torch
    from graft_worker import _protocol as p

    t = torch.arange(F, dtype=torch.float32)[:, None, None]
    yy, xx = torch.meshgrid(torch.linspace(0, 1, H), torch.linspace(0, 1, W), indexing="ij")
    frames = torch.stack([(xx[None] + 0.05 * t) % 1, yy[None].expand(F, -1, -1), (xx * yy)[None].expand(F, -1, -1)], dim=-1)
    frames[3:] = 0.25 * frames[3:].flip(2)  # a hard cut: a darker, mirrored second shot
    return p.ValueDesc(ty="Video", repr=p.ValueReprInline(value=g.VideoValue(frames=frames.clamp(0, 1).contiguous(), fps=12.0, fps_num=12,
                                                                            fps_den=1)))


def _file(path: Path, kind: str) -> dict:
    return {"path": str(path), "name": path.name, "kind": kind, "arch": "obssplat"}


def chains(files: dict[str, Path]) -> dict[str, list[dict]]:
    video = _video()

    def up(**inputs) -> list[dict]:
        base = {"model": {"$from": "load.model"}, "video": video, "scale": 4, "time": 1, "scene_cuts": "auto", "tile": 0}
        return [{"id": "load", "node": "LoadObsSplatModel", "inputs": {"file": _file(files["model"], "diffusion_model")}},
                {"id": "up", "node": "ObsSplatUpscaleVideo", "inputs": {**base, **inputs}}]

    lora = _file(files["lora"], "lora")
    return {"loaders": up()[:1], "x4": up(), "x8_time2": up(scale=8, time=2), "x2": up(scale=2), "tiled": up(tile=16),
            "region": up(scale=8, roi="0.25, 0.25, 0.75, 0.75"), "lora": up(lora=lora, lora_strength=1.0),
            "lora_off": up(lora=lora, lora_strength=0.0), "exposure": up(exposure=0.5)}


def dry(header: dict):
    """The network on meta, its sizes from the header's shapes."""
    from graft_core_dev.tiny.dry import DryReport, dry_load
    from graft_restore.obssplat.loaders import config_from_shapes
    from graft_restore.obssplat.network import ObsSplat

    if "decoder.inp.weight" not in header or "flow.raft.feature_encoder.convnormrelu.0.weight" not in header:
        return DryReport(error="not an ObsSplat model")
    cfg = config_from_shapes({k: tuple(v.shape) for k, v in header.items()})
    return dry_load(header, lambda s: ObsSplat(cfg))
