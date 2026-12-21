"""Harness file of Kandinsky 6.0 VSR for python -m graft_core_dev.check_family kandinsky_vsr.

Tiny random folders in the published layouts: the bundle (model_index.json, scheduler/scheduler_config.json, transformer/ and
latent_upscaler/ with their config.json and safetensors, the upscaler bank with the x2 model's unused backbone as the
release ships it) and the KVAE folder (vae/ of the GGUF repository). The chains upscale a 9-frame 48 x 80 clip (padded to
one tile and cut back) x2, x2.25 and x4, with another seed, and in two windows of 5 frames. Both models are folders: the
chains prove their files, so there is nothing to dry-load.
"""

from __future__ import annotations

import json
from pathlib import Path

NAME = "kandinsky_vsr"
PLUGIN = "python/plugins/graft-restore"
EXAMPLES: list[str] = []  # the examples need graft.media (video load / save): validate them with graft-media in GRAFT_PLUGIN_DIRS
MODEL_FOLDER = "diffusion_models"
DRY: tuple[str, ...] = ()
H, W, F = 48, 80, 9
SHAPES = {"x2": {"up.video": (F, 2 * H, 2 * W, 3)}, "x2_seed2": {"up.video": (F, 2 * H, 2 * W, 3)},
          "x4": {"up.video": (F, 4 * H, 4 * W, 3)}, "x2.25": {"up.video": (F, 108, 180, 3)},
          "windows": {"up.video": (F, 2 * H, 2 * W, 3)}}
DIFFERENT = [("x2", "up.video", "x2_seed2", "up.video")]
SPARSE: dict = {}


def _configs():
    from graft_restore.kandinsky_vsr import config as C

    dit = C.DiTConfig(in_dim=4, out_dim=8, time_dim=16, dim=32, ff=48, blocks=2, axes_dims=(4, 6, 6), window=(3, 3, 3))
    up = C.UpscalerConfig(scales=(2, 4), in_ch=4, widths=(16, 8, 8), pre=2, mid=1, post=1, adapter=1)
    kv = C.KVAEConfig(latent=4, enc=(4, 8, 8, 8, 8), dec=(4, 8, 8, 8, 16), layers=1)
    return dit, up, kv


def _random(module, gen, scale: float) -> dict:
    import torch

    out = {}
    for k, v in module.state_dict().items():
        r = torch.randn(v.shape, generator=gen) * scale
        out[k] = 1 + r if k.endswith(("gamma", "norm.weight")) else r
    return out


def _json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def write(root: Path, seed: int, repo: Path) -> dict[str, Path]:
    import torch

    from graft_core_dev.tiny import writers
    from graft_restore.kandinsky_vsr.dit import SRTransformer
    from graft_restore.kandinsky_vsr.kvae import KVAE
    from graft_restore.kandinsky_vsr.upscaler import X4, X2Branch

    dit, up, kv = _configs()
    gen = torch.Generator().manual_seed(seed)
    bundle, vae = root / "tiny-kandinsky-vsr-2.0", root / "tiny-kandinsky-vsr-2.0-vae"
    _json(bundle / "model_index.json", {"_class_name": "Kandinsky6SRPipeline"})
    _json(bundle / "scheduler" / "scheduler_config.json", {"_class_name": "PiflowScheduler", "nfe": 2, "n_grid": dit.n_grid, "shift": 5.0,
                                                           "final_step_size_scale": 0.5, "num_policy_substeps": 128, "eps": 1e-6})
    _json(bundle / "transformer" / "config.json", {"axes_dims": list(dit.axes_dims), "patch_size": [1, 1, 1], "in_visual_dim": dit.in_dim,
                                                   "attention_params": {"512": {"P": 0.8, "wT": 3, "wH": 3, "wW": 3, "type": "nabla"}},
                                                   "sr_params": {"lq_noise_scale": 0.7, "scale_factor": {"512": [1.0, 2.0, 2.0]}}})
    writers.write_safetensors(bundle / "transformer" / "diffusion_pytorch_model.safetensors", _random(SRTransformer(dit), gen, 0.15),
                              dtype=torch.bfloat16)
    # The bank as released: the x2 model also stores the x4-style backbone (and both a mid_output_head) that no forward reads.
    bank = {}
    for i, s in enumerate(up.scales):
        backbone = _random(X4(up), gen, 0.1)
        backbone |= {f"mid_output_head.{n}": v for n, v in (("0.gamma", torch.ones(up.widths[1], 1, 1, 1)),
                                                             ("2.weight", torch.randn(up.in_ch, up.widths[1], 3, 3, 3, generator=gen) * 0.1),
                                                             ("2.bias", torch.zeros(up.in_ch)))}
        if s == 2:
            backbone |= {"mid_input_proj.0.weight": torch.randn(up.widths[0], up.in_ch, 3, 3, 3, generator=gen) * 0.1,
                         "mid_input_proj.0.bias": torch.zeros(up.widths[0])}
            backbone |= {f"x2_branch.{k}": v for k, v in _random(X2Branch(up), gen, 0.1).items()}
        bank |= {f"_models.{i}.{k}": v for k, v in backbone.items()}
    _json(bundle / "latent_upscaler" / "config.json", {"scaling_factor": kv.scaling})
    writers.write_safetensors(bundle / "latent_upscaler" / "diffusion_pytorch_model.safetensors", bank, dtype=torch.bfloat16)
    _json(vae / "vae" / "config.json", {"scaling_factor": kv.scaling, "z_channels": kv.latent, "vae_type": "video-kvae"})
    writers.write_safetensors(vae / "vae" / "diffusion_pytorch_model.safetensors", _random(KVAE(kv), gen, 0.15), dtype=torch.bfloat16)
    return {"bundle": bundle, "vae": vae}


def _video():
    import graft as g
    import torch
    from graft_worker import _protocol as p

    t = torch.linspace(0, 1, F)[:, None, None]
    yy, xx = torch.meshgrid(torch.linspace(0, 1, H), torch.linspace(0, 1, W), indexing="ij")
    frames = torch.stack([(xx[None] + 0.3 * t) % 1, yy[None].expand(F, -1, -1), ((xx * yy)[None] * (0.6 + 0.4 * t))], dim=-1)
    return p.ValueDesc(ty="Video", repr=p.ValueReprInline(value=g.VideoValue(frames=frames.clamp(0, 1).contiguous(), fps=12.0)))


def _folder(path: Path, kind: str, arch: str) -> dict:
    return {"path": str(path), "name": path.name, "kind": kind, "arch": arch, "folder": True}


def chains(files: dict[str, Path]) -> dict[str, list[dict]]:
    video = _video()
    load = {"id": "vsr", "node": "LoadKandinskyVSR", "inputs": {"folder": _folder(files["bundle"], "diffusion_model", "kandinsky_vsr"),
                                                                "vae": _folder(files["vae"], "vae", "kandinsky_vsr_vae"), "dtype": "fp32"}}

    def up(scale: str, seed: int = 3, **extra) -> list[dict]:
        return [load, {"id": "up", "node": "KandinskyVSRUpscaleVideo", "inputs": {
            "model": {"$from": "vsr.model"}, "upscaler": {"$from": "vsr.upscaler"}, "vae": {"$from": "vsr.vae"}, "video": video, "scale": scale,
            "seed": seed, **extra}}]

    return {"loaders": [load], "x2": up("x2"), "x2_seed2": up("x2", seed=4), "x4": up("x4"), "x2.25": up("x2.25"),
            "windows": up("x2", window=5, window_overlap=2)}
