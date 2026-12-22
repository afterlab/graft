"""Harness file of TaoMate-RefVSR for `python -m graft_core_dev.check_family taomate_refvsr` (the toy family is the reference).

The tiny MiniMax H3 files of the core harness (the transformer under a Ref2VA name, the text encoder and the two VAEs) and a
tiny release folder: a rank-4 adapter in the release's names on every block of the tiny transformer, a tiny latent upsampler
and config.json. The chains upscale a 6-frame 48 x 56 clip at 30 fps with a picture and the HD opening frame, with other
seeds and inputs, x3 with a crop and no picture. The release's files have no captured headers: `dry` checks the tiny ones.
"""

from __future__ import annotations

import json
from pathlib import Path

NAME = "taomate_refvsr"
PLUGIN = "python/plugins/graft-restore"
EXAMPLES: list[str] = []  # the template and example need graft.media: validate them with graft-media in GRAFT_PLUGIN_DIRS
MODEL_FOLDER = "diffusion_models"
WITH = ("python/plugins/graft-core-nodes",)  # the H3 loaders, the text encoder, the VAEs and Load image
DRY = ("adapter", "upsampler")
SHAPES = {name: {"up.video": (5, 96, 112, 3)} for name in ("x2", "x2_seed2", "x2_no_hd", "x2_no_picture")}
SHAPES["x3_crop"] = {"up.video": (5, 96, 120, 3)}
DIFFERENT = [("x2", "up.video", "x2_seed2", "up.video"), ("x2", "up.video", "x2_no_hd", "up.video"),
             ("x2", "up.video", "x2_no_picture", "up.video")]
_INPUT: dict[str, Path] = {}


def write(root: Path, seed: int, repo: Path) -> dict[str, Path]:
    import torch
    from safetensors.torch import save_file

    from graft_core_dev.families import h3
    from graft_restore.taomate import lora_keys
    from graft_restore.taomate.upsampler import LatentUpsampler, UpsamplerConfig

    core = h3.write(root, seed, repo)
    _INPUT["picture"] = h3.INPUT["picture"]
    files = {role: core[role] for role in ("text", "video", "audio")}
    files["ref2va"] = root / "tiny_minimax_h3_ref2va.safetensors"
    files["ref2va"].write_bytes(core["model"].read_bytes())

    folder = root / "taomate-refvsr"
    folder.mkdir(parents=True, exist_ok=True)
    rank = 4
    gen = torch.Generator().manual_seed(seed)
    sizes = dict(zip(lora_keys.TARGETS, ((768, 256), (256, 256), (512, 256), (256, 256))))  # h3.TINY's widths
    lora = {}
    for prefix in [f"{kind}{i}" for kind in ("blocks.", "token_refiner.blocks.") for i in range(2)]:
        for module, (out, inp) in sizes.items():
            lora[f"{prefix}.{module}.lora_a"] = torch.randn(rank, inp, generator=gen) * 0.1
            lora[f"{prefix}.{module}.lora_b"] = torch.randn(out, rank, generator=gen) * 0.1
    torch.manual_seed(seed)
    net = LatentUpsampler(UpsamplerConfig(latent=24, channels=64, in_blocks=3, out_blocks=3, temporal_every=2, temporal_kernel=5,
                                          spatial_kernel=3))
    meta = {"format": "pt", "release": "1550-raw"}
    files["adapter"], files["upsampler"] = folder / "adapter.safetensors", folder / "upsampler.safetensors"
    save_file(lora, str(files["adapter"]), metadata=meta)
    save_file({k: (v + torch.randn(v.shape, generator=gen) * 0.05).contiguous() for k, v in net.state_dict().items()},
              str(files["upsampler"]), metadata=meta)
    (folder / "config.json").write_text(json.dumps({"model_type": "taomate_refvsr", "base_variant": "Ref2VA", "lora_rank": rank,
                                                    "lora_alpha": rank}), encoding="utf-8")
    files["taomate"] = folder / "config.json"
    return files


def chains(files: dict[str, Path]) -> dict[str, list[dict]]:
    import graft as g
    import torch
    from graft_worker import _protocol as p

    clip = torch.rand(6, 48, 56, 3, generator=torch.Generator().manual_seed(9))
    video = p.ValueDesc(ty="Video", repr=p.ValueReprInline(value=g.VideoValue(frames=clip, fps=30.0)))

    def f(role: str, kind: str, arch: str = "h3") -> dict:
        return {"path": str(files[role]), "name": files[role].name, "kind": kind, "arch": arch}

    folder = files["adapter"].parent
    loaders = [
        {"id": "load", "node": "LoadMiniMaxH3Model", "inputs": {"file": f("ref2va", "diffusion_model"), "weight_dtype": "auto",
                                                                "memory_mode": "auto"}},
        {"id": "tao", "node": "LoadTaoMateRefVSR", "inputs": {"model": {"$from": "load.model"},
                                                              "folder": {"path": str(folder), "name": folder.name, "kind": "diffusion_model"}}},
    ]

    def up(**extra) -> list[dict]:
        inputs = {"model": {"$from": "tao.model"}, "taomate": {"$from": "tao.taomate"}, "clip": {"$from": "te.clip"},
                  "vae": {"$from": "vae.vae"}, "audio_vae": {"$from": "avae.vae"}, "video": video, "text": "A cup on <Picture 1>.",
                  "picture_1": {"$from": "pic.image"}, "hd_frame": {"$from": "pic.image"}, "scale": 2, "seed": 42, **extra}
        return loaders + [
            {"id": "te", "node": "LoadTextEncoder", "inputs": {"file": f("text", "text_encoder", "-"), "family": "h3", "weight_dtype": "auto",
                                                               "device": "cpu", "vision": "auto"}},
            {"id": "vae", "node": "LoadVAE", "inputs": {"vae": f("video", "vae"), "dtype": "fp32"}},
            {"id": "avae", "node": "LoadVAE", "inputs": {"vae": f("audio", "vae"), "dtype": "fp32"}},
            {"id": "pic", "node": "LoadImage", "inputs": {"file": {"path": str(_INPUT["picture"])}}},
            {"id": "up", "node": "TaoMateRefVSRUpscaleVideo", "inputs": {k: v for k, v in inputs.items() if v is not None}},
        ]

    # The first chain runs in a worker process through JSON: no video in it, the two loaders only.
    return {"loaders": loaders, "x2": up(), "x2_seed2": up(seed=7), "x2_no_hd": up(hd_frame=None), "x2_no_picture": up(picture_1=None),
            "x3_crop": up(scale=3, size="120x96")}


def dry(header: dict):
    """The adapter's names, or the upsampler on meta sized from the header."""
    from graft_core_dev.tiny.dry import DryReport, dry_load
    from graft_restore.taomate import lora_keys
    from graft_restore.taomate.upsampler import LatentUpsampler, config_from

    shapes = {k: tuple(v.shape) for k, v in header.items()}
    if any(k.endswith(".lora_a") for k in shapes):
        report = lora_keys.check(shapes, min(s[0] for k, s in shapes.items() if k.endswith(".lora_a")))
        return DryReport(error="" if report.ok else "; ".join(report.problems[:4]))
    return dry_load(header, lambda s: LatentUpsampler(config_from(shapes)))
