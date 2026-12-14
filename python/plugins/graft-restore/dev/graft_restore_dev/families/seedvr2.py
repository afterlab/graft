"""Harness file of SeedVR2 for `python -m graft_core_dev.check_family seedvr2` (the toy family is the reference).

Tiny random checkpoints in the repackaged single-file layouts: a 3B-style transformer (shared blocks after the first two,
SwiGLU, output norm, text embeddings included), its fp8 copy, a 7B-style one (all blocks split, GELU with bias, no
output norm) and a small causal VAE (channels 32, 32, 64, 64). The chains upscale an image 2x through every
transformer, once with VAE tiling, and a 10-frame clip in overlapping batches. `dry` dry-loads captured headers of the
transformers (every published variant) and of the VAE (`$GRAFT_SCRATCH_DIR/headers/seedvr2/`).
"""

from __future__ import annotations

from pathlib import Path

NAME = "seedvr2"
PLUGIN = "python/plugins/graft-restore"
# The video example needs graft.media, which check_family's validate does not load: validate it with graft-media in GRAFT_PLUGIN_DIRS.
EXAMPLES = ["python/plugins/graft-restore/examples/seedvr2-upscale-image.graft"]
MODEL_FOLDER = "diffusion_models"
DRY = ("dit", "dit7b", "dit_fp8", "vae")
H, W = 24, 32
SHAPES = {"image": {"up.image": (1, 2 * H, 2 * W, 3)}, "image_seed2": {"up.image": (1, 2 * H, 2 * W, 3)},
          "fp8": {"up.image": (1, 2 * H, 2 * W, 3)}, "dit7b": {"up.image": (1, 2 * H, 2 * W, 3)},
          "tiled": {"up.image": (1, 4 * H, 4 * W, 3)}, "video": {"up.video": (10, 2 * 16, 2 * 24, 3)}}
DIFFERENT = [("image", "up.image", "image_seed2", "up.image"), ("image", "up.image", "dit7b", "up.image")]
SPARSE = {"dit": {"kind": "diffusion_model", "arch": "seedvr2"}, "dit7b": {"kind": "diffusion_model", "arch": "seedvr2"},
          "vae": {"kind": "vae", "arch": "seedvr2"}}


def _dit_cfg(version: int):
    from graft_restore.seedvr2.config import DiTConfig

    dim, head = 96, 48
    if version == 2:
        return DiTConfig(version=2, dim=dim, txt_in_dim=5120, emb_hidden=dim, heads=2, head_dim=head, in_channels=33, out_channels=16,
                         num_layers=4, mm=[True, True, False, False], swiglu=True, mlp_hidden=256, mlp_bias=False, out_norm=True,
                         mm_rope=True, rope_axis_dim=head // 3, last_vid_only=True)
    return DiTConfig(version=1, dim=dim, txt_in_dim=5120, emb_hidden=dim, heads=2, head_dim=head, in_channels=33, out_channels=16,
                     num_layers=4, mm=[True] * 4, swiglu=False, mlp_hidden=4 * dim, mlp_bias=True, out_norm=False, mm_rope=False,
                     rope_axis_dim=(head // 2) // 3, last_vid_only=False)


def _random(module, gen, scale: float = 0.08) -> dict:
    import torch

    out = {}
    for k, v in module.state_dict().items():
        r = torch.randn(v.shape, generator=gen) * scale
        if k.endswith(("_scale", ".weight")) and v.ndim == 1:  # norm scales and modulation scales around 1
            r = 1 + r
        out[k] = r
    return out


def write(root: Path, seed: int, repo: Path) -> dict[str, Path]:
    import torch

    from graft_core_dev.tiny import writers
    from graft_restore.seedvr2.config import VAEConfig
    from graft_restore.seedvr2.dit import NaDiT
    from graft_restore.seedvr2.vae import SeedVR2VAE

    root.mkdir(parents=True, exist_ok=True)
    gen = torch.Generator().manual_seed(seed)
    files = {}
    for role, version, name in (("dit", 2, "seedvr2_3b_tiny_bf16"), ("dit7b", 1, "seedvr2_7b_tiny_bf16")):
        sd = _random(NaDiT(_dit_cfg(version), torch.float32), gen)
        sd["positive_conditioning"] = torch.randn(7, 5120, generator=gen)
        sd["negative_conditioning"] = torch.randn(9, 5120, generator=gen)
        sd |= {f"blocks.{i}.attn.rope.rope.freqs": torch.ones(8) for i in range(4)}  # saved by the release, ignored on load
        files[role] = writers.write_safetensors(root / f"{name}.safetensors", sd, dtype=torch.bfloat16)
        if role == "dit":
            files["dit_fp8"] = writers.write_fp8(root / "seedvr2_3b_tiny_fp8_e4m3fn.safetensors", sd)
    vae = SeedVR2VAE(VAEConfig(channels=[32, 32, 64, 64], latent=16, layers=2))
    files["vae"] = writers.write_safetensors(root / "seedvr2_tiny_vae_fp16.safetensors", _random(vae, gen, 0.05), dtype=torch.float16)
    return files


def _values():
    import graft as g
    import torch
    from graft_worker import _protocol as p

    yy, xx = torch.meshgrid(torch.linspace(0, 1, H), torch.linspace(0, 1, W), indexing="ij")
    img = torch.stack([xx, yy, (xx * yy) ** 0.5], dim=-1)[None]
    big = torch.nn.functional.interpolate(img.permute(0, 3, 1, 2), scale_factor=2, mode="bilinear").permute(0, 2, 3, 1)
    t = torch.linspace(0, 1, 10)[:, None, None, None]
    vy, vx = torch.meshgrid(torch.linspace(0, 1, 16), torch.linspace(0, 1, 24), indexing="ij")
    frames = torch.stack([vx.expand(10, -1, -1), vy.expand(10, -1, -1), (vx * vy).expand(10, -1, -1)], dim=-1) * (0.6 + 0.4 * t)
    return (p.ValueDesc(ty="Image", repr=p.ValueReprInline(value=g.ImageValue(img.clamp(0, 1)))),
            p.ValueDesc(ty="Image", repr=p.ValueReprInline(value=g.ImageValue(big.clamp(0, 1)))),
            p.ValueDesc(ty="Video", repr=p.ValueReprInline(value=g.VideoValue(frames=frames.clamp(0, 1).contiguous(), fps=12.0))))


def _file(path: Path, kind: str) -> dict:
    return {"path": str(path), "name": path.name, "kind": kind, "arch": "seedvr2"}


def chains(files: dict[str, Path]) -> dict[str, list[dict]]:
    image, big, video = _values()

    def loads(role: str) -> list[dict]:
        return [{"id": "dit", "node": "LoadSeedVR2Model", "inputs": {"file": _file(files[role], "diffusion_model"), "dtype": "auto"}},
                {"id": "vae", "node": "LoadSeedVR2VAE", "inputs": {"file": _file(files["vae"], "vae"), "dtype": "auto"}}]

    def up(role: str, seed: int, img=None, **extra) -> list[dict]:
        inputs = {"model": {"$from": "dit.model"}, "vae": {"$from": "vae.vae"}, "image": img or image, "scale": 2.0, "seed": seed, **extra}
        return [*loads(role), {"id": "up", "node": "SeedVR2Upscale", "inputs": inputs}]

    return {
        "loaders": [*loads("dit"), {**loads("dit7b")[0], "id": "dit7b"}],
        "image": up("dit", 3),
        "image_seed2": up("dit", 4),
        "fp8": up("dit_fp8", 3, color_fix="adain"),
        "dit7b": up("dit7b", 3, color_fix="none", guidance=2.0),
        "tiled": up("dit", 3, big, tile_size=64, tile_overlap=16, input_noise=0.1),
        "video": [*loads("dit"), {"id": "up", "node": "SeedVR2UpscaleVideo", "inputs": {
            "model": {"$from": "dit.model"}, "vae": {"$from": "vae.vae"}, "video": video, "scale": 2.0, "seed": 5, "batch_frames": 5, "overlap": 2}}],
    }


def dry(header: dict):
    """The transformer or the VAE on meta, sized from the header (rope frequencies and text embeddings are not weights)."""
    import torch

    from graft_core_dev.tiny.dry import DryReport, dry_load
    from graft_restore.seedvr2 import config as C

    if C.is_vae(header):
        from graft_restore.seedvr2.vae import SeedVR2VAE

        return dry_load(header, lambda s: SeedVR2VAE(C.vae_config(header)))
    if not C.is_dit(header):
        return DryReport(error="not a SeedVR2 transformer or VAE")
    from graft_restore.seedvr2.dit import NaDiT

    skip = set(C.ignored_keys(header))
    return dry_load(header, lambda s: NaDiT(C.dit_config(header), torch.bfloat16), lambda s: {k: v for k, v in s.items() if k not in skip})
