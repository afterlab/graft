"""Harness file of Loxi-Edit (families/wan/loxi, arch loxi_edit) for `python -m graft_core_dev.check_family loxi_edit`.

A tiny folder in the release's layout (two small Wan 2.1 text-to-video experts, bf16, under high_noise_model/ and low_noise_model/,
and a replace.npz context), a tiny Wan 2.1 VAE, a 13-frame driving clip with sound (in memory) and the bundled source picture. The
chains replace the character over the whole clip (3 chunks: the cache fills and the copy rule runs), side by side, one chunk only and
with another seed. `dry` dry-loads the captured headers of the real experts (`$GRAFT_SCRATCH_DIR/headers/loxi_edit/`).
"""

from __future__ import annotations

from pathlib import Path

NAME = "loxi_edit"
PLUGIN = "python/plugins/graft-core-nodes"
EXAMPLES: list[str] = []  # the template needs graft.media (video load / save)
MODEL_FOLDER = "diffusion_models"
SIZE = 32  # pixels: a 4 x 4 latent, 2 x 2 tokens per latent frame
FRAMES = 13  # 3 chunks
CONFIG = dict(dim=256, ffn_dim=256, num_heads=2, num_layers=2, text_dim=32, freq_dim=256, in_dim=16, out_dim=16)
NO_REGIONAL = True  # no prompt
_VIDEO = (FRAMES, SIZE, SIZE, 3)
SHAPES = {"replace": {"edit.video": _VIDEO}, "side": {"edit.video": (FRAMES, SIZE, 2 * SIZE, 3)}, "one_chunk": {"edit.video": (5, SIZE, SIZE, 3)},
          "seed": {"edit.video": _VIDEO}}
DIFFERENT = [("replace", "edit.video", "seed", "edit.video")]


def write(root: Path, seed: int, repo: Path) -> dict[str, Path]:
    import numpy as np
    import torch

    from graft_core.components.vae import wan as wvae
    from graft_core.families.wan.network import WanConfig, WanModel
    from graft_core_dev.tiny import writers

    folder = root / "loxi-edit-tiny"
    for i, expert in enumerate(("high_noise_model", "low_noise_model")):
        torch.manual_seed(seed + i)
        weights = {}
        for key, value in WanModel(WanConfig(**CONFIG)).state_dict().items():
            if key.endswith("modulation"):
                weights[key] = torch.randn_like(value) * 0.1
            elif key.endswith((".norm_q.weight", ".norm_k.weight")) or ".norm3." in key:
                weights[key] = 1.0 + torch.randn_like(value) * 0.1
            elif key.endswith(".bias"):
                weights[key] = torch.randn_like(value) * 0.02
            else:
                weights[key] = torch.randn_like(value) * (0.6 / max(1, value[0].numel()) ** 0.5)
        (folder / expert).mkdir(parents=True, exist_ok=True)
        writers.write_safetensors(folder / expert / "diffusion_pytorch_model.safetensors", weights, dtype=torch.bfloat16)
    gen = np.random.default_rng(seed)
    np.savez(folder / "replace.npz", context=gen.standard_normal((1, 6, CONFIG["text_dim"])).astype(np.float32))
    torch.manual_seed(seed + 2)
    vae = wvae.WanVAE(wvae.WanVaeConfig(16, 8, 8, (1, 2, 4, 4), 1, (False, True, True), 3, 3, 3, False, True))
    files = {"model": folder}
    files["vae"] = writers.write_safetensors(root / "tiny-wan2.1-vae.safetensors", {k: v.detach().contiguous() for k, v in vae.state_dict().items()})
    return files


def _video():
    import graft as g
    import torch
    from graft_worker import _protocol as p

    t = torch.arange(FRAMES, dtype=torch.float32)[:, None, None]
    yy, xx = torch.meshgrid(torch.linspace(0, 1, 40), torch.linspace(0, 1, 24), indexing="ij")  # 24 x 40: cropped to the square
    frames = torch.stack([(xx[None] + 0.05 * t) % 1, yy[None].expand(FRAMES, -1, -1), (xx * yy)[None].expand(FRAMES, -1, -1)], dim=-1)
    sound = g.AudioValue(waveform=torch.sin(torch.arange(16000 * FRAMES // 12) / 9.0)[None, None].expand(1, 2, -1).contiguous(), sample_rate=16000)
    return p.ValueDesc(ty="Video", repr=p.ValueReprInline(value=g.VideoValue(frames=frames.contiguous(), fps=12.0, audio=sound, fps_num=12,
                                                                            fps_den=1)))


def chains(files: dict[str, Path]) -> dict[str, list[dict]]:
    image = str(Path(__file__).resolve().parents[6] / "examples/input/source.png")
    video = _video()

    def edit(**inputs) -> list[dict]:
        base = {"model": {"$from": "load.model"}, "vae": {"$from": "vae.vae"}, "video": video, "reference": {"$from": "img.image"},
                "width": SIZE, "height": SIZE, "seed": 43, "max_chunks": 0, "side_by_side": False}
        return [{"id": "load", "node": "LoadLoxiEditModel", "inputs": {"folder": {"path": str(files["model"]), "name": files["model"].name,
                                                                                  "kind": "diffusion_model", "arch": "loxi_edit"}}},
                {"id": "vae", "node": "LoadVAE", "inputs": {"vae": {"path": str(files["vae"]), "name": files["vae"].name, "kind": "vae",
                                                                    "arch": "wan21"}, "family": "wan21", "dtype": "fp32"}},
                {"id": "img", "node": "LoadImage", "inputs": {"file": {"path": image}}},
                {"id": "edit", "node": "LoxiEditReplaceCharacter", "inputs": {**base, **inputs}}]

    return {"loaders": edit()[:3], "replace": edit(), "side": edit(side_by_side=True), "one_chunk": edit(max_chunks=1), "seed": edit(seed=44)}


def dry(header: dict):
    """An expert on meta, sized from the header, against the loader's key conversion."""
    from graft_core_dev.tiny.dry import dry_load

    from graft_core.families.wan.inspect import detect
    from graft_core.families.wan.loaders import convert
    from graft_core.families.wan.loxi.network import LoxiModel

    info = detect(header)
    return dry_load(header, lambda shapes: LoxiModel(info.config), lambda shapes: convert(shapes, info))
