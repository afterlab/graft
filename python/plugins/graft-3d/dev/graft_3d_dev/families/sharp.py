"""Harness file of Apple Sharp for `python -m graft_core_dev.check_family sharp`.

One tiny random checkpoint laid out as the release's pickle (`sharp_2572gikvuh.pt`: one flat state dict, with the depth-alignment and
classification-head weights Graft skips), read weights-only. The tiny network keeps the release's patch 16, ViT input 384 and internal
1536, since the encoder's patch merging needs them; it is narrow and shallow. `full` runs photo -> Sharp -> splat -> two frames of the
release's camera move; `fov` gives the field of view instead of the focal length, which places the Gaussians elsewhere.
"""

from __future__ import annotations

from pathlib import Path

NAME = "sharp"
PLUGIN = "python/plugins/graft-3d"
EXAMPLES = ["python/plugins/graft-3d/examples/sharp-camera-move.graft"]
MODEL_FOLDER = "mesh_models"
W, H = 64, 48
SHAPES = {name: {"move.image": (2, H, W, 3), "move.mask": (2, H, W)} for name in ("full", "fov")}
DIFFERENT = [("full", "sharp.splat", "fov", "sharp.splat")]
TINY = {"embed_dim": 64, "depth": 4, "num_heads": 1, "patch_size": 16, "vit_size": 384, "hooks": (0, 1, 2, 3),
        "encoder_dims": (16, 32, 32, 32), "mono_dim": 16, "gauss_dim": 16, "gauss_out": 8}


def _state(seed: int) -> dict:
    import torch

    from graft_3d.sharp import network as N

    torch.manual_seed(seed)
    net = N.Sharp(N.SharpConfig(**TINY))
    with torch.no_grad():
        for p in net.parameters():
            if p.ndim == 1 and p.shape[0] > 1:
                p.add_(torch.randn_like(p) * 0.05)  # norm gains and biases off their initial values
    state = {k: v.detach().contiguous() for k, v in net.state_dict().items()}
    # What the release's file also holds and Graft does not build.
    state["depth_alignment.scale_map_estimator.conv.weight"] = torch.randn(4, 4, 3, 3)
    for vit in ("monodepth_model.monodepth_predictor.encoder.patch_encoder", "monodepth_model.monodepth_predictor.encoder.image_encoder"):
        state[f"{vit}.head.weight"] = torch.randn(10, TINY["embed_dim"])
        state[f"{vit}.head.bias"] = torch.randn(10)
    return state


def write(root: Path, seed: int, repo: Path) -> dict[str, Path]:
    import torch

    root.mkdir(parents=True, exist_ok=True)
    path = root / "sharp_2572gikvuh.pt"
    torch.save(_state(seed), path)
    return {"model": path}


def _photo():
    import graft as g
    import torch
    from graft_worker import _protocol as p

    yy, xx = torch.meshgrid(torch.linspace(-1, 1, H), torch.linspace(-1, 1, W), indexing="ij")
    disc = ((xx * 1.3) ** 2 + yy**2 < 0.4).float()
    rgb = torch.stack([0.7 * disc + 0.2, 0.3 + 0.4 * (xx + 1) / 2, 0.6 - 0.3 * disc], dim=-1)[None]
    return p.ValueDesc(ty="Image", repr=p.ValueReprInline(value=g.ImageValue(rgb.clamp(0, 1))))


def chains(files: dict[str, Path]) -> dict[str, list[dict]]:
    path = files["model"]
    load = {"id": "load", "node": "LoadSharp", "inputs": {"file": {"path": str(path), "name": path.name, "kind": "mesh_model", "arch": "sharp"},
                                                          "residency": "auto"}}

    def run(fov: float) -> list[dict]:
        return [load,
                {"id": "sharp", "node": "ImageToSplatSharp", "inputs": {"model": {"$from": "load.model"}, "image": _photo(), "focal_mm": 30.0,
                                                                        "fov": fov}},
                {"id": "move", "node": "RenderSplatCameraMove", "inputs": {"splat": {"$from": "sharp.splat"}, "move": "rotate forward", "frames": 2,
                                                                           "width": {"$from": "sharp.width"}, "height": {"$from": "sharp.height"},
                                                                           "fov": {"$from": "sharp.fov"}, "disparity": 0.08, "zoom": 0.15,
                                                                           "background": "#000000", "fps": 30.0}}]

    return {"loaders": [load], "full": run(0.0), "fov": run(75.0)}
