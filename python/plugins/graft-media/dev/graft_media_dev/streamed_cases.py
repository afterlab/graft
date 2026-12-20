"""The frame interpolation networks on tiny random weights, for `graft_core_dev.streamed`: the node itself runs them."""

from __future__ import annotations

import tempfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import graft as g
import torch

from graft_media.interp import film, nodes, rife


def _film() -> dict[str, torch.Tensor]:
    """A FILM file's tensors, 4 channels wide."""
    c, out = 4, {}

    def conv(name: str, cin: int, cout: int, k: int) -> None:
        out[f"{name}.weight"], out[f"{name}.bias"] = torch.randn(cout, cin, k, k) * 0.1, torch.zeros(cout)

    for i in range(film.SUB_LEVELS):
        conv(f"extract.extract_sublevels.convs.{i}.0.conv", 3 if i == 0 else c, c, 3)
        conv(f"extract.extract_sublevels.convs.{i}.1.conv", c, c, 3)
    feats = [c * min(i + 1, film.SUB_LEVELS) for i in range(film.SUB_LEVELS)]
    for i, name in enumerate(["_predictor", *(f"_predictors.{k}" for k in range(3))]):
        wide = feats[-1] if i == 0 else feats[3 - i]
        conv(f"predict_flow.{name}._convs.0.conv", 2 * wide, c, 3)
        conv(f"predict_flow.{name}._convs.1.conv", c, 2, 1)
    wide = [2 * (3 + feats[min(i, 3)]) + 4 for i in range(film.FUSION_LEVELS)]  # both warped pictures, their features and the two flows
    for j in range(film.FUSION_LEVELS - 1):
        conv(f"fuse.convs.{j}.0.conv", wide[-1] if j == 0 else c, c, 2)
        conv(f"fuse.convs.{j}.1.conv", wide[film.FUSION_LEVELS - 2 - j] + c, c, 3)
        conv(f"fuse.convs.{j}.2.conv", c, c, 3)
    conv("fuse.output_conv", c, 3, 1)
    return out


def _rife() -> dict[str, torch.Tensor]:
    net = rife.IFNet([(7 + 2 * 4 if i == 0 else 8 + 4 + 8 + 2 * 4, 8, 16, 2) for i in range(len(rife.SCALES))], 4)
    return net.state_dict()


def _node(weights: Any) -> Any:
    def run(ctx: Any) -> torch.Tensor:
        from safetensors.torch import save_file

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "net.safetensors"
            torch.manual_seed(0)
            save_file({k: v.contiguous().cpu() for k, v in weights().items()}, path)
            ctx.resolve_model = lambda _ref: path
            frames = torch.rand(2, 64, 64, 3, generator=torch.Generator().manual_seed(1))
            return nodes.interpolate_frames(ctx, video=g.VideoValue(frames=frames, fps=8.0), model=SimpleNamespace(sha256="", name="net"),
                                            multiplier=2, target_fps=0.0, scene_change_threshold=0.0)["video"].frames

    return run


CASES = {"frame_interp.rife": _node(_rife), "frame_interp.film": _node(_film)}
