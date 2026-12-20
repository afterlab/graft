"""The core pack's networks outside the families on small random weights, for `graft_core_dev.streamed`: each runs as its node runs it."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import graft as g
import numpy as np
import torch
from graft_core_dev.streamed import network

from graft_core.families.wan.animate import preprocess
from graft_core.families.wan.fun import camera
from graft_core.families.wan.fun.network import FunConfig, FunWanModel
from graft_core.families.wan.humo import audio
from graft_core.families.wan.network import WanConfig
from graft_core.families.wan.scail.network import ScailConfig, ScailModel
from graft_core.families.wan.vace.network import VaceConfig, VaceWanModel
from graft_core.families.wan.vace.patch import KEY as VACE
from graft_core.image import upscale
from graft_core.patches import PatchContext
from graft_core.text.captioning import tagger


def _upscale(ctx: Any) -> torch.Tensor:
    from spandrel.architectures.ESRGAN import ESRGAN

    torch.manual_seed(0)
    model = upscale.UpscaleModel({k: v.detach() for k, v in ESRGAN(num_filters=8, num_blocks=2).state_dict().items()}, "tiny", "0" * 64)
    return upscale.upscale_image(ctx, model, torch.rand(1, 40, 40, 3, generator=torch.Generator().manual_seed(1)), 32, 8)


def _tagger() -> torch.nn.Module:
    return tagger.Tagger([{"name": str(i)} for i in range(8)], dim=64, depth=2, heads=2, hidden=96, size=56).eval()


def _sam2() -> torch.nn.Module:
    from transformers import Sam2VideoConfig, Sam2VideoModel

    return Sam2VideoModel(Sam2VideoConfig()).eval()


def _track(model: Any) -> np.ndarray:
    pose: Any = SimpleNamespace(body=np.full((20, 3), 0.5))
    frames = np.random.default_rng(1).integers(0, 256, (2, 64, 64, 3), dtype=np.uint8)
    return preprocess.track_masks(model, frames, [pose, pose], torch.device("cuda"))


WAN = dict(dim=64, ffn_dim=128, num_layers=2, num_heads=2, text_dim=32, freq_dim=32)


def _noise(*shape: int) -> torch.Tensor:
    return torch.randn(*shape, generator=torch.Generator().manual_seed(1)).cuda()


def _wan(build: Any, entry: dict[str, Any] | None = None, **given: Any) -> Any:
    """A Wan network of a kind that no family harness has, called as the family's adapter calls it."""

    def call(net: Any) -> torch.Tensor:
        net.compute_dtype = torch.float32
        ctx = PatchContext(entries=[SimpleNamespace(extras={k: v() for k, v in (entry or {}).items()})])
        return net(_noise(1, 16, 2, 8, 8), torch.tensor([500.0]).cuda(), _noise(1, 5, 32), patch_ctx=ctx, **{k: v() for k, v in given.items()})

    return network(lambda: build().eval(), call)


def _control() -> dict[str, torch.Tensor]:
    return {"control": _noise(1, 16, 2, 8, 8), "masked": _noise(1, 16, 2, 8, 8), "ref": _noise(1, 16, 8, 8), 
            "camera": torch.tensor(camera.preset(["zoom in"], 5)).cuda()[None]}


def _pose() -> dict[str, Any]:
    return {"ref": _noise(1, 16, 1, 8, 8), "ref_mask": _noise(1, 28, 1, 8, 8), "pose": _noise(1, 16, 2, 4, 4), "pose_mask": _noise(1, 28, 2, 4, 4)}


def _whisper() -> torch.nn.Module:
    from transformers import WhisperConfig
    from transformers.models.whisper.modeling_whisper import WhisperEncoder

    return WhisperEncoder(WhisperConfig(d_model=32, num_mel_bins=80, encoder_layers=4, encoder_attention_heads=2, encoder_ffn_dim=64)).eval()


CASES = {
    "wan.humo_whisper": network(_whisper, lambda m: audio.features(m, g.AudioValue(_noise(1, 1, 8000).cpu(), 16000))),
    "wan.fun": _wan(lambda: FunWanModel(FunConfig(**WAN, in_dim=52, ref_dim=16, camera_dim=24)), fun=_control),
    "wan.scail": _wan(lambda: ScailModel(ScailConfig(**{**WAN, "in_dim": 20})), scail=_pose),
    "wan.vace": _wan(lambda: VaceWanModel(WanConfig(**WAN), VaceConfig(WanConfig(**WAN), (0, 1))),
                     {VACE: lambda: [{"context": _noise(1, 96, 2, 8, 8), "strength": 0.8, "refs": 0}]}),
    "upscale.esrgan": _upscale,
    "tagger": network(_tagger, lambda m: m.probabilities(torch.rand(64, 48, 3, generator=torch.Generator().manual_seed(1)))),
    "sam2_video": network(_sam2, _track, small=1 << 16),
}
