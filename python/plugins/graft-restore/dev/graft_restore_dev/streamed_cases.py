"""The face restoration networks and TaoMate-RefVSR's latent upsampler on random weights, for `graft_core_dev.streamed`: each runs as its
node runs it."""

from __future__ import annotations

from typing import Any

import torch
from graft_core_dev.streamed import network

from graft_restore.faces.network import FaceNet, RestoreFormerPlusPlus


def _gfpgan() -> torch.nn.Module:
    from spandrel.architectures.GFPGAN import GFPGAN

    return FaceNet(GFPGAN(), "GFPGAN", "tiny").eval()


def _face(net: Any) -> torch.Tensor:
    return net.run(torch.rand(1, 3, 512, 512, generator=torch.Generator().manual_seed(1)).to("cuda"))


def _upsampler() -> torch.nn.Module:
    from graft_restore.taomate.upsampler import LatentUpsampler, UpsamplerConfig

    torch.manual_seed(0)
    cfg = UpsamplerConfig(latent=24, channels=64, in_blocks=3, out_blocks=3, temporal_every=2, temporal_kernel=5, spatial_kernel=3)
    return LatentUpsampler(cfg).eval()


def _upsample(net: Any) -> torch.Tensor:
    return net(torch.randn(1, 24, 7, 4, 6, generator=torch.Generator().manual_seed(1)).to("cuda"), 2)


CASES = {
    "restoreformer++": network(lambda: FaceNet(RestoreFormerPlusPlus(), "RestoreFormer++", "tiny").eval(), _face),
    "gfpgan": network(_gfpgan, _face),
    "taomate.upsampler": network(_upsampler, _upsample),
}
