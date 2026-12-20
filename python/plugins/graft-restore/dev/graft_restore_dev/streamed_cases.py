"""The face restoration networks on random weights, for `graft_core_dev.streamed`: each runs as its node runs it."""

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


CASES = {
    "restoreformer++": network(lambda: FaceNet(RestoreFormerPlusPlus(), "RestoreFormer++", "tiny").eval(), _face),
    "gfpgan": network(_gfpgan, _face),
}
