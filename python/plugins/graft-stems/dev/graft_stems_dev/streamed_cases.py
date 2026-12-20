"""The stem separation networks on tiny random weights, for `graft_core_dev.streamed`: each runs as its node runs it."""

from __future__ import annotations

from typing import Any

import torch
from graft_core_dev.streamed import network

from graft_stems import audio
from graft_stems.demucs import apply
from graft_stems.roformer.model import Roformer
from graft_stems_dev import check


def _sound(samples: int) -> torch.Tensor:
    return torch.randn(2, samples, generator=torch.Generator().manual_seed(1))


def _roformer(net: Any) -> torch.Tensor:
    return audio.demix(net, _sound(12000), chunk=8820, overlap=2, device=torch.device("cuda"), cancel=lambda: None)


def _demucs(nets: Any) -> torch.Tensor:
    return apply.apply_model(list(nets), [[1.0] * 4] * 2, _sound(9000).unsqueeze(0).to("cuda"), shifts=1, seed=1, device=torch.device("cuda"), cancel=lambda: None)


CASES = {
    "roformer.bs": network(lambda: Roformer(check.tiny_cfg("bs_roformer")).eval(), _roformer),
    "roformer.mel_band": network(lambda: Roformer(check.tiny_cfg("mel_band_roformer")).eval(), _roformer),
    "demucs": network(lambda: torch.nn.ModuleList([check.tiny_demucs(), check.tiny_demucs()]).eval(), _demucs),
}
