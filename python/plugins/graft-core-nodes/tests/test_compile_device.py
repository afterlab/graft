"""Regional compile settles the quantised linears' caches for the device the blocks compute on, not for whichever card the
machine has: a model sampled on the CPU while CUDA is available traced with empty CPU caches, failed their guard on the next
call and recompiled (another graph, and on the first run of a worker another picture for the same seed)."""

from __future__ import annotations

import unittest
from unittest import mock

import torch
from graft_core.components import attention
from graft_core.components.quant import QuantLinear, build_weight
from graft_core.components.quant.formats import WEIGHT_CLASSES
from graft_core.components.quant.formats import int8 as I8
from graft_core.components.quant.spec import QuantSpec
from graft_core.sampling.ext.compile import regional
from torch import nn


class Block(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        tensors = WEIGHT_CLASSES["int8_convrot"].quantize(torch.randn(32, 32) * 0.1, convrot=16)
        self.lin = QuantLinear(32, 32, False, build_weight(QuantSpec("int8_convrot", convrot=16), tensors), torch.float32, device="cpu")
        self.norm = nn.LayerNorm(32)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.lin(self.norm(x))


class Net(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(Block() for _ in range(2))


class CompileDevice(unittest.TestCase):
    def test_caches_are_settled_for_the_device_given_with_a_card_present(self):
        torch.manual_seed(0)
        net = Net().eval()
        I8._hadamards.clear()
        cpu = torch.device("cpu")
        # a card in the machine, the model on the CPU (the sampler's device): nothing may be settled for the card
        with mock.patch.object(torch.cuda, "is_available", lambda: True), mock.patch.object(torch.cuda, "current_device", lambda: 0), \
                mock.patch.object(attention, "prime") as primed, mock.patch.object(regional, "_unsupported", lambda spec: None), \
                regional.override("blocks", backend="eager"):
            with regional.using(net, None, cpu):
                self.assertTrue(all(list(b.lin._routes) == [cpu] for b in net.blocks), [list(b.lin._routes) for b in net.blocks])
                self.assertIn((16, cpu, torch.float32), I8._hadamards)
            primed.assert_not_called()

    def test_a_cuda_device_without_index_is_settled_as_the_current_card(self):
        net = Net().eval()
        with mock.patch.object(torch.cuda, "current_device", lambda: 0), mock.patch.object(attention, "prime") as primed, \
                mock.patch.object(regional.quant_linear, "settle") as settled, mock.patch.object(regional, "_unsupported", lambda spec: None), \
                regional.override("blocks", backend="eager"):
            with regional.using(net, None, "cuda"):
                pass
        self.assertEqual(settled.call_args.args[1], torch.device("cuda", 0))
        self.assertEqual(primed.call_args.args[0], torch.device("cuda", 0))


if __name__ == "__main__":
    unittest.main()
