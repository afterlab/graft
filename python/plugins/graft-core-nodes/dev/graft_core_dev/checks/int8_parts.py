"""A quantised linear splits a long int8 matmul into parts of the tokens: the same numbers, and no part above the limit."""

from __future__ import annotations

from unittest import mock

import torch

from graft_core.components.quant import build_weight, linear, native, policy
from graft_core.components.quant.formats import WEIGHT_CLASSES
from graft_core.components.quant.spec import QuantSpec


def run(family, ctx) -> list[str]:
    if family.NAME != "wan_animate":
        return []
    problems: list[str] = []
    torch.manual_seed(0)
    cpu = torch.device("cpu")
    for fmt, convrot in (("int8_rowwise", None), ("int8_convrot", 256)):
        weight = build_weight(QuantSpec(fmt, convrot=convrot, bits=8),
                              WEIGHT_CLASSES[fmt].quantize(torch.randn(96, 512) * 0.05, **({"convrot": convrot} if convrot else {})))
        layer = linear.QuantLinear(512, 96, True, weight, torch.float32, device="cpu")
        layer.bias.data.normal_()
        layer._routes[cpu] = policy.NATIVE
        x, sizes, whole = torch.randn(2, 101, 512), [], native.int8_linear

        def spy(part, *rest, **kw):
            sizes.append(part.reshape(-1, 512).shape[0])
            return whole(part, *rest, **kw)

        with mock.patch.object(native, "int8_linear", spy):
            want = layer(x)
            if sizes != [202]:
                problems.append(f"{fmt}: a short input ran as {sizes}, not in one matmul")
            sizes.clear()
            with mock.patch.object(linear, "PART", 64 * 512):
                got = layer(x)
        if sizes != [64, 64, 64, 10]:
            problems.append(f"{fmt}: 202 tokens ran in parts of {sizes}, not 64, 64, 64, 10")
        if got.shape != want.shape or not torch.allclose(got, want, rtol=1e-5, atol=1e-5):
            problems.append(f"{fmt}: the parts give other numbers than one matmul")
        with mock.patch.object(linear, "PART", 64 * 512), mock.patch.object(native, "int8_linear", side_effect=RuntimeError("refused")):
            dense = layer(x)
        if float((dense - want).norm() / want.norm()) > 0.03:
            problems.append(f"{fmt}: a refused part does not fall back to the dequantised weight")
    return problems
