"""LoRAs baked into fp8 and int8 weights: the changes of one weight are added up and the sum is rounded once."""

from __future__ import annotations

import os
import unittest

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import torch
from graft_core.components.quant.formats.float import key_seed, stochastic_downcast
from graft_core.components.quant.formats.fp8_scaled import Fp8ScaledWeight, quantize_fp8_scaled
from graft_core.components.quant.formats.int8 import Int8Weight, int8_spec, rotate
from graft_core.components.quant.linear import QuantLinear
from graft_core.components.quant.spec import QuantSpec
from graft_core.loading.quant import CastLinear
from graft_core.loras import apply
from graft_core.loras.adapters import Adapter
from graft_core.loras.mapping import Placement, Planned
from graft_core.loras.targets import Target
from graft_worker.models import offload

DIM = 256
F32 = torch.float32
KINDS = ("fp8", "fp8_scaled", "int8", "int8_convrot")


def base() -> torch.Tensor:
    return torch.randn(DIM, DIM, generator=torch.Generator().manual_seed(3)) * 0.1


def net(kind: str) -> torch.nn.Module:
    w = base()
    if kind == "fp8":
        layer = CastLinear(DIM, DIM, True, compute_dtype=F32)
        layer.weight = torch.nn.Parameter(w.to(torch.float8_e4m3fn), requires_grad=False)
        layer.bias = torch.nn.Parameter(torch.zeros(DIM), requires_grad=False)
    else:
        if kind == "fp8_scaled":
            weight = Fp8ScaledWeight(QuantSpec("fp8_scaled"), (DIM, DIM), Fp8ScaledWeight.quantize(w))
        else:
            group = 256 if kind == "int8_convrot" else None
            weight = Int8Weight(int8_spec(group, "test"), (DIM, DIM), Int8Weight.quantize(w, convrot=group))
        layer = QuantLinear(DIM, DIM, True, weight, F32, device="cpu")
        layer.bias = torch.nn.Parameter(torch.zeros(DIM), requires_grad=False)
    out = torch.nn.Module()
    out.layer = layer
    return out.requires_grad_(False)


def factors(seed: int, rank: int = 4) -> dict[str, torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)
    return {"lora_down.weight": torch.randn(rank, DIM, generator=gen) * 0.03, "lora_up.weight": torch.randn(DIM, rank, generator=gen) * 0.03}


def lora(seed: int, strength: float = 1.0, *, side: bool = False, **more: torch.Tensor) -> apply.Patch:
    planned = Planned(f"l{seed}", Adapter("lora", {**factors(seed), **more}), [Placement(Target("unet", "layer", (DIM, DIM)), None)])
    return apply.Patch((f"lora {seed}", strength, side), [planned], strength, side, bake=not side)


def change(patch: apply.Patch) -> torch.Tensor:
    return patch.planned[0].adapter.delta() * patch.strength


def sync(module: torch.nn.Module, *patches: apply.Patch, hooks=None) -> None:
    apply.sync(module, {"unet": module}, list(patches), "net", hooks=hooks, host_copies=offload.host_copies)


def stored(module: torch.nn.Module) -> list[torch.Tensor]:
    owner, names = apply._bake_slots(module.layer)
    return [getattr(owner, n).detach().clone() for n in names]


def same(a: list[torch.Tensor], b: list[torch.Tensor]) -> bool:
    return all(torch.equal(x.reshape(-1).view(torch.uint8), y.reshape(-1).view(torch.uint8)) for x, y in zip(a, b, strict=True))


class BakeOnce(unittest.TestCase):
    def test_the_order_of_two_loras_does_not_matter(self):
        a, b = lora(1), lora(2, 0.7)
        for kind in KINDS:
            with self.subTest(kind):
                one, other = net(kind), net(kind)
                sync(one, a, b)
                sync(other, b, a)
                self.assertTrue(same(stored(one), stored(other)))

    def test_the_result_is_as_near_to_the_sum_as_one_rounding_gets(self):
        loras = [lora(n, 0.6) for n in range(1, 7)]
        for kind in KINDS:
            with self.subTest(kind):
                module = net(kind)
                want = apply.plain_weight(module.layer) + sum(change(p) for p in loras)
                sync(module, *loras)
                got = (apply.plain_weight(module.layer) - want).square().mean().sqrt()
                single = net(kind)
                sync(single, self.full(want - apply.plain_weight(single.layer)))
                once = (apply.plain_weight(single.layer) - want).square().mean().sqrt()
                self.assertLess(float(got), 1.02 * float(once))

    def full(self, delta: torch.Tensor) -> apply.Patch:
        planned = Planned("full", Adapter("diff", {"diff": delta}), [Placement(Target("unet", "layer", (DIM, DIM)), None)])
        return apply.Patch(("full", 1.0, False), [planned], 1.0, bake=True)

    def test_one_lora_is_rounded_as_it_always_was(self):
        patch, name = lora(1, 0.8), "unet.layer"
        for kind in KINDS:
            with self.subTest(kind):
                module = net(kind)
                new = apply.plain_weight(module.layer) + change(patch)
                if kind == "fp8":
                    want = [stochastic_downcast(new, torch.float8_e4m3fn, key=name)]
                elif kind == "fp8_scaled":
                    q, scale = quantize_fp8_scaled(new, stochastic=True, key=name)
                    want = [q, scale]
                else:
                    w = rotate(new, 256) if kind == "int8_convrot" else new
                    scale = (w.abs().amax(dim=1, keepdim=True) / 127.0).clamp_min(torch.finfo(F32).tiny)
                    noise = torch.rand(w.shape, generator=torch.Generator().manual_seed(key_seed(name)))
                    want = [(noise + w / scale).floor().clamp(-127, 127).to(torch.int8), scale]
                sync(module, patch)
                self.assertTrue(same(stored(module), [w.reshape(s.shape) for w, s in zip(want, stored(module))]))

    def test_a_lora_added_later_gives_what_both_at_once_give(self):
        a, b = lora(1), lora(2, 0.7, diff_b=torch.full((DIM,), 0.25))
        for kind in KINDS:
            with self.subTest(kind):
                module, both, plain = net(kind), net(kind), stored(net(kind))
                sync(module, a)
                sync(module, a, b)
                sync(both, a, b)
                self.assertTrue(same(stored(module), stored(both)))
                self.assertTrue(torch.equal(module.layer.bias, torch.full((DIM,), 0.7 * 0.25)))
                sync(module, a)
                alone = net(kind)
                sync(alone, a)
                self.assertTrue(same(stored(module), stored(alone)))
                sync(module)
                self.assertTrue(same(stored(module), plain))
                self.assertEqual(float(module.layer.bias.abs().sum()), 0.0)

    def test_the_parts_of_a_fused_layer_are_rounded_together(self):
        """A LoRA with an adapter for each third of the rows has one change of the weight."""
        rows = (100, 100, 56)
        parts, whole, at = [], torch.zeros(DIM, DIM), 0
        for i, n in enumerate(rows):
            t = factors(10 + i)
            t["lora_up.weight"] = t["lora_up.weight"][:n]
            parts.append(Planned(f"p{i}", Adapter("lora", t), [Placement(Target("unet", "layer", (DIM, DIM), into=(at, n)), None)]))
            whole[at : at + n] = t["lora_up.weight"] @ t["lora_down.weight"]
            at += n
        for kind in KINDS:
            with self.subTest(kind):
                module, single = net(kind), net(kind)
                sync(module, apply.Patch(("parts", 1.0, False), parts, 1.0, bake=True))
                sync(single, self.full(whole))
                self.assertTrue(same(stored(module), stored(single)))

    def test_a_side_path_over_a_bake_sees_the_baked_weight(self):
        """DoRA reads the weight it changes: what was baked before it is in it."""
        magnitude = base().norm(dim=1, keepdim=True) * 1.1
        over = lora(2, side=True, dora_scale=magnitude)
        x = torch.randn(2, DIM, generator=torch.Generator().manual_seed(9))
        for kind in KINDS:
            with self.subTest(kind):
                at_once, one_by_one = net(kind), net(kind)
                sync(at_once, lora(1), over)
                sync(one_by_one, lora(1))
                sync(one_by_one, lora(1), over)
                self.assertTrue(torch.equal(at_once.layer(x), one_by_one.layer(x)))

    def test_running_out_of_memory_between_two_leaves_no_half(self):
        a, b = lora(1), lora(2)
        for kind in KINDS:
            with self.subTest(kind):
                module, want, plain = net(kind), net(kind), stored(net(kind))
                sync(want, a, b)
                store, apply._store = apply._store, self.no_room
                try:
                    with self.assertRaises(torch.OutOfMemoryError):
                        sync(module, a, b)
                finally:
                    apply._store = store
                sync(module, a, b)
                self.assertTrue(same(stored(module), stored(want)))
                sync(module)
                self.assertTrue(same(stored(module), plain))

    @staticmethod
    def no_room(*_a) -> None:
        raise torch.OutOfMemoryError("CUDA out of memory.")


if __name__ == "__main__":
    unittest.main()
