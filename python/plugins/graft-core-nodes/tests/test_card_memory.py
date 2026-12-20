"""Running out of memory is never taken for a missing ability, and the sampler plans for what a call really holds."""

from __future__ import annotations

import os
import unittest
from types import SimpleNamespace
from unittest import mock

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import torch

from graft_core.components import attention
from graft_core.components.quant import build_weight, linear, native, policy
from graft_core.components.quant.formats import WEIGHT_CLASSES
from graft_core.components.quant.spec import QuantSpec
from graft_core.family.registry import find_family
from graft_core.sampling.ext.compile import regional
from graft_core.text import generate

GB = 10**9
CPU = torch.device("cpu")
OOM = torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 256.00 MiB.")
PLAIN = RuntimeError("CUDA error: out of memory")  # what the CUDA runtime and libraries raise


def int8_layer(fmt: str = "int8_convrot", rows: int = 96, cols: int = 512) -> linear.QuantLinear:
    convrot = 256 if fmt == "int8_convrot" else None
    torch.manual_seed(0)
    weight = build_weight(QuantSpec(fmt, convrot=convrot, bits=8),
                          WEIGHT_CLASSES[fmt].quantize(torch.randn(rows, cols) * 0.05, **({"convrot": convrot} if convrot else {})))
    layer = linear.QuantLinear(cols, rows, False, weight, torch.float32, device="cpu")
    layer._routes[CPU] = policy.NATIVE
    return layer


class Int8Linear(unittest.TestCase):
    def test_short_memory_runs_fewer_tokens_at_once(self):
        """A card with room for 300 tokens at a time: the same numbers on the native path, no dequantised weight."""
        for fmt in ("int8_convrot", "int8_rowwise"):
            layer, x, whole = int8_layer(fmt), torch.randn(2, 1000, 512), native.int8_linear
            want = layer(x)

            def small(part, *rest, **kw):
                if part.reshape(-1, 512).shape[0] > 300:
                    raise OOM
                return whole(part, *rest, **kw)

            policy.reset_counts()
            with self.subTest(fmt), mock.patch.object(native, "int8_linear", small):
                for _run in range(2):
                    self.assertTrue(torch.equal(layer(x), want))
                self.assertEqual(set(policy.call_counts()), {f"{fmt}/native"})

    def test_out_of_memory_goes_to_the_memory_manager(self):
        for error in (OOM, PLAIN):
            layer, x = int8_layer(), torch.randn(1, 40, 512)
            policy.reset_counts()
            with self.subTest(str(error)):
                with mock.patch.object(native, "int8_linear", side_effect=error), self.assertRaises(RuntimeError) as caught:
                    layer(x)
                self.assertIs(caught.exception, error)
                layer(x)  # with memory again: native
                self.assertEqual(policy.call_counts(), {"int8_convrot/native": 1})

    def test_a_refused_kernel_still_dequantises(self):
        layer, x = int8_layer(), torch.randn(1, 40, 512)
        want = layer(x)
        with mock.patch.object(native, "int8_linear", side_effect=RuntimeError("not implemented for this shape")):
            self.assertLess(float((layer(x) - want).norm() / want.norm()), 0.03)

    def test_the_matmul_holds_its_result_twice_not_three_times(self):
        """What a call needs beside its output is what `matmul_bytes` plans for."""
        layer = int8_layer("int8_rowwise", rows=4096, cols=64)
        x, peak = torch.randn(512, 64), 0
        from torch.utils._python_dispatch import TorchDispatchMode
        import weakref

        live: dict[int, int] = {}

        class Count(TorchDispatchMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                nonlocal peak
                out = func(*args, **(kwargs or {}))
                for t in out if isinstance(out, (tuple, list)) else (out,):
                    if isinstance(t, torch.Tensor):
                        s = t.untyped_storage()
                        key = s.data_ptr()
                        if key not in live:
                            live[key] = s.nbytes()
                            weakref.finalize(s, live.pop, key, None)
                            peak = max(peak, sum(live.values()))
                return out

        with Count():
            native.int8_linear(x, layer.qweight.weight, layer.qweight.weight_scale, None, torch.bfloat16)
        result = 512 * 4096 * 4
        self.assertLess(peak, 2.6 * result)


class Remembered(unittest.TestCase):
    """The places that remember a failure for the life of the worker or of the model."""

    def test_compiled_blocks(self):
        block = torch.nn.Linear(4, 4)
        wrapped = RuntimeError("backend='inductor' raised:")  # torch.compile wraps what a block raised
        wrapped.__cause__ = OOM
        for error in (OOM, PLAIN, wrapped):
            run = regional._Run()
            with self.subTest(str(error)), mock.patch.object(regional, "_failed", set()) as failed, \
                    mock.patch.object(regional, "_compiled_forward", lambda cls, spec: mock.Mock(side_effect=error)):
                with self.assertRaises(RuntimeError):
                    regional._wrap(block, regional.Spec("blocks"), run, False)(torch.ones(1, 4))
                self.assertEqual((failed, run.fallbacks), (set(), 0))

    def test_compiled_decode_step(self):
        step = generate._Compiled(torch.nn.Identity())
        for error in (OOM, PLAIN):
            step.fn = mock.Mock(side_effect=error)
            with self.subTest(str(error)), self.assertRaises(RuntimeError):
                step(x=1)
            self.assertFalse(step.broken)

    def test_static_cache(self):
        llm = SimpleNamespace(static=True, cache_len=8, _look=None, model=SimpleNamespace(config=None))
        with mock.patch.object(generate, "module_device", lambda _m: torch.device("cuda")), \
                mock.patch("transformers.StaticCache", side_effect=OOM), self.assertRaises(torch.OutOfMemoryError):
            generate.LLM.new_cache(llm)
        self.assertTrue(llm.static)

    def test_attention_backend(self):
        q = torch.ones(1, 1, 2, 4)
        for error in (OOM, PLAIN):
            with self.subTest(str(error)), self.assertRaises(RuntimeError):
                attention._guarded("sage", mock.Mock(side_effect=error), q, q, q, False, None)


class Estimates(unittest.TestCase):
    def test_qwen_image_21_counts_pictures_and_the_kv_cache(self):
        family, shape = find_family("qwen_image21"), (1, 64, 64, 64)
        plain = {"call": {"prompts": [{"text": 40, "references": []}]}}
        edit = {"call": {"prompts": [{"text": 3100, "references": [[64, 64]] * 3}]}}
        cache = 32 * 2 * 4096 * 2 * 3 * 64 * 64  # keys and values of three pictures in every block
        self.assertGreater(family.activation(shape, 1, edit), family.activation(shape, 1, plain) + cache)
        self.assertLess(family.activation(shape, 1, {**edit, "kv_cache": False}), family.activation(shape, 1, edit) - cache)
        self.assertLess(family.activation(shape, 1, plain), 0.6 * GB)  # a plain call is not planned larger than before

    def test_wan_22_5b_counts_the_time_per_token(self):
        """A start picture gives every token a model time of its own: six float32 modulation rows per token, twice."""
        shape, net = (1, 48, 21, 44, 80), {"dim": 3072, "ffn_dim": 14336, "model_type": "ti2v"}
        family, rows = find_family("wan22"), 2 * 21 * 22 * 40 * 6 * 3072 * 4
        plain = family.activation(shape, 1, net)
        self.assertEqual(family.activation(shape, 1, {**net, "call": {"prompts": [], "masked": True}}), plain + rows)
        self.assertEqual(family.activation(shape, 1, {**net, "call": {"prompts": [], "masked": False}}), plain)

    def test_the_sampler_says_what_it_calls_with(self):
        import graft as g

        from graft_core.conditioning import references
        from graft_core.sampling.run import with_call

        cond = g.ConditioningValue(arch="qwen_image21", entries=[g.CondEntry(cross_attn=torch.zeros(1, 7, 8), pooled=None, extras={})])
        edit = references.add(cond, torch.zeros(1, 64, 6, 4))
        call = with_call({"arch": "qwen_image21"}, edit.entries, cond.entries, 4.0, False)["call"]
        self.assertEqual(call, {"prompts": [{"text": 7, "references": [[6, 4]]}, {"text": 7, "references": []}], "masked": False})
        self.assertEqual(len(with_call({}, edit.entries, cond.entries, 1.0, True)["call"]["prompts"]), 1)  # no CFG: one side runs

    def test_the_kv_cache_is_left_out_when_it_does_not_fit(self):
        """Three pictures of 1024x1024 put 6.5 GB in the KV cache: a small card reads them again in every step instead."""
        from graft_core.sampling.run import call_bytes, fitting_cache

        family, shape = find_family("qwen_image21"), (1, 64, 64, 64)
        edit = {"call": {"prompts": [{"text": 3100, "references": [[64, 64]] * 3}]}}

        def run(room: int, retry: bool = False, call: dict = edit) -> dict:
            ctx = SimpleNamespace(models=SimpleNamespace(fits=lambda n, *_: n <= room), log=mock.Mock(), oom_retry=retry)
            return fitting_cache(ctx, family, shape, call)

        self.assertIs(run(20 * GB), edit)
        for small in (run(7 * GB), run(20 * GB, retry=True)):
            self.assertEqual(small, {**edit, "kv_cache": False})
        self.assertLess(call_bytes(family, shape, run(7 * GB)), 4 * GB)
        off = {**edit, "kv_cache": False}
        self.assertIs(run(1 * GB, call=off), off)
        sdxl = {"arch": "sdxl"}
        self.assertIs(fitting_cache(SimpleNamespace(models=SimpleNamespace(fits=lambda *_: False), log=mock.Mock()), find_family("sdxl"), (1, 4, 128, 128), sdxl), sdxl)

    def test_a_network_beside_a_call_that_takes_the_card_streams(self):
        from graft_core.loading.memory import streamed_when_tight

        def modes(workspace: int, descriptor: dict, mode: str | None = None, task: str = "auto") -> list[str]:
            seen: list[str] = []
            models = SimpleNamespace(fits=lambda n, *_: n <= 7 * GB, begin_task=lambda m, escalate=False: seen.append(m))
            with streamed_when_tight(SimpleNamespace(models=models, memory_mode=task, oom_retry=False), descriptor, mode, workspace):
                pass
            return seen

        self.assertEqual(modes(9 * GB, {}), ["sequential_offload", "auto"])
        for unchanged in (modes(5 * GB, {}), modes(0, {}), modes(9 * GB, {"quantize": "nf4"}), modes(9 * GB, {}, mode="gpu"), modes(9 * GB, {}, task="gpu")):
            self.assertEqual(unchanged, [])

    def test_a_clip_runs_one_entry_per_call_on_every_card(self):
        from graft_core.sampling.run import cfg_batch

        wan, net = find_family("wan22"), {"dim": 3072, "ffn_dim": 14336, "model_type": "ti2v"}
        for free in (6 * GB, 24 * GB, 96 * GB):
            self.assertEqual(cfg_batch(wan, (1, 48, 21, 44, 80), net, CPU, free), 1)
        self.assertEqual(cfg_batch(wan, (1, 48, 1, 44, 80), net, CPU, 96 * GB), 4)  # a still picture
        self.assertEqual(cfg_batch(find_family("sdxl"), (1, 4, 128, 128), {}, CPU, 96 * GB), 4)

    def test_int8_matmuls_are_planned(self):
        from graft_core.components import quant

        wide = int8_layer("int8_rowwise", rows=24576, cols=64)
        with mock.patch.object(torch.cuda, "is_available", lambda: True), mock.patch.object(policy, "capabilities", lambda _d: policy.Capabilities("cuda", 8, 9)):
            got = quant.matmul_bytes(torch.nn.Sequential(wide, torch.nn.Linear(4, 4)))
        self.assertGreater(got, 2 * 250 * 2**20)
        self.assertLess(got, 700 * 2**20)
        self.assertEqual(quant.matmul_bytes(torch.nn.Linear(4, 4)), 0)


class LoraBesideStreamedBlocks(unittest.TestCase):
    """A LoRA beside quantised layers stayed on the card after its first use. With an 8 GB one (the H3 refiner) the card filled up block by
    block, whatever was streamed."""

    def run_steps(self, spare: int | None) -> tuple[torch.Tensor, int, int]:
        """(the result of two steps, the most blocks whose LoRA was on the card at once, the streamed blocks)"""
        from graft_core.loras import apply
        from graft_core.loras.adapters import Adapter
        from graft_core.loras.mapping import Placement, Planned
        from graft_core.loras.targets import Target
        from graft_worker.models import offload

        torch.manual_seed(0)
        net = torch.nn.Sequential(*(torch.nn.Linear(256, 256, bias=False) for _ in range(8)))
        planned = [Planned(f"{i}", Adapter("lora", {"lora_down.weight": torch.randn(4, 256), "lora_up.weight": torch.randn(256, 4)}),
                           [Placement(Target("net", f"{i}", (256, 256)), None)]) for i in range(8)]
        s = offload.install(torch, net, "cpu", available=4 * 256 * 256 * 4)
        s.spare = spare
        apply.sync(net, {"net": net}, [apply.Patch(("lora",), planned, 0.01, side=True)], "net", hooks=s, host_copies=lambda _m: {})
        state, most = getattr(net, apply.STATE_ATTR), []
        held = lambda: sum(any(c.copies for c in cached) for cached in state.side.values())  # noqa: E731
        for layer in net:
            layer.register_forward_hook(lambda *_a: most.append(held()))
        x = torch.ones(1, 256)
        with torch.inference_mode():
            for _ in range(2):
                x = net(x)
        streamed = len(state.side)
        apply.sync(net, {"net": net}, [], "net", hooks=s, host_copies=lambda _m: {})
        self.assertEqual((s.on_upload, state.side), ([], {}))
        s.remove()
        return x, max(most), streamed

    def test_it_leaves_with_its_block_when_it_does_not_fit(self):
        want, held, streamed = self.run_steps(None)
        self.assertGreater(streamed, 3)
        self.assertEqual(held, streamed)  # as before: every one stays
        size = streamed * 2 * 2 * 4 * 256
        roomy, held, _n = self.run_steps(size)
        self.assertEqual(held, streamed)
        tight, held, _n = self.run_steps(size - 1)
        self.assertEqual(held, 1)
        self.assertTrue(torch.equal(want, roomy) and torch.equal(want, tight))


    def test_it_leaves_with_the_model(self):
        """After a run 2 GB of the LoRA stayed on the card without its model, and the decode that followed ran out of memory."""
        from graft_core.loras import apply
        from graft_core.loras.adapters import Adapter
        from graft_core.loras.mapping import Placement, Planned
        from graft_core.loras.targets import Target
        from graft_worker.models import ModelManager, SimulatedBackend

        for level in ("gpu", "sequential_offload"):
            with self.subTest(level), torch.inference_mode():
                models = ModelManager(torch, backend=SimulatedBackend(24 * GB))
                e = models.get("net", load=lambda: torch.nn.Sequential(*(torch.nn.Linear(256, 256) for _ in range(4))), bytes_hint=1 << 20)
                planned = [Planned(f"{i}", Adapter("lora", {"lora_down.weight": torch.randn(4, 256), "lora_up.weight": torch.randn(256, 4)}),
                                   [Placement(Target("net", f"{i}", (256, 256)), None)]) for i in range(4)]
                models.begin_task(level)
                with models.use(e):
                    apply.sync(e.module, {"net": e.module}, [apply.Patch(("lora",), planned, 0.1, side=True)], "net", hooks=e.hooks, host_copies=models.host_copies)
                    want = e.module(torch.ones(1, 256))
                    state = getattr(e.module, apply.STATE_ATTR)
                    self.assertTrue(all(c.copies for c in state.cached))
                models.free_vram("offload")
                self.assertEqual([c.copies for c in state.cached], [{}] * 4)
                with models.use(e):
                    apply.sync(e.module, {"net": e.module}, [apply.Patch(("lora",), planned, 0.1, side=True)], "net", hooks=e.hooks, host_copies=models.host_copies)
                    self.assertTrue(torch.equal(e.module(torch.ones(1, 256)), want))


class MiniMaxLongSequence(unittest.TestCase):
    """H3 at 2560x1440: 134,000 rows took 21 GB beside the weights, 28 with every row's modulation held through the block."""

    def setUp(self):
        from graft_core.families.minimax_dit import network

        self.network = network
        torch.manual_seed(0)
        cfg = network.NetConfig(layers=2, hidden=32, heads=2, head_dim=128, mlp_hidden=48, refiner_layers=1, text_dim=8, table_points=5, audio_dim=32)
        self.net = network.MiniMaxDiT(cfg).double().eval()
        self.net.compute_dtype = torch.float64
        for p in self.net.parameters():
            torch.nn.init.normal_(p, std=0.1)

    def call(self):
        rows, text, audio = torch.randn(1, 40, 96, dtype=torch.float64), torch.randn(1, 3, 8, dtype=torch.float64), torch.randn(1, 4, 32, dtype=torch.float64)
        n = 3 + 4 + 40
        tags = torch.tensor([1] * 3 + [2] * 4 + [0] * 40)
        return lambda: self.net(rows, text, torch.tensor([0.2, 0.7]), (tags == 2).long(), tags, torch.arange(3 * n).reshape(n, 3).double(), out_rows=40, audio=audio)

    def test_pieces_give_the_whole_result(self):
        run, seen = self.call(), []
        self.net.blocks[0].mlp.fc1.register_forward_hook(lambda _m, a, _o: seen.append(a[0].shape[1]))
        with torch.inference_mode():
            whole = run()
            with mock.patch.multiple(self.network, LONG_ROWS=20, PIECE_ROWS=15):
                parts = run()
        self.assertEqual(seen, [47, 15, 15, 15, 2])
        for a, b in zip(whole, parts):
            self.assertTrue(torch.allclose(a, b, rtol=0, atol=1e-5))  # the heads run in float32

    def test_the_estimate_knows_the_pieces(self):
        family, net = find_family("h3"), {}
        short, long = family.activation((1, 24, 37, 48, 84), 1, net), family.activation((1, 24, 37, 90, 160), 1, net)
        self.assertEqual(short, 12534939648)  # as before: a run that fits is planned the same
        self.assertTrue(12.7 * GB < long < 17 * GB, long)  # 12.7 GB measured


class WanVae(unittest.TestCase):
    """The same file whatever memory is free: a clip always runs one latent frame at a time."""

    def setUp(self):
        from graft_core.components.vae import wan

        self.wan = wan
        torch.manual_seed(0)
        cfg = wan.WanVaeConfig(z_dim=16, enc_dim=8, dec_dim=8, dim_mult=(1, 2, 4, 4), num_res_blocks=1, temporal_down=(False, True, True),
                               in_channels=3, out_channels=3, kt=3, residual=False, has_encoder=True)
        self.vae = wan.WanVAE(cfg).eval()

    def test_the_chunk_does_not_depend_on_the_card(self):
        for free in (None, 10**12, 10**7):
            with self.subTest(free), mock.patch.object(self.wan.tiling, "device_budget", lambda *_a, free=free: free):
                kw = {"height": 60, "width": 104, "tile": None, "overlap": 0, "memory_mode": None}
                self.assertEqual(self.wan._plan(self.vae, decode=True, frames=9, **kw).step, 1)
                self.assertEqual(self.wan._plan(self.vae, decode=False, frames=33, **kw).step, 4)
                self.assertEqual(self.wan._plan(self.vae, decode=True, frames=9, chunk=4, **kw).step, 4)  # when asked for

    def test_the_decode_with_alpha_asks_for_its_room(self):
        """Without it the sampler's model stayed on an 8 GB card and a 1024x1024 picture was decoded in tiles."""
        import graft as g

        from graft_core.components.vae import nodes

        asked = []

        def use(*_entries, workspace=0):
            asked.append(workspace)
            raise StopIteration

        vae = g.ModelHandle(descriptor={"vae": "qwen21", "image_channels": 4, "latent_channels": 16}, key="vae", arch="qwen_image21")
        models = SimpleNamespace(materialize=lambda _h: SimpleNamespace(module=self.vae), use=use)
        latent = g.LatentValue(samples=torch.zeros(1, 16, 64, 64), arch="qwen_image21")
        with mock.patch.object(nodes, "_rgba_vae"), self.assertRaises(StopIteration):
            nodes.vae_decode_alpha(SimpleNamespace(models=models), vae=vae, latent=latent)
        self.assertEqual(asked, [self.wan.workspace((1, 16, 64, 64), self.vae)])
        self.assertGreater(asked[0], 0)

    def test_chunks_are_exact(self):
        z, vae = torch.randn(1, 16, 5, 4, 4, dtype=torch.float64), self.vae.double()
        outs = []
        for step in (1, 4):
            cache = self.wan.FeatCache()
            with torch.inference_mode():
                outs.append(torch.cat([y for *_, y in self.wan.tiling.causal_run(
                    lambda a, b, cache=cache: vae.decode_chunk(z[:, :, a:b], cache, a == 0), cache, self.wan.tiling.causal_chunks(5, step))], 2))
        self.assertLess(float((outs[0] - outs[1]).abs().max()), 1e-12)


if __name__ == "__main__":
    unittest.main()
