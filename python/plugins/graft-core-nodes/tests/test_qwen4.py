"""Qwen4 in the worker: the GGUF file mapped to transformers' model, our expert layer in place of its experts, the n-gram table read on the
processor, and the same next tokens as transformers' own model on a tiny random Qwen4."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch
from graft_core_dev.tiny import language_model as tiny

from graft_core.components.quant.experts import RoutedExperts
from graft_core.loading.gguf import dequantize
from graft_core.text.generate import load_llm
from graft_core.text.gguf import plan_for, read_quant_state
from graft_core.text.registry import inspect


def reference(model: torch.nn.Module, path: Path) -> tuple[torch.nn.Module, torch.Tensor]:
    """`model` with the weights the file holds, as transformers holds them (the experts' gate and up joined), and the file's output layer."""
    state = {k.removeprefix("model."): dequantize(v, torch.float32) for k, v in read_quant_state(path).items()}
    head = state.pop("lm_head.weight")
    for i in range(model.config.num_hidden_layers):
        e = f"layers.{i}.mlp.experts."
        state[e + "gate_up_proj"] = torch.cat([state.pop(e + "gate_proj"), state.pop(e + "up_proj")], dim=1)
    own = model.state_dict()
    model.load_state_dict({k: state.get(k, own[k]).to(own[k].dtype) for k in own})
    return model, head.to(torch.bfloat16)


def decisive(model: torch.nn.Module) -> torch.nn.Module:
    """Routers that choose clearly, so that a rounding in the last place picks the same experts."""
    with torch.no_grad():
        for layer in model.layers:
            layer.mlp.gate.weight.mul_(8)
    return model


class Qwen4(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)  # Windows keeps a mapped file
        cls.root = Path(cls.dir.name)
        cls.ids = torch.randint(0, 500, (1, 24), generator=torch.Generator().manual_seed(1))

    @classmethod
    def tearDownClass(cls):
        cls.dir.cleanup()

    def test_the_file_is_recognised(self):
        path = tiny.write_qwen4(self.root / "seen.gguf", tiny.tiny_qwen4())
        info = inspect(path)
        self.assertEqual((info.family, info.layers, info.hidden), ("qwen4_moe", 4, 64))
        extra = info.meta["qwen4"]
        self.assertEqual((extra["num_experts"], extra["num_experts_per_tok"], extra["ple_layer_ids"]), (8, 2, [2]))
        plan = plan_for(path)
        self.assertFalse([name for name in plan.ignored if not name.startswith("blk.4.")], "only the prediction block is left out")
        self.assertTrue(any(name.startswith("blk.4.") for name in plan.ignored))

    def test_an_exact_file_is_transformers_model(self):
        model = tiny.tiny_qwen4()
        path = tiny.write_qwen4(self.root / "exact.gguf", model, exact=True)
        llm = load_llm(path, kernels=False)
        with torch.inference_mode():
            ours = llm.model(input_ids=self.ids).last_hidden_state
            theirs = model(input_ids=self.ids).last_hidden_state
        self.assertTrue(torch.equal(ours, theirs))
        experts = llm.model.layers[0].mlp.experts
        self.assertIsInstance(experts, RoutedExperts)
        table = llm.model.layers[1].ple.ple_embedding.ngram_embedding
        self.assertFalse(any(t is table.weight for t in llm.model.parameters()), "the n-gram table is no weight of the model")
        self.assertFalse(any(name.endswith("ngram_embedding.weight") for name, _ in llm.model.named_buffers()))

    def test_the_same_next_tokens_as_transformers(self):
        model = decisive(tiny.tiny_qwen4(seed=2, vocab_size=512, eos_token_id=500))  # few words: clear choices
        path = tiny.write_qwen4(self.root / "q4.gguf", model)
        theirs, head = reference(model, path)
        llm = load_llm(path, kernels=True)
        experts = llm.model.layers[0].mlp.experts
        self.assertTrue(experts.blocks, "the experts are in the kernel's form")
        ids = self.ids[:, :12]
        mine, want = ids, ids
        with torch.inference_mode():
            for _ in range(8):
                step = llm.lm_head(llm.model(input_ids=mine).last_hidden_state[:, -1:]).argmax(-1)
                mine = torch.cat([mine, step], 1)
                ref = torch.nn.functional.linear(theirs(input_ids=want).last_hidden_state[:, -1:], head).argmax(-1)
                want = torch.cat([want, ref], 1)
        self.assertEqual(mine.tolist(), want.tolist())


@unittest.skipUnless(torch.cuda.is_available(), "the cache of experts is on a card")
class Cache(unittest.TestCase):
    def test_a_small_cache_writes_what_a_whole_one_writes(self):
        tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        llm = load_llm(tiny.write_qwen4(root / "c.gguf", tiny.tiny_qwen4(seed=4)), kernels=True)
        llm.model.to("cuda")
        ids = torch.randint(0, 248000, (1, 30), generator=torch.Generator().manual_seed(6)).cuda()
        seen = {}
        with torch.inference_mode():
            for slots in (8, 3, 2):
                for layer in llm.model.layers:
                    layer.mlp.experts.set_slots(slots)
                    layer.mlp.experts._drop()
                    layer.mlp.experts.misses = 0
                whole = llm.model(input_ids=ids).last_hidden_state
                cache = __import__("transformers").DynamicCache(config=llm.model.config)
                steps = torch.cat([llm.model(input_ids=ids[:, i:i + 1], cache=cache, use_cache=True).last_hidden_state for i in range(30)], 1)
                seen[slots] = (whole, steps, sum(layer.mlp.experts.misses for layer in llm.model.layers))
        self.assertEqual(seen[8][2], 0)
        for slots in (3, 2):
            self.assertGreater(seen[slots][2], 0)
            self.assertTrue(torch.equal(seen[slots][0], seen[8][0]) and torch.equal(seen[slots][1], seen[8][1]), slots)
        llm.model.to("cpu")
        self.assertEqual({len(layer.mlp.experts.owner) for layer in llm.model.layers}, {0}, "off the card the cache is gone")


class Experts(unittest.TestCase):
    def setUp(self):
        self.model = tiny.tiny_qwen4(seed=3)
        tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def layer(self, kernels: bool) -> RoutedExperts:
        path = tiny.write_qwen4(self.root / f"e-{kernels}.gguf", self.model)  # Windows cannot write over a mapped file
        self.model = reference(self.model, path)[0]
        return load_llm(path, kernels=kernels).model.layers[0].mlp.experts

    def test_one_token_and_many_are_transformers_experts(self):
        for kernels in (False, True):
            ours, theirs = self.layer(kernels), self.model.layers[0].mlp.experts
            x = torch.randn(9, 64, generator=torch.Generator().manual_seed(4)).to(torch.bfloat16)
            index = torch.tensor([[0, 3], [3, 5], [1, 2], [7, 0], [6, 4], [3, 0], [5, 5 - 4], [2, 6], [0, 7]])
            weights = torch.rand(9, 2, generator=torch.Generator().manual_seed(5)).to(torch.bfloat16)
            with torch.inference_mode():
                want = theirs(x, index, weights).float()
                many = ours(x, index, weights).float()
                one = torch.cat([ours(x[i:i + 1], index[i:i + 1], weights[i:i + 1]) for i in range(9)]).float()
            scale = want.abs().max()
            self.assertLess(float((many - want).abs().max() / scale), 0.02, kernels)
            self.assertLess(float((one - want).abs().max() / scale), 0.02, kernels)
