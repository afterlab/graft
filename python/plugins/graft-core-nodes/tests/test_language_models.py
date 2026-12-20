"""Language models in the form torch's 4-bit kernel reads: the same weights as in the GGUF file, and the same words."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import gguf
import numpy as np
import torch
from graft_core_dev.tiny import language_model as tiny

import graft_core.text.nodes  # noqa: F401 - registers the loaders, as the worker does when it loads graft.core
from graft_core.components.quant import QuantEmbedding, QuantLinear, build_weight, policy
from graft_core.components.quant.formats import int4
from graft_core.components.quant.formats.int4 import Int4Weight, pack, unpack
from graft_core.components.quant.formats.wxa8 import WxA8Weight
from graft_core.components.quant.spec import QuantSpec
from graft_core.loading import quant
from graft_core.text import generate
from graft_core.text.gguf import plan_for

CPU = torch.device("cpu")
CARD = policy.Capabilities("cuda", 8, 9)


def blocks(kind: str, rows: int, columns: int) -> np.ndarray:
    """Blocks of `kind` with sensible scales: from its writer, or random bits under fixed scales for types nobody writes in Python."""
    w = np.random.default_rng(3).normal(0, 0.05, (rows, columns)).astype(np.float32)
    t = gguf.GGMLQuantizationType[kind]
    if kind == "Q4_K":
        return tiny.q4_k(w)
    if kind in ("Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q8_0"):
        return gguf.quants.quantize(w, t)
    block, size = gguf.GGML_QUANT_SIZES[t]
    raw = np.random.default_rng(4).integers(0, 256, (rows * columns // block, size), dtype=np.uint8)
    small = np.array([1e-4], dtype=np.float16).view(np.uint8)
    for at in {"Q5_K": (0, 2), "Q6_K": (size - 2,), "Q3_K": (size - 2,), "IQ4_XS": (0,)}[kind]:
        raw[:, at:at + 2] = small
    return raw.reshape(rows, -1)


def off(got: torch.Tensor, want: torch.Tensor) -> float:
    return float((got.float() - want.float()).norm() / want.float().norm())


class Weights(unittest.TestCase):
    def test_the_tiles_are_the_ones_torch_packs(self):
        # Row 0 of torch._convert_weight_to_int4pack(codes, 2) on a card: columns 0, 8, 16, 24, 1, 9, ... from the lowest nibble up.
        for column, nibble in ((0, 0), (8, 1), (16, 2), (24, 3), (1, 4), (9, 5), (31, 31)):
            codes = torch.zeros(8, 32, dtype=torch.uint8)
            codes[0, column] = 15
            words = pack(codes).reshape(-1)[:4].to(torch.int64) & 0xFFFFFFFF
            self.assertEqual(sum(int(v) << (32 * i) for i, v in enumerate(words)), 15 << (4 * nibble))
        codes = torch.randint(0, 16, (24, 96), dtype=torch.uint8)
        self.assertEqual(tuple(pack(codes).shape), (3, 3, 32, 1))
        self.assertTrue(torch.equal(unpack(pack(codes)), codes))

    def test_every_type_keeps_its_values(self):
        for kind, limit in (("Q4_0", 0.003), ("Q4_1", 0.004), ("Q4_K", 0.004), ("Q8_0", 0.01), ("Q5_0", 0.01), ("Q5_K", 0.01), ("Q6_K", 0.01),
                            ("Q3_K", 0.01), ("IQ4_XS", 0.01)):
            with self.subTest(kind):
                t = gguf.GGMLQuantizationType[kind]
                raw = blocks(kind, 20, 512)  # 20 rows: the last tile is filled up
                want = torch.from_numpy(gguf.quants.dequantize(raw, t))
                four = kind.startswith("Q4")
                for small, group, most in ((int4.SMALL, 32, 1.51), (0, 32 if four else 128, 1.51 if four else 1.28)):  # bytes per weight: 24 rows are held
                    with mock.patch.object(int4, "SMALL", small):
                        got = Int4Weight.from_ggml(torch.from_numpy(raw), kind, *gguf.GGML_QUANT_SIZES[t], device=CPU, work=CPU)
                    self.assertEqual((got.spec.fmt, got.spec.group_size, tuple(got.shape)), ("int4" if four else "int4x2", group, (20, 512)))
                    self.assertLess(off(got.dense(torch.float32), want), limit)
                    self.assertLess(got.nbytes() / want.numel(), most / 2 if four else most)

    def test_the_kernel_and_the_unpacked_weight_agree(self):
        x = torch.randn(3, 5, 512, dtype=torch.bfloat16)
        for kind in ("Q4_K", "Q6_K"):
            t = gguf.GGMLQuantizationType[kind]
            weight = Int4Weight.from_ggml(torch.from_numpy(blocks(kind, 20, 512)), kind, *gguf.GGML_QUANT_SIZES[t], device=CPU, work=CPU)
            layer = QuantLinear(512, 20, True, weight, torch.bfloat16, device="cpu")
            layer.bias.data.normal_()
            want = layer(x)  # the processor has no such kernel: the weight is unpacked
            layer._routes[CPU] = policy.NATIVE
            calls = []
            with mock.patch.object(torch, "_weight_int4pack_mm", lambda *a: calls.append(a[0].shape) or tiny.kernel(*a)):
                few = layer(x)
                many = layer(x.repeat(40, 1, 1))
            self.assertEqual(calls, [(15, weight.weight.shape[1] * 32)])  # 600 tokens at once are not worth a call per token
            self.assertLess(off(few, want), 0.006)
            self.assertLess(off(many[:3], want), 0.006)

    def test_a_card_uses_the_kernel_and_the_processor_does_not(self):
        for fmt in ("int4", "int4x2"):
            spec = QuantSpec(fmt)
            self.assertEqual([policy.decide(spec, CARD), policy.decide(spec, CARD, "dequant"), policy.decide(spec, policy.Capabilities()),
                              policy.decide(spec, CARD, compute_dtype=torch.float32)], ["native", "dequant", "dequant", "dequant"])


class Repacking(unittest.TestCase):
    def where(self, free: int, repack=None) -> list[str]:
        seen: list[str] = []

        def note(device):
            seen.append(device.type)
            return repack(device) if repack else None

        with mock.patch.multiple(torch.cuda, is_available=lambda: True, mem_get_info=lambda: (free, 24 << 30), memory_reserved=lambda: 0,
                                 memory_allocated=lambda: 0):
            quant._on_the_card(note, "cpu")
        return seen

    def test_the_card_does_it_when_it_has_room(self):
        self.assertEqual(self.where(2 << 30), ["cuda"])
        self.assertEqual(self.where(900 << 20), ["cpu"])

        def full(device):
            if device.type == "cuda":
                raise torch.OutOfMemoryError("CUDA out of memory")

        self.assertEqual(self.where(2 << 30, full), ["cuda", "cpu"])

    def test_w4a8_is_decoded_there_and_the_result_stays_here(self):
        weight = build_weight(QuantSpec("w4a8", convrot=256, bits=4, group_size=16, codebook=True), WxA8Weight.quantize(torch.randn(96, 512) * 0.05))
        module = torch.nn.Sequential(torch.nn.Linear(512, 96, bias=False, device="meta"))
        asked = []

        def decode(self, device=None, *, work=None):
            asked.append(work.type)
            return plain(self, device)

        plain = WxA8Weight.decode_int8
        with mock.patch.multiple(torch.cuda, is_available=lambda: True, mem_get_info=lambda: (2 << 30, 24 << 30), memory_reserved=lambda: 0,
                                 memory_allocated=lambda: 0, current_device=lambda: 0,
                                 get_device_properties=lambda _d: SimpleNamespace(total_memory=24 << 30)), \
                mock.patch.object(quant, "_decode_caps", lambda _d: CARD), mock.patch.object(WxA8Weight, "decode_int8", decode):
            quant._swap_linears(module, {"0.weight": weight}, torch.bfloat16, quant.QuantReport())
        self.assertEqual(asked, ["cuda"])
        self.assertTrue(torch.equal(module[0].qweight.weight, weight.decode_int8().weight))


class Header(unittest.TestCase):
    def test_a_tokenizer_in_the_file_is_stepped_over(self):
        from graft_core.loading.gguf import open_gguf, read_gguf_header

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            path = Path(folder) / "model.gguf"
            w = gguf.GGUFWriter(str(path), arch="qwen35")
            w.add_block_count(3)
            w.add_token_list(["a", "", "\N{LATIN SMALL LETTER A WITH DIAERESIS}b", "<|im_end|>"] * 50)
            w.add_token_types([1, 2] * 100)
            w.add_token_scores([0.5] * 200)
            w.add_array("qwen35.one", [7])
            w.add_chat_template("{{ x }}")
            w.add_uint32("qwen35.last", 5)
            w.add_tensor("a.weight", np.arange(6, dtype=np.float32).reshape(2, 3))
            w.write_header_to_file()
            w.write_kv_data_to_file()
            w.write_tensors_to_file()
            w.close()
            tensors, meta = read_gguf_header(path)
            self.assertEqual(tensors, {"a.weight": ("F32", (2, 3))})
            self.assertEqual({k: v for k, v in meta.items() if not k.startswith("GGUF.")},
                             {"general.architecture": "qwen35", "qwen35.block_count": 3, "qwen35.one": [7], "tokenizer.chat_template": "{{ x }}", "qwen35.last": 5})
            self.assertTrue(torch.equal(open_gguf(path)["a.weight"], torch.arange(6.0).reshape(2, 3)))


class Model(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)  # the embedding table is a view of the file
        cls.addClassCleanup(tmp.cleanup)
        folder = Path(tmp.name)
        model = tiny.tiny_qwen35()
        cls.tied = tiny.write_gguf(folder / "tied.gguf", model, predict=True)
        cls.own = tiny.write_gguf(folder / "own.gguf", model, tied=False)
        cls.ids = torch.randint(0, 248000, (1, 40), generator=torch.Generator().manual_seed(5))

    @torch.inference_mode()
    def test_the_same_words_as_the_file_unpacked(self):
        for path in (self.tied, self.own):
            with self.subTest(path.stem):
                plain, fast = generate.load_llm(path), generate.load_llm(path, kernels=True)
                want, got = plain.step(self.ids, None), fast.step(self.ids, None)
                self.assertLess(off(got, want), 0.03)
                kinds = {m.spec.fmt for m in fast.modules() if isinstance(m, QuantLinear)}
                self.assertEqual(kinds, {"int4", "int4x2"})
                self.assertIsInstance(fast.lm_head, QuantLinear)  # also when the file has no output layer
                self.assertFalse(any(isinstance(m, QuantLinear) for m in plain.modules()))  # nodes run the file as before

    @torch.inference_mode()
    def test_writing_word_by_word_through_the_kernel(self):
        llm = generate.load_llm(self.tied, kernels=True)
        want = generate.generate_ids(llm, self.ids, {"greedy": True, "max_new_tokens": 8})
        for m in llm.modules():
            if isinstance(m, QuantLinear):
                m._routes[CPU] = policy.NATIVE
        with mock.patch.object(torch, "_weight_int4pack_mm", side_effect=tiny.kernel) as calls:
            got = generate.generate_ids(llm, self.ids, {"greedy": True, "max_new_tokens": 8})
        self.assertGreater(calls.call_count, 100)
        self.assertEqual(got, want)

    def test_the_table_stays_in_host_memory(self):
        llm = generate.load_llm(self.tied, kernels=True)
        table = llm.model.embed_tokens
        self.assertIsInstance(table, QuantEmbedding)
        self.assertTrue(table.host)
        self.assertNotIn("model.embed_tokens", {n.rpartition(".")[0] for n, _ in llm.named_buffers()})
        dense = generate.load_llm(self.tied).model.embed_tokens.weight
        self.assertTrue(torch.equal(table(self.ids), dense[self.ids]))

    def test_nothing_is_compiled_for_a_table_in_host_memory(self):
        llm = generate.load_llm(self.tied, kernels=True).set_fast(True)
        cache = type("StaticCache", (), {})()
        one = self.ids[:, :1]
        self.assertIs(llm._decode_call(one, cache, "cuda"), llm.model)
        plain = generate.load_llm(self.tied).set_fast(True)
        self.assertIsInstance(plain._decode_call(one, cache, "cuda"), generate._Compiled)

    def test_the_files_own_chat_template(self):
        llm = generate.load_llm(self.tied, kernels=True)
        self.assertEqual(llm.tokenizer.decode(generate.chat_ids(llm, "Hello", system="Be short.")), "[system] Be short.\n[user] Hello\n[assistant] ")
        self.assertIn("<|im_start|>", llm.tokenizer.decode(generate.chat_ids(generate.load_llm(self.tied), "Hello")))

    def test_the_prediction_block_is_left_out(self):
        plan = plan_for(self.tied)
        self.assertEqual(sorted(plan.ignored), ["blk.4.attn_norm.weight", "blk.4.attn_q.weight", "blk.4.nextn.eh_proj.weight"])
        self.assertEqual(generate.load_llm(self.tied, kernels=True).info.layers, 4)

    def test_a_load_can_be_given_up_between_layers(self):
        class Enough(Exception):
            pass

        calls = []
        generate.load_llm(self.tied, kernels=True, check=lambda: calls.append(1))
        self.assertGreater(len(calls), 20)

        def stop():
            calls.append(1)
            if len(calls) == 5:
                raise Enough

        calls.clear()
        with self.assertRaises(Enough):
            generate.load_llm(self.tied, kernels=True, check=stop)
        self.assertEqual(len(calls), 5)

    def test_the_27b_is_known_by_its_size(self):
        from graft_core.text.loader import RELEASES
        from graft_core.text.registry import SIZES

        self.assertEqual(SIZES["qwen3_5", 64, 5120], "27b")
        self.assertEqual(RELEASES["qwen35_27b"], ("qwen3_5", 64, 5120, 248320))
        self.assertIn("qwen35_27b", generate.UNTIED)


if __name__ == "__main__":
    unittest.main()
