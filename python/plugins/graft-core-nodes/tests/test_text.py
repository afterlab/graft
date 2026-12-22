"""One way to a text encoder and one to a language model, whatever runs them: the tiny models here go through the model manager on the
CPU and give what their own runtime gives."""

from __future__ import annotations

import logging
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import graft as g
import torch
from graft_worker.models import ModelManager
from safetensors.torch import save_file

import graft_core.text.nodes  # noqa: F401 - registers the loaders, as the worker does when it loads graft.core
from graft_core.toolkit import text

WIDTH, LAYERS = 64, 3


def filled(model: torch.nn.Module, seed: int) -> torch.nn.Module:
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in model.named_parameters():
            p.normal_(1.0 if "norm" in name else 0.0, 0.1, generator=generator)
    return model.to(torch.bfloat16).eval()


def qwen3(path: Path) -> Path:
    from transformers import Qwen3Config, Qwen3Model

    from graft_core.configs import load_config

    raw = {k: v for k, v in load_config("qwen3").items() if k not in ("architectures", "torch_dtype", "dtype", "transformers_version", "model_type",
                                                                      "max_window_layers", "sliding_window", "use_sliding_window", "layer_types")}
    raw.update(hidden_size=WIDTH, intermediate_size=128, num_hidden_layers=LAYERS, num_attention_heads=4, num_key_value_heads=2, head_dim=16)
    state = filled(Qwen3Model(Qwen3Config(**raw)), 1).state_dict()
    save_file({f"model.{k}": v.contiguous() for k, v in state.items()}, path)
    return path


def byt5(path: Path) -> Path:
    from transformers import T5Config, T5EncoderModel

    from graft_core.text.encoders.byt5 import RELEASE

    config = T5Config(**RELEASE, d_model=WIDTH, d_ff=96, d_kv=16, num_heads=4, num_layers=LAYERS, vocab_size=384, relative_attention_num_buckets=32)
    state = filled(T5EncoderModel(config), 2).state_dict()
    save_file({k: v.contiguous() for k, v in state.items() if k != "encoder.embed_tokens.weight"}, path)
    return path


class Text(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        folder = Path(tmp.name)
        patch = mock.patch.dict(os.environ, {"GRAFT_TE_CACHE_DIR": str(folder / "cache")})
        patch.start()
        cls.addClassCleanup(patch.stop)
        cls.qwen3, cls.byt5 = qwen3(folder / "qwen3.safetensors"), byt5(folder / "byt5.safetensors")
        cls.other = folder / "other.safetensors"
        save_file({"decoder.weight": torch.zeros(2, 2)}, cls.other)

    def setUp(self):
        self.tokens: list[int] = []
        self.ctx = SimpleNamespace(models=ModelManager(torch), log=logging.getLogger("test"), device=None, memory_mode="auto", oom_retry=False,
                                   resolve_model=lambda ref: ref.path, check_cancelled=lambda: None,
                                   progress=lambda step, total, activity, message=None: self.tokens.append(step))

    def ref(self, path: Path) -> g.ModelFileRef:
        return g.ModelFileRef(path=path, sha256=None, name=path.name, kind="text_encoder", arch=None)

    def test_what_a_file_is(self):
        got = [(i.family, i.subtype, i.layers, i.hidden, i.vocab, i.storage.lower()) for i in map(text.inspect_encoder, (self.qwen3, self.byt5))]
        self.assertEqual(got, [("qwen3", "qwen3_3l64", 3, 64, 151936, "bf16"), ("byt5", "byt5_3l64", 3, 64, 384, "bf16")])
        with self.assertRaises(text.NotAnEncoder):
            text.inspect_encoder(self.other)

    def test_there_is_one_not_an_encoder(self):
        from graft_core.text import encoders, registry

        self.assertIs(encoders.NotAnEncoder, registry.NotAnEncoder)
        self.assertIs(registry.NotAnEncoder, text.NotAnEncoder)

    def test_the_handle_says_what_will_run(self):
        decoder = text.load_text_encoder(self.ctx, self.ref(self.qwen3), arch="zimage", device="stream", weight_dtype="fp8_e4m3fn").descriptor
        wanted = {"loader": "graft_core.text_encoder", "arch": "zimage", "encoder": "qwen3", "subtype": "qwen3_3l64", "slot": "qwen", "layers": 2,
                  "storage": "fp8_e4m3fn", "dtype": "fp8_e4m3fn:L2", "compute_dtype": "bf16", "device": "gpu", "memory_mode": "sequential_offload",
                  "vision": "auto"}
        self.assertEqual({k: decoder.get(k) for k in wanted}, wanted)
        other = text.load_text_encoder(self.ctx, self.ref(self.byt5), arch="hunyuan_video15", expect=("byt5",)).descriptor
        wanted = {"loader": "graft_core.text_encoder_t3", "encoder": "byt5", "subtype": "byt5_3l64", "slot": "text", "layers": 3, "storage": "auto",
                  "dtype": "auto:L3", "device": "auto"}
        self.assertEqual({k: other.get(k) for k in wanted}, wanted)
        self.assertEqual({"vision", "mmproj", "memory_mode"} & set(other), set())

    def test_a_wrong_file_is_refused_by_name(self):
        with self.assertRaisesRegex(g.UserError, "other.safetensors is not a text encoder Graft knows; Z-Image needs a Qwen3-4B text encoder"):
            text.load_text_encoder(self.ctx, self.ref(self.other), arch="zimage")
        with self.assertRaisesRegex(g.UserError, "byt5.safetensors is a byT5 text encoder; Z-Image needs a Qwen3-4B text encoder"):
            text.load_text_encoder(self.ctx, self.ref(self.byt5), arch="zimage")
        with self.assertRaisesRegex(g.UserError, "which takes no vision file"):
            text.load_text_encoder(self.ctx, self.ref(self.byt5), arch="zimage", expect=("byt5",), mmproj=self.ref(self.other))

    def test_encode_with_runs_either_encoder(self):
        from graft_core.text import encoders, load, run

        taps = text.TapSpec(layers=(-1, 1), combine="concat")
        chat = text.Recipe(id="test.chat", version=1, render=text.chat("qwen3", enable_thinking=False), taps=taps, padding="right", max_length=48)
        plain = text.Recipe(id="test.plain", version=1, render=text.template("{}</s>"), taps=taps, max_length=48)
        prompts = ["a fox", "a (much longer:1.2) prompt of a fox"]
        for path, recipe, arch, expect, direct in (
            (self.qwen3, chat, "zimage", (), lambda: run.encode(load.load_file(self.qwen3), chat, prompts)),
            (self.byt5, plain, "hunyuan_video15", ("byt5",), lambda: encoders.encode(encoders.load(self.byt5), plain, prompts)),
        ):
            with self.subTest(path.stem):
                clip = text.load_text_encoder(self.ctx, self.ref(path), arch=arch, expect=expect, layers=LAYERS)
                got, want = text.encode_with(self.ctx, clip, recipe, prompts), direct()
                self.assertEqual(len(got.embeds), 2)
                for a, b in zip(got.embeds, want.embeds, strict=True):
                    self.assertEqual(a.shape[-1], 2 * WIDTH)
                    self.assertTrue(torch.equal(a, b))
                self.assertGreater(float(got.embeds[0].float().std()), 0.0)

    def test_an_encoder_without_eyes_refuses_pictures(self):
        clip = text.load_text_encoder(self.ctx, self.ref(self.byt5), arch="hunyuan_video15", expect=("byt5",))
        recipe = text.Recipe(id="test.plain", version=1, render=text.template("{}</s>"), taps=text.TapSpec(layers=(-1,)))
        with self.assertRaisesRegex(NotImplementedError, "byT5 takes no image inputs here"):
            text.encode_with(self.ctx, clip, recipe, ["a fox"], images=[torch.zeros(8, 8, 3)])

    def test_a_folder_of_shards_reads_as_its_one_file(self):
        """A Hugging Face folder (model-00001-of-00002.safetensors, ...) is the file it was cut from: what it is, its bytes, its encodings."""
        from safetensors.torch import load_file

        from graft_core.text.loader import encoder_bytes

        state = load_file(self.qwen3)
        keys = sorted(state)
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:  # the loaded encoder maps the shards (Windows)
            folder, twice = Path(tmp) / "qwen3-folder", Path(tmp) / "twice"
            half = len(keys) // 2
            for where, second in ((folder, keys[half:]), (twice, keys[:half])):
                where.mkdir()
                save_file({k: state[k] for k in keys[:half]}, where / "model-00001-of-00002.safetensors")
                save_file({k: state[k] for k in second}, where / "model-00002-of-00002.safetensors")
                (where / "config.json").write_text("{}", encoding="utf-8")
            one, cut = text.inspect_encoder(self.qwen3), text.inspect_encoder(folder)
            self.assertEqual((cut.family, cut.subtype, cut.layers, cut.prefix), (one.family, one.subtype, one.layers, one.prefix))
            sizes = sum(p.stat().st_size for p in folder.glob("*.safetensors"))
            self.assertEqual(encoder_bytes(folder, cut, LAYERS), encoder_bytes(self.qwen3, one, LAYERS) - self.qwen3.stat().st_size + sizes)
            recipe = text.Recipe(id="test.shards", version=1, render=text.template("{}"), taps=text.TapSpec(layers=(-1, 1), combine="concat"))
            got = [text.encode_with(self.ctx, text.load_text_encoder(self.ctx, self.ref(p), arch="zimage", layers=LAYERS), recipe, ["a fox"])
                   for p in (self.qwen3, folder)]
            self.assertTrue(torch.equal(got[0].embeds[0], got[1].embeds[0]))
            with self.assertRaisesRegex(ValueError, "is in two shards"):
                text.inspect_encoder(twice)

    def test_generate_text_takes_earlier_turns(self):
        """A worked example before the question (SANA-Video's rewriter): the model's chat template over every turn."""
        from graft_core.text import generate
        from graft_core.text.tokenize import tokenizer

        ids, _ = generate.prompt_ids(self.qwen3, None, "Be short.", "Name a colour.", [], False, history=[("Name a fruit.", "Pear.")])
        tok = tokenizer(text.inspect_encoder(self.qwen3).tokenizer)
        msgs = [{"role": "system", "content": "Be short."}, {"role": "user", "content": "Name a fruit."}, {"role": "assistant", "content": "Pear."},
                {"role": "user", "content": "Name a colour."}]
        want = tok(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False), add_special_tokens=False)["input_ids"]
        self.assertEqual(ids, list(want))
        self.assertIn(tok.convert_tokens_to_ids("<|im_start|>"), ids)
        with self.assertRaisesRegex(ValueError, "text only"):
            generate.prompt_ids(self.qwen3, None, None, "x", [torch.zeros(8, 8, 3)], None, history=[("a", "b")])

    def test_generate_text_is_the_answer_to_one_turn(self):
        from graft_core.text import generate
        from graft_core.text.nodes import load_llm_node

        llm = load_llm_node(self.ctx, file=self.ref(self.qwen3), weight_dtype="auto", device="auto")["llm"]
        sampling = {"greedy": True, "max_new_tokens": 5}
        grown: list[str] = []
        got = text.generate_text(self.ctx, llm, user="Name a colour.", system="Be short.", thinking=False, sampling=sampling, on_token=grown.append)
        module = text.load_llm(self.qwen3)
        ids = generate.chat_ids(module, "Name a colour.", system="Be short.", enable_thinking=False)
        self.assertEqual(got, generate.generate(module, ids, sampling))
        self.assertEqual("".join(grown), got)
        self.assertEqual(self.tokens[-1], 5)


if __name__ == "__main__":
    unittest.main()
