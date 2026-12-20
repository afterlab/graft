"""A text encoder of the wrong kind is refused with a message that names its kind and the needed one.

The files are headers with the tensors that tell the encoders apart (no weights). Run in a worker environment:
`python -m unittest discover -s python/graft-worker/tests`."""

from __future__ import annotations

import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

PLUGINS = Path(__file__).parents[2] / "plugins"
for pack in ("graft-core-nodes", "graft-flux2", "graft-ltx", "graft-hunyuan-video", "graft-music"):
    sys.path.insert(0, str(PLUGINS / pack / "src"))

import graft as g
from graft_core.families.wan import nodes as wan
from graft_core.flux import nodes as flux
from graft_core.text import kinds, loader
from graft_core.text import nodes as text

T5 = "encoder.block.{}.layer.0.SelfAttention."


def t5(vocab: int, *, umt5: bool) -> dict[str, list[int]]:
    bias = "relative_attention_bias.weight"
    out = {"shared.weight": [vocab, 4096], T5.format(0) + "q.weight": [4096, 4096], T5.format(0) + "k.weight": [4096, 4096],
           T5.format(0) + bias: [32, 64], "encoder.block.0.layer.1.DenseReluDense.wi_0.weight": [10240, 4096],
           "encoder.block.0.layer.1.DenseReluDense.wo.weight": [4096, 10240], "encoder.final_layer_norm.weight": [4096]}
    return {**out, T5.format(1) + "q.weight": [4096, 4096], **({T5.format(1) + bias: [32, 64]} if umt5 else {})}


def qwen3(layers: int, hidden: int) -> dict[str, list[int]]:
    out = {"model.embed_tokens.weight": [151936, hidden], "model.norm.weight": [hidden]}
    for i in range(layers):
        p = f"model.layers.{i}."
        out |= {p + "input_layernorm.weight": [hidden], p + "self_attn.q_norm.weight": [128], p + "self_attn.k_norm.weight": [128],
                p + "self_attn.q_proj.weight": [4096, hidden], p + "self_attn.k_proj.weight": [1024, hidden],
                p + "mlp.gate_proj.weight": [9728, hidden]}
    return out


def clip(hidden: int) -> dict[str, list[int]]:
    return {"text_model.embeddings.token_embedding.weight": [49408, hidden],
            "text_model.encoder.layers.0.self_attn.q_proj.weight": [hidden, hidden]}


FILES = {
    "clip_l": clip(768), "clip_g": clip(1280), "t5xxl": t5(32128, umt5=False), "umt5_xxl": t5(256384, umt5=True),
    "qwen3_4b": qwen3(36, 2560), "qwen3_8b": qwen3(36, 4096), "vae": {"decoder.conv_in.weight": [512, 16, 3, 3]},
}


class Kinds(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.dir = Path(tmp.name)
        for name, shapes in FILES.items():
            at, header = 0, {}
            for key, shape in shapes.items():
                size = 2
                for d in shape:
                    size *= d
                header[key] = {"dtype": "BF16", "shape": shape, "data_offsets": [at, at + size]}
                at += size
            raw = json.dumps(header).encode()
            with open(cls.path(name), "wb") as f:
                f.write(struct.pack("<Q", len(raw)) + raw)
                f.truncate(8 + len(raw) + at)  # sparse: the sizes are the real ones, nothing is written

    @classmethod
    def path(cls, name: str) -> Path:
        return cls.dir / f"{name}.safetensors"

    def refused(self, node, want: str, **files) -> str:
        ctx = SimpleNamespace(resolve_model=lambda ref: ref.path)
        refs = {k: SimpleNamespace(path=self.path(v), name=f"{v}.safetensors") if k in ("file", "clip_l", "t5") else v for k, v in files.items()}
        with self.assertRaises(g.UserError) as error:
            node(ctx, **refs)
        self.assertEqual(str(error.exception), want)

    def test_each_file_has_its_name(self):
        titles = {name: getattr(kinds.encoder_kind(self.path(name)), "title", None) for name in FILES}
        self.assertEqual(titles, {"clip_l": "CLIP-L", "clip_g": "CLIP-G", "t5xxl": "T5-XXL", "umt5_xxl": "umT5", "qwen3_4b": "Qwen3-4B",
                                  "qwen3_8b": "Qwen3-8B", "vae": None})

    def test_a_language_model_slot_names_both(self):
        load = lambda file, family: {"file": file, "family": family, "weight_dtype": "auto", "device": "auto", "vision": "auto"}
        for file, family, want in (
            ("clip_l", "qwen_image21", "clip_l.safetensors is a CLIP-L text encoder; Qwen-Image 2.1 needs a Qwen3-VL-8B text encoder"),
            ("t5xxl", "qwen_image21", "t5xxl.safetensors is a T5-XXL text encoder; Qwen-Image 2.1 needs a Qwen3-VL-8B text encoder"),
            ("umt5_xxl", "zimage", "umt5_xxl.safetensors is a umT5 text encoder; Z-Image needs a Qwen3-4B text encoder"),
            ("qwen3_8b", "zimage", "qwen3_8b.safetensors is a Qwen3-8B text encoder; Z-Image needs a Qwen3-4B text encoder"),
            ("qwen3_4b", "moss", "qwen3_4b.safetensors is a Qwen3-4B text encoder; MOSS-Image needs a Qwen3.5-9B text encoder"),
            ("vae", "zimage", "vae.safetensors is not a text encoder Graft knows; Z-Image needs a Qwen3-4B text encoder"),
        ):
            with self.subTest(file=file, family=family):
                self.refused(text.load_text_encoder, want, **load(file, family))

    def test_every_family_names_its_encoder(self):
        for family in text.ARCHS:
            with self.subTest(family):
                want = loader.needed(family)
                self.assertRegex(want, r"^\S.* needs a Qwen\S+-\S+B text encoder$")
                self.refused(text.load_text_encoder, f"clip_l.safetensors is a CLIP-L text encoder; {want}", file="clip_l", family=family,
                             weight_dtype="auto", device="auto", vision="auto")

    def test_the_other_loaders_name_both(self):
        self.refused(wan.load_wan_text_encoder, "t5xxl.safetensors is a T5-XXL text encoder; Wan 2.1 needs a umT5 text encoder here",
                     file="t5xxl", family="wan21", weight_dtype="auto", device="auto")
        flux_args = {"t5_dtype": "auto", "device": "auto"}
        self.refused(flux.load_flux_text_encoders, "clip_g.safetensors is a CLIP-G text encoder; FLUX.1 needs a CLIP-L text encoder here",
                     clip_l="clip_g", t5="t5xxl", **flux_args)
        self.refused(flux.load_flux_text_encoders, "umt5_xxl.safetensors is a umT5 text encoder; FLUX.1 needs a T5-XXL text encoder here",
                     clip_l="clip_l", t5="umt5_xxl", **flux_args)
        self.refused(text.load_llm_node, "clip_l.safetensors is a CLIP-L text encoder; Load LLM needs a Qwen language model "
                     "(Qwen3, Qwen3.5, Qwen3-VL or Qwen2.5-VL)", file="clip_l", weight_dtype="auto", device="auto")

    def test_family_auto_is_the_one_the_file_serves(self):
        ctx = SimpleNamespace(resolve_model=lambda ref: ref.path)
        ref = SimpleNamespace(path=self.path("qwen3_4b"), name="qwen3_4b.safetensors")
        with mock.patch.object(loader, "load_text_encoder", side_effect=lambda _ctx, _file, *, arch, **_: arch):
            self.assertEqual(text.load_text_encoder(ctx, file=ref, family="auto", weight_dtype="auto", device="auto", vision="auto")["clip"], "zimage")
        both = SimpleNamespace(id=text.SUBTYPES["h3"], title="Qwen3-VL-32B")
        with mock.patch.object(text, "encoder_kind", return_value=both):
            self.refused(text.load_text_encoder, "qwen3_4b.safetensors serves MiniMax H3 and MiniMax H3-Image: set family to h3 or h3_image",
                         file="qwen3_4b", family="auto", weight_dtype="auto", device="auto", vision="auto")
        self.refused(text.load_text_encoder, "clip_l.safetensors is a CLIP-L text encoder; set family to the model it is for",
                     file="clip_l", family="auto", weight_dtype="auto", device="auto", vision="auto")
        self.refused(wan.load_wan_text_encoder, "umt5_xxl.safetensors serves Wan 2.1 / 2.2 A14B and Wan 2.2 TI2V 5B, and no model is wired to "
                     "tell which: set family to wan21 or wan22", file="umt5_xxl", family="auto", weight_dtype="auto", device="auto")

    def test_the_packs_loaders_name_both(self):
        from graft_flux2 import nodes as flux2
        from graft_flux2.flux3 import nodes as flux3
        from graft_hunyuan_video import nodes as hunyuan
        from graft_ltx import nodes as ltx
        from graft_music.stable_audio3 import nodes as sa3

        both = {"weight_dtype": "auto", "device": "auto"}
        was = "clip_l.safetensors is a CLIP-L text encoder; "
        for node, needs, args in (
            (flux2.load_flux2_text_encoder, "FLUX.2 needs a Mistral-Small-3 text encoder here", both),
            (flux2.load_flux2_klein_text_encoder, "FLUX.2 needs a Qwen3-4B or Qwen3-8B text encoder", both),
            (flux3.load_flux3_text_encoder, "FLUX 3 needs a Qwen3-VL-4B text encoder", both),
            (flux3.load_flux3_upsampler, "the FLUX 3 prompt upsampler is a Qwen3.5-9B language model", both),
            (hunyuan.load_hunyuan_video15_text_encoder, "HunyuanVideo 1.5 needs a Qwen2.5-VL-7B text encoder", both),
            (hunyuan.load_hunyuan_video15_glyph_encoder, "HunyuanVideo 1.5 needs a byT5 text encoder here", {"device": "auto"}),
            (ltx.load_ltx_text_encoder, "LTX-2.5 needs a Gemma 4 or Gemma 3 text encoder here", both),
            (sa3.load_text_encoder, "Stable Audio 3 needs a T5Gemma text encoder here", {"device": "auto"}),
        ):
            with self.subTest(needs):
                self.refused(node, was + needs, file="clip_l", **args)


if __name__ == "__main__":
    unittest.main()
