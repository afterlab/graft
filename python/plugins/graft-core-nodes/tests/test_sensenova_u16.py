"""SenseNova U1.6 on tiny random weights of our own: the network, the vision embedding, the pixel head and the three loops (text
to image, edit, interleaved self-correction) against the release's own code (tests/sensenova_reference.py), the schedule, the
prompts, the sizes and their refusals, the files' layouts, the tokenizer and the LoRA names.

Run in a worker environment: `python -m unittest discover -s python/plugins/graft-core-nodes/tests -p "test_sensenova*"`."""

from __future__ import annotations

import json
import re
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import graft as g
import torch

import sensenova_reference as ref
from graft_core.families.sensenova_u16 import config as C
from graft_core.families.sensenova_u16 import conversation as T
from graft_core.families.sensenova_u16 import loaders as L
from graft_core.families.sensenova_u16 import lora_keys as K
from graft_core.families.sensenova_u16 import sampling as S
from graft_core.families.sensenova_u16.network import NetConfig, SenseNovaU16, config_from

ref.SYSTEM_MESSAGE_FOR_GEN = C.SYSTEM_MESSAGE_FOR_GEN
SPECIALS = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<IMG_CONTEXT>", "<img>", "</img>", "<think>", "</think>"]
TINY = NetConfig(vocab=272, hidden=64, layers=2, heads=4, kv_heads=2, head_dim=16, mlp=96, vision=32, pixel_hidden=32)


class Tokens:
    """Bytes 0..255 and the release's special tokens after them; both implementations read the same ids."""

    def __init__(self):
        self.ids = {s: 256 + i for i, s in enumerate(SPECIALS)}
        self.split = re.compile("(" + "|".join(re.escape(s) for s in SPECIALS) + ")")

    def encode(self, text: str) -> list[int]:
        out = []
        for part in self.split.split(text):
            out.extend([self.ids[part]] if part in self.ids else list(part.encode()))
        return out

    def __call__(self, text, return_tensors=None):
        ids = self.encode(text)
        return {"input_ids": torch.tensor([ids]) if return_tensors == "pt" else ids}

    def convert_tokens_to_ids(self, name):
        return self.ids[name]

    def decode(self, ids, skip_special_tokens=False):
        return bytes(i for i in ids if i < 256).decode(errors="replace")


def randomize(module: torch.nn.Module, seed: int = 0) -> torch.nn.Module:
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in module.named_parameters():
            scale = 0.3 if "embed_tokens" in name or "lm_head" in name else 0.15 if p.dim() > 1 else 0.05
            p.copy_(torch.randn(p.shape, generator=gen) * scale + (1.0 if "norm" in name else 0.0))
    return module.eval().requires_grad_(False)


def pair(seed: int = 1) -> tuple[SenseNovaU16, ref.NEOChatModel]:
    ours = randomize(SenseNovaU16(TINY), seed)
    cfg = SimpleNamespace(vocab_size=TINY.vocab, hidden_size=TINY.hidden, num_hidden_layers=TINY.layers, num_attention_heads=TINY.heads,
                          num_key_value_heads=TINY.kv_heads, head_dim=TINY.head_dim, intermediate_size=TINY.mlp, rms_norm_eps=TINY.eps,
                          rope_theta=TINY.rope_theta, rope_theta_hw=TINY.rope_theta_hw, vision_hidden=TINY.vision, pixel_hidden=TINY.pixel_hidden)
    release = ref.NEOChatModel(cfg).eval()
    result = release.load_state_dict(ours.state_dict(), strict=True)
    assert not result.missing_keys and not result.unexpected_keys, result
    return ours, release


def picture(h: int, w: int, seed: int) -> S.Picture:
    gen = torch.Generator().manual_seed(seed)
    return S.Picture.of(torch.rand(3, h, w, generator=gen))


def noise(w: int, h: int, seed: int = 3) -> torch.Tensor:
    return torch.randn(1, 3, h, w, generator=torch.Generator().manual_seed(seed))


def close(a: torch.Tensor, b: torch.Tensor, tol: float = 1e-4) -> float:
    d = float((a.detach().float() - b.detach().float()).abs().max())
    assert d < tol, d
    return d


class Network(unittest.TestCase):
    def test_a_prefix_and_a_step_equal_the_release(self):
        ours, release = pair()
        tok = Tokens()
        model = S.Model(ours, tok, torch.device("cpu"))
        pics = [picture(64, 96, 1), picture(96, 64, 2)]
        text = T.edit_condition("make it <image> red", [p.tokens for p in pics])
        branch = model.prefix(text, pics)
        release.img_context_token_id, release.img_start_token_id = tok.ids["<IMG_CONTEXT>"], tok.ids["<img>"]
        grid = torch.tensor([list(p.grid) for p in pics])
        emb, idx, mask = release._build_it2i_inputs(tok, text, torch.cat([p.patches for p in pics]), grid)
        cache, hidden = release._it2i_prefix_forward(emb, idx, mask)
        self.assertEqual(branch.last, int(idx[0].max()))
        self.assertTrue(torch.equal(model.positions(model.ids(text), pics), idx))
        for i in range(TINY.layers):
            close(branch.cache.k[i], cache.layers[i].keys)
            close(branch.cache.v[i], cache.layers[i].values)
        # one generation step against that cache
        z = noise(64, 96)
        t = torch.tensor(0.3)
        image_idx = release._build_t2i_image_indexes(3, 2, idx[0].max() + 1, "cpu")
        scale = C.noise_scale(3, 2)
        zz, embeds = release._step_embeds(scale * z, 6, 4, 3, 2, torch.tensor([[6, 4]]), t, scale)
        v_ref = release._t2i_predict_v(embeds, image_idx, {"full_attention": None}, cache, t, zz, 6, (64, 96))
        seen = ours.see(S.patchify(scale * z, 16, channel_first=True)[0], [(6, 4)], gen=True)
        x = (seen + ours.time_embedding(t, 6, scale))[None]
        cols, rows = torch.arange(6) % 2, torch.arange(6) // 2
        h = ours.run(x, torch.stack((torch.full_like(rows, branch.last + 1), rows, cols))[None], gen=True, caches=[branch.cache])
        v = (ours.pixels(h, 3, 2) - S.patchify(scale * z, 32)) / (1 - t).clamp_min(C.T_EPS)
        close(v, v_ref)
        self.assertEqual(branch.cache.length, cache.get_seq_length())  # the step did not grow the cache

    def test_the_sizes_come_back_from_the_shapes(self):
        for cfg in (TINY, NetConfig()):
            with torch.device("meta"):
                shapes = {k: tuple(v.shape) for k, v in SenseNovaU16(cfg).state_dict().items()}
            self.assertEqual(config_from(shapes), cfg)

    def test_the_real_model_has_the_released_size(self):
        with torch.device("meta"):
            count = sum(p.numel() for p in SenseNovaU16(NetConfig()).parameters())
        self.assertAlmostEqual(count / 1e9, 17.53, delta=0.02)  # 35,065,860,024 bytes of bf16 in the ComfyUI file, minus its header

    def test_the_schedule_is_the_releases(self):
        release = ref.NEOChatModel.__new__(ref.NEOChatModel)
        for steps, shift in ((50, 3.0), (8, 3.0), (4, 1.0), (7, 2.5)):
            want = release._apply_time_schedule(torch.linspace(0.0, 1.0, steps + 1), 0, shift)
            got = S.times(steps, shift)
            self.assertEqual(len(got), steps + 1)
            close(got, want, 1e-6)


class Loops(unittest.TestCase):
    def test_text_to_image_equals_the_release(self):
        ours, release = pair(2)
        model = S.Model(ours, Tokens(), torch.device("cpu"))
        for cfg in (4.0, 1.0):
            z = noise(96, 64)
            a = S.text_to_image(model, "a red fox", width=96, height=64, steps=3, shift=3.0, cfg=cfg, noise=z)
            b = release.t2i_generate(Tokens(), "a red fox", z, cfg_scale=cfg, timestep_shift=3.0, image_size=(96, 64), num_steps=3)
            self.assertEqual(tuple(a.shape), (1, 3, 64, 96))
            close(a, b, 2e-4)
        z = noise(64, 64)  # unshifted, the last steps come under the release's t_eps of 0.02
        close(S.text_to_image(model, "a fox", width=64, height=64, steps=25, shift=1.0, cfg=1.0, noise=z),
              release.t2i_generate(Tokens(), "a fox", z, cfg_scale=1.0, timestep_shift=1.0, image_size=(64, 64), num_steps=25), 2e-4)

    def test_a_negative_prompt_replaces_the_empty_one(self):
        ours, _ = pair(2)
        model = S.Model(ours, Tokens(), torch.device("cpu"))
        z = noise(64, 64)
        plain = S.text_to_image(model, "a fox", width=64, height=64, steps=2, shift=3.0, cfg=4.0, noise=z)
        self.assertTrue(torch.equal(plain, S.text_to_image(model, "a fox", width=64, height=64, steps=2, shift=3.0, cfg=4.0, noise=z, negative="")))
        other = S.text_to_image(model, "a fox", width=64, height=64, steps=2, shift=3.0, cfg=4.0, noise=z, negative="blurry")
        self.assertGreater(float((plain - other).abs().max()), 1e-4)

    def test_edit_equals_the_release_with_each_guidance(self):
        ours, release = pair(3)
        tok = Tokens()
        model = S.Model(ours, tok, torch.device("cpu"))
        pics = [picture(64, 96, 4), picture(64, 64, 5)]
        grid = torch.tensor([list(p.grid) for p in pics])
        patches = torch.cat([p.patches for p in pics])
        for prompt, used in (("swap them", pics), ("make <image> blue", pics[:1])):
            for cfg, img_cfg in ((4.0, 1.0), (1.0, 1.0), (3.0, 3.0), (4.0, 1.5)):
                z = noise(96, 64, 7)
                g_ = grid[: len(used)]
                a = S.edit(model, prompt, used, width=96, height=64, steps=2, shift=3.0, cfg=cfg, image_cfg=img_cfg, noise=z)
                b = release.it2i_generate(tok, prompt, torch.cat([p.patches for p in used]), g_, z, cfg_scale=cfg, img_cfg_scale=img_cfg,
                                          timestep_shift=3.0, image_size=(96, 64), num_steps=2)
                close(a, b, 2e-4)
        self.assertEqual(patches.shape[1], 3 * 16 * 16)

    def test_self_correction_equals_the_release(self):
        tok = Tokens()
        for given in (False, True):
            ours, release = pair(4)
            model = S.Model(ours, tok, torch.device("cpu"))
            # the tokens the model "writes": a picture, a critique, the revision, the end
            script = ["<img>", "o", "k", "<img>", "<|im_end|>"] if not given else ["f", "i", "x", "<img>", "<|im_end|>"]
            calls = {"ours": [], "release": []}

            def scripted(who):
                def pick(logits):
                    calls[who].append(logits[0, -1].clone())
                    name = script[len(calls[who]) - 1]
                    token = tok.ids[name] if name in tok.ids else ord(name)
                    return token if who == "ours" else torch.tensor([token])
                return pick

            pics = [picture(64, 64, 9)] if given else []
            noises = [noise(64, 96, 11), noise(64, 96, 12)]
            S.greedy, ref.greedy = scripted("ours"), scripted("release")
            try:
                a = S.interleave(model, "a poster", pics, width=64, height=96, steps=2, shift=3.0, cfg=4.0, image_cfg=1.0, noise=lambda k: noises[k],
                                 max_images=2)
                b_text, b_images = release.interleave_gen(tok, "a poster", torch.cat([p.patches for p in pics]) if pics else None,
                                                          torch.tensor([list(p.grid) for p in pics]) if pics else None, noises, cfg_scale=4.0,
                                                          img_cfg_scale=1.0, max_images=2, timestep_shift=3.0, image_size=(64, 96), num_steps=2,
                                                          system_message=C.SYSTEM_MESSAGE_FOR_GEN)
            finally:
                S.greedy = _greedy
                ref.greedy = _ref_greedy
            self.assertEqual(a.text, b_text)
            self.assertEqual(a.text, "<image>ok<image>" if not given else "fix<image>")
            self.assertEqual(len(a.images), len(b_images))
            for x, y in zip(a.images, b_images):
                close(x, y, 2e-4)
            self.assertEqual(len(calls["ours"]), len(calls["release"]))
            for x, y in zip(calls["ours"], calls["release"]):
                close(x, y, 2e-4)

    def test_the_text_stops_at_the_limit(self):
        ours, _ = pair(5)
        tok = Tokens()
        model = S.Model(ours, tok, torch.device("cpu"))
        S.greedy = lambda logits: ord("a")
        try:
            out = S.interleave(model, "x", [], width=64, height=64, steps=1, shift=3.0, cfg=1.0, image_cfg=1.0, noise=lambda k: noise(64, 64),
                               max_new_tokens=5)
        finally:
            S.greedy = _greedy
        self.assertEqual((out.text, out.images), ("aaaaa", []))


_greedy, _ref_greedy = S.greedy, ref.greedy


class Prompts(unittest.TestCase):
    def test_the_queries_are_the_releases(self):
        release = ref.NEOChatModel.__new__(ref.NEOChatModel)
        self.assertEqual(T.t2i_condition("a fox"), release._build_t2i_query("a fox", system_message=C.SYSTEM_MESSAGE_FOR_GEN,
                                                                             append_text="<think>\n\n</think>\n\n<img>"))
        self.assertEqual(T.t2i_uncondition(), release._build_t2i_query("", append_text="<img>"))
        self.assertEqual(T.t2i_uncondition(), "<|im_start|>user\n<|im_end|>\n<|im_start|>assistant\n<img>")
        self.assertTrue(T.t2i_condition("a fox").startswith("<|im_start|>system\nYou are an image generation and editing assistant"))

    def test_edit_places_the_pictures_as_released(self):
        self.assertEqual(T.edit_prompt("swap", 2), "Image-1:<image>\nImage-2:<image>\nswap")
        self.assertEqual(T.edit_prompt("swap", 1), "<image>\nswap")
        self.assertEqual(T.edit_prompt("put <image> on <image>", 3), "<image>\nput <image> on <image>")
        with self.assertRaises(ValueError):
            T.edit_prompt("<image><image>", 1)
        self.assertEqual(T.edit_condition("x", [2]).count("<IMG_CONTEXT>"), 2)


class Sizes(unittest.TestCase):
    def test_buckets_are_the_releases(self):
        self.assertEqual(C.bucket_size("4m", "9:16"), (1536, 2720))
        self.assertEqual(C.bucket_size("4m", "4:3"), (2336, 1760))
        self.assertEqual(C.bucket_size("1m", "1:1"), (1024, 1024))
        self.assertEqual(C.bucket_size("16m", "1:1"), (4096, 4096))
        for bucket, aspect in (("0.5m", "1:1"), ("17m", "1:1"), ("4m", "4:1"), ("4m", "x"), ("4", "1:1")):
            with self.assertRaises(ValueError):
                C.bucket_size(bucket, aspect)

    def test_sizes_outside_the_range_are_refused_with_a_sentence(self):
        self.assertIsNone(C.check_size(256, 256))
        self.assertIsNone(C.check_size(4096, 4096))
        self.assertIn("65,536 to 16,777,216 pixels", C.check_size(224, 256))
        self.assertIn("65,536 to 16,777,216 pixels", C.check_size(4128, 4096))
        self.assertIn("multiples of 32", C.check_size(1000, 1000))

    def test_the_node_size_rules(self):
        from graft_core.families.sensenova_u16 import nodes

        self.assertEqual(nodes.output_size("4m", "4:3", 0, 0), (2336, 1760))
        self.assertEqual(nodes.output_size("4m", "4:3", 512, 768), (512, 768))
        for args in (("4m", "4:3", 512, 0), ("4m", "4:3", 128, 128), ("4m", "4:3", 4096, 4128)):
            with self.assertRaises(g.UserError):
                nodes.output_size(*args)

    def test_pictures_are_read_as_released(self):
        from PIL import Image

        from graft_core.families.sensenova_u16 import nodes

        big = Image.new("RGB", (3000, 2000), (200, 30, 40))
        self.assertEqual(nodes.budget_resize(big, C.EDIT_INPUT_PIXELS).size, (2496, 1664))
        small = Image.new("RGB", (300, 200))
        self.assertEqual(nodes.model_picture(small, 1).grid, (28, 40))  # 640 x 448: up to 512 x 512 pixels on the 32-pixel grid
        p = nodes.model_picture(Image.new("RGB", (64, 64), (255, 0, 0)), 1)
        self.assertEqual(p.patches.shape, (32 * 32, 768))
        close(p.patches[0, :256], torch.full((256,), (1.0 - 0.485) / 0.229), 1e-5)  # red, ImageNet-normalised, channels first


class Files(unittest.TestCase):
    def header(self, layout: str = "bf16") -> dict:
        with torch.device("meta"):
            state = SenseNovaU16(TINY).state_dict()
        out = {}
        for k, v in state.items():
            if layout == "int8" and k.endswith("_proj.weight"):
                out[k] = SimpleNamespace(shape=v.shape, dtype="I8")
                out[k.replace(".weight", ".weight_scale")] = SimpleNamespace(shape=(v.shape[0], 1), dtype="F32")
                out[k.replace(".weight", ".comfy_quant")] = SimpleNamespace(shape=(10,), dtype="U8")
            else:
                out[k] = SimpleNamespace(shape=v.shape, dtype="BF16")
        return out

    def test_the_layouts_are_told_apart(self):
        info = L.detect(self.header())
        self.assertEqual((info.prefix, info.storage, info.quant, info.config), ("", "bf16", None, TINY))
        info = L.detect(self.header("int8"))
        self.assertEqual((info.storage, info.quant, info.config), ("int8", "comfy_quant", TINY))
        info = L.detect({"diffusion_model." + k: v for k, v in self.header().items()})
        self.assertEqual((info.prefix, info.config), ("diffusion_model.", TINY))
        self.assertEqual(L.detect(self.header(), "gguf").quant, "gguf")

    def test_other_files_are_refused_with_a_sentence(self):
        with self.assertRaisesRegex(L.NotSenseNova, "not a SenseNova U1.6 file"):
            L.detect({"model.layers.0.self_attn.q_proj.weight": SimpleNamespace(shape=(4, 4), dtype="BF16")})
        part = {k: v for k, v in self.header().items() if k.startswith("language_model.")}
        with self.assertRaisesRegex(L.NotSenseNova, "without its picture modules"):
            L.detect(part)

    def test_a_saved_file_loads_and_runs_as_ours(self):
        from safetensors.torch import save_file

        ours = randomize(SenseNovaU16(TINY), 6)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "tiny.safetensors"
            save_file({k: v.contiguous() for k, v in ours.state_dict().items()}, str(path))
            self.assertEqual(L.inspect(path).config, TINY)
            loaded = L.build(path, compute_dtype=torch.float32)
            model_a, model_b = S.Model(ours, Tokens(), torch.device("cpu")), S.Model(loaded, Tokens(), torch.device("cpu"))
            z = noise(64, 64)
            close(S.text_to_image(model_a, "x", width=64, height=64, steps=1, shift=3.0, cfg=4.0, noise=z),
                  S.text_to_image(model_b, "x", width=64, height=64, steps=1, shift=3.0, cfg=4.0, noise=z), 1e-5)

    def test_the_tokenizer_is_found_or_named(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            model = folder / "m.safetensors"
            model.write_bytes(b"")
            with self.assertRaisesRegex(g.UserError, "tokenizer is missing"):
                L.tokenizer_folder(model)
            write_tokenizer(folder / L.TOKENIZER_FOLDER)
            self.assertEqual(L.tokenizer_folder(model), folder / L.TOKENIZER_FOLDER)
            tok = L.tokenizer(str(folder / L.TOKENIZER_FOLDER))
            ids = tok("<|im_start|>user\nab<img><IMG_CONTEXT></img><|im_end|>")["input_ids"]
            self.assertEqual(ids[0], tok.convert_tokens_to_ids("<|im_start|>"))
            self.assertIn(tok.convert_tokens_to_ids("<IMG_CONTEXT>"), ids)


def write_tokenizer(folder: Path) -> None:
    """A byte-level Qwen2 tokenizer of 256 bytes with the release's added tokens (the files the release ships, tiny)."""
    folder.mkdir(parents=True)
    keep = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    table, extra = {}, 0
    for b in range(256):  # GPT-2's bytes_to_unicode
        if b in keep:
            table[b] = chr(b)
        else:
            table[b] = chr(256 + extra)
            extra += 1
    chars = [table[b] for b in range(256)]
    (folder / "vocab.json").write_text(json.dumps({c: i for i, c in enumerate(chars)}), encoding="utf-8")
    (folder / "merges.txt").write_text("#version: 0.2\n", encoding="utf-8")
    added = {s: 256 + i for i, s in enumerate(SPECIALS)}
    (folder / "added_tokens.json").write_text(json.dumps(added), encoding="utf-8")
    (folder / "tokenizer_config.json").write_text(json.dumps({
        "tokenizer_class": "Qwen2Tokenizer", "eos_token": "<|im_end|>", "pad_token": "<|endoftext|>", "unk_token": None,
        "added_tokens_decoder": {str(i): {"content": s, "special": True, "lstrip": False, "rstrip": False, "normalized": False, "single_word": False}
                                 for s, i in added.items()}}), encoding="utf-8")


class Loras(unittest.TestCase):
    def test_comfy_and_release_names_reach_the_generation_weights(self):
        with torch.device("meta"):
            from graft_core.loras.targets import weight_shapes

            index = K.index_for(weight_shapes(SenseNovaU16(TINY)))
        for comfy, live in (("layers.1.self_attn.q_proj", "language_model.model.layers.1.self_attn.q_proj_mot_gen"),
                            ("layers.0.self_attn.o_proj", "language_model.model.layers.0.self_attn.o_proj_mot_gen"),
                            ("layers.1.mlp.down_proj", "language_model.model.layers.1.mlp_mot_gen.down_proj"),
                            ("language_model.model.layers.1.mlp_mot_gen.gate_proj", "language_model.model.layers.1.mlp_mot_gen.gate_proj"),
                            ("language_model.model.layers.0.self_attn.v_proj_mot_gen", "language_model.model.layers.0.self_attn.v_proj_mot_gen")):
            self.assertEqual(index.get(comfy).targets[0].module, live, comfy)
        # the understanding weights keep their own (full) names only
        self.assertEqual(index.get("language_model.model.layers.0.self_attn.q_proj").targets[0].module,
                         "language_model.model.layers.0.self_attn.q_proj")
        self.assertIsNone(K.comfy_name("language_model.model.layers.0.self_attn.q_proj"))


if __name__ == "__main__":
    unittest.main()


class EmptyLatent(unittest.TestCase):
    def test_does_not_offer_the_family(self):
        """Its pictures are pixels its own nodes make; no VAE decodes an empty latent of it."""
        from graft_core.latent.nodes import IMAGE_ARCHS, LATENT_ARCHS

        self.assertNotIn("sensenova_u16", LATENT_ARCHS)
        self.assertLessEqual({"sdxl", "flux1", "zimage", "ideogram46", "qwen_image"}, set(IMAGE_ARCHS))
