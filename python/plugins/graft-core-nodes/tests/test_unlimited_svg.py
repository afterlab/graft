"""Unlimited-SVG on tiny random weights of our own: the DeepEncoder, the decoder (attention, MoE routing, the KV cache) and greedy
generation against the release's own code (tests/unlimited_svg_reference.py), the picture and prompt preparation, the folder
reading and its refusals, and the nodes (the SVG, the kept text of an unfinished one).

Run in a worker environment: `python -m unittest discover -s python/plugins/graft-core-nodes/tests -p "test_unlimited_svg*"`."""

from __future__ import annotations

import json
import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import graft as g
import numpy as np
import torch
from PIL import Image

import unlimited_svg_reference as ref
from graft_core.families.unlimited_svg import encoder as E
from graft_core.families.unlimited_svg import loaders as L
from graft_core.families.unlimited_svg import processing as P
from graft_core.families.unlimited_svg.decoder import KVCache, UnlimitedSVG
from graft_core.text.generate import generate_ids
from graft_core_dev.families import unlimited_svg as H

REPO = Path(__file__).resolve().parents[4]


def reference_network(enc: E.EncoderConfig, cfg: dict) -> ref.UnlimitedSVGForCausalLM:
    sam = ref.build_sam(enc.sam_width, enc.sam_depth, enc.sam_heads, list(enc.global_blocks), enc.window, img_size=enc.sam_grid * enc.sam_patch,
                        patch_size=enc.sam_patch, mlp_ratio=enc.sam_mlp / enc.sam_width, out_chans=enc.neck, down=enc.down)
    clip = ref.build_clip(enc.clip_depth, enc.clip_width, enc.clip_heads, enc.clip_mlp, enc.clip_grid * enc.clip_patch, enc.clip_patch)
    language = cfg["language_config"]
    config = ref.adict(**language, hidden_act="silu", rms_norm_eps=1e-6, routed_scaling_factor=1.0, scoring_func="softmax", aux_loss_alpha=0.001,
                       seq_aux=True, norm_topk_prob=False, ep_size=1, moe_layer_freq=1, attention_dropout=0.0, attention_bias=False,
                       rope_theta=10000.0, pad_token_id=None, _attn_implementation="eager", projector_input=enc.clip_width + enc.down[1])
    return ref.UnlimitedSVGForCausalLM(config, sam, clip).eval()


def pair(seed: int = 0, steer: bool = False) -> tuple[ref.UnlimitedSVGForCausalLM, UnlimitedSVG]:
    """The release's network and ours with the same random weights (the release's names, its experts unstacked)."""
    enc, dec = H.encoder_config(), H.decoder_config()
    theirs = reference_network(enc, H.config_json())
    flat = H.release_state(UnlimitedSVG(enc, dec), seed, steer)
    missing, unexpected = theirs.load_state_dict(flat, strict=False)
    assert missing == ["model.vision_model.embeddings.position_ids"] and not unexpected, (missing, unexpected)  # a buffer: arange
    ours = UnlimitedSVG(enc, dec)
    stacked = {k: v for k, v in flat.items() if ".mlp.experts." not in k}
    for i in range(dec.layers):
        if dec.is_moe(i):
            for proj in ("gate_proj", "up_proj", "down_proj"):
                stacked[f"model.layers.{i}.mlp.experts.{proj}"] = torch.stack([flat[f"model.layers.{i}.mlp.experts.{n}.{proj}.weight"]
                                                                               for n in range(dec.experts)])
    ours.load_state_dict(stacked, strict=True)
    return theirs, ours.eval()


def a_picture(h: int = 90, w: int = 140, seed: int = 0) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    yy, xx = torch.meshgrid(torch.linspace(0, 1, h), torch.linspace(0, 1, w), indexing="ij")
    return torch.stack([xx, yy, (xx * yy + 0.2 * torch.rand(h, w, generator=gen)).clamp(0, 1)], dim=-1)


class Tokens:
    """The harness's tokenizer, read the way the release's tokenizer.encode(add_special_tokens=False) works."""

    def __init__(self, folder: Path):
        self.tok = L.tokenizer(str(folder))

    def encode(self, text, add_special_tokens=False):
        return self.tok.encode(text)


class Net(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = Path(tempfile.mkdtemp(prefix="graft-usvg-"))
        H.write_tokenizer(cls.dir / "tok")

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.dir, ignore_errors=True)

    def release_inputs(self, picture: torch.Tensor):
        enc = H.encoder_config()
        pil = Image.fromarray((picture.numpy() * 255).round().astype(np.uint8), "RGB")
        padded = ref.readme_picture(pil, enc.size)
        tok = Tokens(self.dir / "tok")
        ids, mask, ori, crop, spatial = ref.prepare(tok, padded, "<image> SVG:", base_size=enc.size, image_size=enc.size, crop_mode=False,
                                                    image_token_id=tok.tok.token_id("<image>"))
        return ids[None], [(crop.float(), ori.float())], mask[None], spatial

    def test_the_picture_embeddings_equal_the_release(self):
        theirs, ours = pair(1)
        ids, images, mask, spatial = self.release_inputs(a_picture())
        seen = []
        hook = theirs.model.layers[0].register_forward_pre_hook(lambda _m, args: seen.append(args[0][0].clone()))
        with torch.no_grad():
            theirs(ids, images=images, images_seq_mask=mask, images_spatial_crop=spatial)  # the release writes the picture into the embeddings
            got = ours.read(P.pixels(P.picture(a_picture(), None, H.encoder_config().size)))
        hook.remove()
        theirs_embeds = seen[0][None]
        self.assertEqual(tuple(got.shape), (H.encoder_config().tokens, 48))
        torch.testing.assert_close(got, theirs_embeds[0][mask[0]], rtol=1e-5, atol=1e-5)

    def test_logits_equal_the_release(self):
        theirs, ours = pair(2)
        ids, images, mask, spatial = self.release_inputs(a_picture(seed=2))
        with torch.no_grad():
            want = theirs(ids, images=images, images_seq_mask=mask, images_spatial_crop=spatial)[:, -1]
            embeds = ours.read(P.pixels(P.picture(a_picture(seed=2), None, H.encoder_config().size)))
            positions = mask[0].nonzero()[:, 0].tolist()
            with ours.reading(embeds, positions):
                got = ours.step(ids, None)
        torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-4)

    def test_greedy_text_with_the_cache_equals_the_release_without(self):
        theirs, ours = pair(3)
        ids, images, mask, spatial = self.release_inputs(a_picture(seed=3))
        want = theirs.greedy(ids, images, mask, spatial, max_new_tokens=24, eos_token_id=1)
        with torch.no_grad():
            embeds = ours.read(P.pixels(P.picture(a_picture(seed=3), None, H.encoder_config().size)))
        with ours.reading(embeds, mask[0].nonzero()[:, 0].tolist()):
            got = generate_ids(ours, ids[0].tolist(), {"max_new_tokens": 24, "greedy": True})
        self.assertGreater(len(want), 4)
        self.assertEqual(got, want)

    def test_routing_is_top_6_greedy_beside_2_shared_and_the_first_layer_dense(self):
        theirs, ours = pair(4)
        dec = H.decoder_config()
        self.assertEqual((dec.top_k, dec.shared, dec.first_dense), (6, 2, 1))
        self.assertEqual(type(ours.model.layers[0].mlp).__name__, "MLP")
        x = torch.randn(1, 9, dec.hidden, generator=torch.Generator().manual_seed(0))
        for i in (1, 2):
            with torch.no_grad():
                want = theirs.model.layers[i].mlp(x)
                many = ours.model.layers[i].mlp(x)
                one = torch.cat([ours.model.layers[i].mlp(x[:, j:j + 1]) for j in range(9)], dim=1)  # the one-token path
            torch.testing.assert_close(many, want, rtol=1e-5, atol=1e-6)
            torch.testing.assert_close(one, want, rtol=1e-5, atol=1e-6)
            idx_theirs = theirs.model.layers[i].mlp.gate(x)[0]
            idx_ours = ours.model.layers[i].mlp.gate(x.view(-1, dec.hidden))[0]
            self.assertEqual(sorted(map(sorted, idx_theirs.tolist())), sorted(map(sorted, idx_ours.tolist())))

    def test_the_cache_grows_with_the_answer(self):
        from graft_core.families.unlimited_svg import decoder as D

        cache = KVCache(1, size=3)
        k = torch.arange(5.0).view(1, 1, 5, 1)
        cache.update(0, k[:, :, :2], k[:, :, :2])
        cache.length = 2
        full, _ = cache.update(0, k[:, :, 2:], k[:, :, 2:])  # past its size
        self.assertEqual(full.flatten().tolist(), [0.0, 1.0, 2.0, 3.0, 4.0])
        long = KVCache(1, size=31060)
        long.update(0, torch.zeros(1, 1, 1060, 1), torch.zeros(1, 1, 1060, 1))
        self.assertEqual(long.k[0].shape[2], D.GROW)  # not the 31,060 positions a full answer could take
        for n in range(1060, D.GROW + 1):
            long.length = n
            long.update(0, torch.full((1, 1, 1, 1), float(n)), torch.zeros(1, 1, 1, 1))
        self.assertEqual(long.k[0].shape[2], 2 * D.GROW)
        self.assertEqual(long.k[0][0, 0, D.GROW, 0].item(), float(D.GROW))

    def test_the_real_sizes(self):
        enc = E.EncoderConfig()
        self.assertEqual((enc.size, enc.side, enc.tokens), (2048, 32, 1057))


class Preparation(unittest.TestCase):
    def test_the_picture_is_padded_as_the_readme_does(self):
        for h, w in ((90, 140), (140, 90), (64, 64)):
            pic = a_picture(h, w)
            pil = Image.fromarray((pic.numpy() * 255).round().astype(np.uint8), "RGB")
            want = ref.BasicImageTransform()(ref.readme_picture(pil, 256)).to(torch.bfloat16)  # infer() rounds it to bf16
            got = P.pixels(P.picture(pic, None, 256))[0]
            self.assertTrue(torch.equal(got, want))

    def test_alpha_is_flattened_on_white(self):
        pic = a_picture(50, 70)
        alpha = torch.zeros(50, 70)
        alpha[10:40, 20:50] = 1.0
        alpha[0, 0] = 0.5
        rgba = np.concatenate([(pic.numpy() * 255).round().astype(np.uint8), (alpha.numpy() * 255).round().astype(np.uint8)[..., None]], axis=-1)
        want = np.asarray(ref.readme_picture(Image.fromarray(rgba, "RGBA"), 128))
        got = np.asarray(P.picture(pic, alpha, 128))
        self.assertTrue(np.array_equal(got, want))
        self.assertEqual(tuple(got[2, 64]), (127, 127, 127))  # the padding above the picture

    def test_the_prompt_is_the_releases(self):
        folder = Path(tempfile.mkdtemp(prefix="graft-usvg-tok-"))
        try:
            H.write_tokenizer(folder)
            tok = Tokens(folder)
            pil = Image.new("RGB", (256, 256), (10, 20, 30))
            ids, mask, *_ = ref.prepare(tok, pil, "<image> SVG:", base_size=256, image_size=256, crop_mode=False,
                                        image_token_id=tok.tok.token_id("<image>"))
            got, positions = P.prompt_ids(tok.tok, 0, tok.tok.token_id("<image>"), H.encoder_config().tokens)
            self.assertEqual(got, ids.tolist())
            self.assertEqual(positions, mask.nonzero()[:, 0].tolist())
            self.assertEqual(ref.format_messages([{"role": "<|User|>", "content": P.PROMPT}, {"role": "<|Assistant|>", "content": ""}],
                                                 sft_format="plain"), P.PROMPT)
        finally:
            shutil.rmtree(folder, ignore_errors=True)


class Files(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = Path(tempfile.mkdtemp(prefix="graft-usvg-files-"))
        cls.folder = H.write_folder(cls.dir / "unlimited-svg", seed=5)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.dir, ignore_errors=True)

    def copy(self, name: str) -> Path:
        out = self.dir / name
        shutil.rmtree(out, ignore_errors=True)
        shutil.copytree(self.folder, out)
        return out

    def test_the_folder_is_read_by_its_header(self):
        info = L.inspect(self.folder)
        self.assertEqual(info.encoder, H.encoder_config())
        self.assertEqual(info.decoder, H.decoder_config())
        self.assertEqual((info.bos, info.eos), (0, 1))
        net = L.build(self.folder, torch.float32)
        self.assertEqual(tuple(net.model.layers[1].mlp.experts.gate_proj.shape), (8, 16, 48))
        self.assertEqual(net.image_token, 3)

    def test_the_copies_are_refused_with_a_sentence(self):
        gguf = self.copy("gguf")
        for f in gguf.glob("*.safetensors"):
            f.unlink()
        (gguf / "Unlimited-SVG-Q4_K_M.gguf").write_bytes(b"GGUF")
        with self.assertRaisesRegex(L.NotUnlimitedSVG, "GGUF copy"):
            L.inspect(gguf)
        with self.assertRaisesRegex(L.NotUnlimitedSVG, "GGUF copy"):
            L.inspect(gguf / "Unlimited-SVG-Q4_K_M.gguf")

        from safetensors.torch import load_file, save_file

        mlx = self.copy("mlx")
        state = load_file(str(mlx / "model-00001-of-000001.safetensors"))
        save_file({k.replace("model.", "language_model.", 1): v for k, v in state.items()}, str(mlx / "model-00001-of-000001.safetensors"))
        with self.assertRaisesRegex(L.NotUnlimitedSVG, "MLX copy"):
            L.inspect(mlx)
        mlx_q = self.copy("mlx_q")
        cfg = json.loads((mlx_q / "config.json").read_text())
        (mlx_q / "config.json").write_text(json.dumps({**cfg, "quantization": {"group_size": 64, "bits": 4}}))
        with self.assertRaisesRegex(L.NotUnlimitedSVG, "MLX copy"):
            L.inspect(mlx_q)

        fp8 = self.copy("fp8")
        state = load_file(str(fp8 / "model-00001-of-000001.safetensors"))
        state["model.layers.0.self_attn.q_proj.weight"] = state["model.layers.0.self_attn.q_proj.weight"].to(torch.float8_e4m3fn)
        save_file(state, str(fp8 / "model-00001-of-000001.safetensors"))
        with self.assertRaisesRegex(L.NotUnlimitedSVG, "fp8 copy"):
            L.inspect(fp8)

    def test_other_folders_are_refused_with_a_sentence(self):
        ocr = self.copy("ocr")
        cfg = json.loads((ocr / "config.json").read_text())
        (ocr / "config.json").write_text(json.dumps({**cfg, "architectures": ["DeepseekOCRForCausalLM"]}))
        with self.assertRaisesRegex(L.NotUnlimitedSVG, "DeepSeek-OCR"):
            L.inspect(ocr)
        bare = self.copy("bare")
        (bare / "tokenizer.json").unlink()
        with self.assertRaisesRegex(L.NotUnlimitedSVG, "tokenizer.json missing"):
            L.inspect(bare)
        mla = self.copy("mla")
        cfg = json.loads((mla / "config.json").read_text())
        (mla / "config.json").write_text(json.dumps({**cfg, "language_config": {**cfg["language_config"], "use_mla": True, "kv_lora_rank": 512}}))
        with self.assertRaisesRegex(L.NotUnlimitedSVG, "latent attention"):
            L.inspect(mla)

    def test_the_registry_rule_names_the_folder(self):
        from graft.decl import plugin_declarations

        import graft_core.families.unlimited_svg.nodes  # noqa: F401

        rules = [r for r in plugin_declarations(("graft_core",)).get("model_rules", []) if r.get("arch") == L.ARCH]
        self.assertEqual(len(rules), 1)
        rule = rules[0]
        self.assertTrue(rule["folder"])
        self.assertEqual(rule["config"], {"architectures": L.ARCHITECTURE})


class Ctx:
    """Enough of a node context for the two nodes, the model manager included."""

    def __init__(self, root: Path):
        self.root = root
        self.device = None
        self.log = SimpleNamespace(info=lambda *a: None, warning=lambda *a: None)
        self.streamed: list[str] = []
        self.files: list[Path] = []
        self.n = 0

        entries = {}

        class Models:
            def get(_, key, *, load, **kw):
                if key not in entries:
                    entries[key] = SimpleNamespace(module=load(), key=key)
                return entries[key]

            def materialize(_, handle):
                return entries[handle.key]

        self.models = Models()

    @property
    def outputs_dir(self) -> Path:
        return self.root / "outputs"

    def resolve_model(self, ref):
        return Path(ref.path)

    cancel_after: int | None = None  # check_cancelled raises from this call on
    checks = 0
    progressed: list[tuple] = []

    def check_cancelled(self):
        self.checks += 1
        if self.cancel_after is not None and self.checks > self.cancel_after:
            raise g.Cancelled()

    def progress(self, *a):
        self.progressed.append(a)

    def stream(self, port, text):
        self.streamed.append(text)

    def temp_path(self, suffix):
        self.n += 1
        return self.root / f"t{self.n}{suffix}"

    def emit_file(self, path, mime, meta=None):
        self.files.append(Path(path))
        return SimpleNamespace(path=str(path), mime=mime, meta=meta)


class Nodes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = Path(tempfile.mkdtemp(prefix="graft-usvg-nodes-"))
        cls.folder = H.write_folder(cls.dir / "unlimited-svg", seed=6, steer=True)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.dir, ignore_errors=True)

    def run_nodes(self, cancel_after=None, **inputs):
        from contextlib import contextmanager
        from unittest import mock

        from graft_core.families.unlimited_svg import nodes as N

        ctx = Ctx(self.dir)
        ctx.cancel_after = cancel_after
        ref_ = SimpleNamespace(path=str(self.folder), name="unlimited-svg", sha256="")
        with mock.patch.object(g, "lookup_loader", lambda name: L.load_network):
            model = N.load_unlimited_svg(ctx, model=ref_)["model"]

        @contextmanager
        def use(c, handle, **kw):
            yield c.models.materialize(handle)

        with mock.patch("graft_core.loras.engine.use_model", use):
            return ctx, N.image_to_svg(ctx, model=model, image=a_picture()[None], **inputs)

    def test_the_svg_comes_out_as_text_and_file(self):
        ctx, out = self.run_nodes()
        want = "".join(H.PIECES[1:]).replace("<svg ", '<svg xmlns="http://www.w3.org/2000/svg" ', 1)
        self.assertEqual(out["svg"], want)
        self.assertEqual(Path(out["file"].path).read_text(encoding="utf-8"), want)
        self.assertEqual(out["file"].meta["width"], 8)
        self.assertTrue("".join(ctx.streamed).startswith(H.PIECES[1][:5]))

    def test_cancel_stops_the_answer_and_progress_counts_tokens(self):
        with self.assertRaises(g.Cancelled):
            self.run_nodes(cancel_after=3)
        ctx, _ = self.run_nodes()
        self.assertTrue(ctx.progressed)
        self.assertEqual(ctx.progressed[-1][1], 30000)  # out of the longest answer

    def test_an_unfinished_svg_is_an_error_that_keeps_the_text(self):
        with self.assertRaises(g.UserError) as caught:
            self.run_nodes(max_new_tokens=2)
        message = str(caught.exception)
        self.assertIn("max_new_tokens (2)", message)
        kept = Path(message.rsplit(" in ", 1)[1])
        self.assertEqual(kept.read_text(encoding="utf-8"), "".join(H.PIECES[1:3]))

    def test_a_batch_is_refused(self):
        from graft_core.families.unlimited_svg import nodes as N

        with self.assertRaisesRegex(g.UserError, "one picture at a time"):
            N._one(torch.zeros(2, 8, 8, 3), None)


class Template(unittest.TestCase):
    def test_the_template_wires_the_svg_beside_the_picture(self):
        doc = json.loads((REPO / "assets/templates/unlimited-svg-image-to-svg.graft").read_text(encoding="utf-8"))
        types = {n["type"].split("/")[-1] for n in doc["nodes"].values()}
        self.assertTrue({"LoadImage", "LoadUnlimitedSVG", "UnlimitedSVGImageToSVG", "PreviewSVG", "SaveSVG", "SvgToPng", "CompareImages"} <= types)


if __name__ == "__main__":
    unittest.main()
