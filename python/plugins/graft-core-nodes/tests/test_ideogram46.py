"""Ideogram 4.6 dev on tiny random weights: the network against diffusers' Ideogram 4 transformer (text to image) and
the 4.6 pipeline's sequence assembly (references), the latent packing and statistics, the schedule, the size and
reference refusals, the header rules, the LoRA key mapping and the text taps' order."""

from __future__ import annotations

import importlib.util
import math
import unittest

import numpy as np
import torch

from graft_core.families.ideogram46 import config as C
from graft_core.families.ideogram46.network import Ideogram46Transformer, NetConfig, positions

TINY = NetConfig(layers=2, inner=256, head_dim=128, in_channels=128, ref_channels=512, mlp_hidden=384, adaln_dim=32, text_dim=48)


def tiny(seed: int = 0) -> Ideogram46Transformer:
    torch.manual_seed(seed)
    net = Ideogram46Transformer(TINY)
    with torch.no_grad():
        for name, p in net.named_parameters():
            if name.endswith(("norm_q.weight", "norm_k.weight")) or "norm" in name.rsplit(".", 2)[-2]:
                p.copy_(1.0 + torch.randn_like(p) * 0.1)
            else:
                p.copy_(torch.randn_like(p) * (0.6 / max(1, p.shape[-1]) ** 0.5))
    return net.eval()


def diffusers_ideogram4(net: Ideogram46Transformer):
    """diffusers' Ideogram 4 transformer with `net`'s weights: q, k and v split, the reference indicator's row 0 (added to
    every token without a reference) folded into the image indicator."""
    from diffusers.models.transformers.transformer_ideogram4 import Ideogram4Transformer2DModel

    cfg = net.cfg
    ref = Ideogram4Transformer2DModel(in_channels=cfg.in_channels, num_layers=cfg.layers, attention_head_dim=cfg.head_dim,
                                      num_attention_heads=cfg.heads, intermediate_size=cfg.mlp_hidden, adaln_dim=cfg.adaln_dim,
                                      llm_features_dim=cfg.text_dim)
    state = {}
    for key, value in net.state_dict().items():
        if key.endswith("attention.qkv.weight"):
            for part, chunk in zip(("to_q", "to_k", "to_v"), value.chunk(3)):
                state[key.replace("qkv", part)] = chunk
        elif key.endswith("attention.o.weight"):
            state[key.replace("attention.o.", "attention.to_out.0.")] = value
        elif key.startswith(("ref_latent_proj.", "reference_latent_indicator.")):
            continue
        else:
            state[key] = value
    state["embed_image_indicator.weight"] = net.embed_image_indicator.weight + net.reference_latent_indicator.weight[0]
    missing, unexpected = ref.load_state_dict(state, strict=False)
    assert not unexpected and all("rotary" in k for k in missing), (missing, unexpected)
    return ref.eval()


def pipeline_ids(text: int, grids: list[tuple[int, int]], grid: tuple[int, int]):
    """diffusers `Ideogram46Pipeline._prepare_ids` for one prompt without padding: positions and indicator."""
    from diffusers.models.transformers.transformer_ideogram4 import IMAGE_POSITION_OFFSET

    gh, gw = grid
    h = torch.arange(gh).view(-1, 1).expand(gh, gw).reshape(-1)
    w = torch.arange(gw).view(1, -1).expand(gh, gw).reshape(-1)
    image = torch.stack([torch.zeros_like(h), h, w], 1) + IMAGE_POSITION_OFFSET
    t = torch.arange(text)
    parts, ind = [torch.stack([t, t, t], 1)], [torch.full((text,), 3)]
    if grids:
        blocks, nxt = [], 0
        for rh, rw in grids:
            off = nxt + 1
            hh = torch.arange(rh).view(-1, 1).expand(rh, rw).reshape(-1)
            ww = torch.arange(rw).view(1, -1).expand(rh, rw).reshape(-1)
            blocks.append(torch.stack([torch.zeros_like(hh), hh, ww], 1) + off)
            nxt = off + max(rh, rw)
        r = torch.cat(blocks)
        parts.append(r - int(r.min()) + text)
        ind.append(torch.full((len(r),), 5))
    parts.append(image)
    ind.append(torch.full((gh * gw,), 2))
    return torch.cat(parts)[None], torch.cat(ind)[None]


def reference_forward(net: Ideogram46Transformer, x, context, timestep, grid, refs=None, grids=()):
    """The 4.6 transformer's forward (diffusers `Ideogram46Transformer2DModel.forward`, Apache-2.0) on diffusers'
    Ideogram 4 blocks: masked projections of the packed [text][references][image] sequence, both indicators."""
    import torch.nn.functional as F

    d = diffusers_ideogram4(net)
    pos, ind = pipeline_ids(context.shape[1], list(grids), grid)
    seq = ind.shape[1]
    b = x.shape[0]
    text = context.shape[1]
    hidden = torch.zeros(b, seq, net.cfg.in_channels)
    hidden[:, -x.shape[1]:] = x
    out_mask = (ind == 2).float()[..., None]
    llm_mask = (ind[:, :text] == 3).float()[..., None]
    hs = d.input_proj(hidden * out_mask) * out_mask
    t_cond = d.t_embedding(timestep).unsqueeze(1)
    adaln = F.silu(d.adaln_proj(t_cond))
    enc = F.pad(d.llm_cond_proj(d.llm_cond_norm(context * llm_mask)) * llm_mask, (0, 0, 0, seq - text))
    hs = hs + enc
    if refs is not None:
        rlen = text + refs.shape[1]
        rh = torch.cat([torch.zeros(b, text, refs.shape[-1]), refs], 1)
        rmask = (ind[:, :rlen] == 5).float()[..., None]
        hs = hs + F.pad(net.ref_latent_proj(rh * rmask) * rmask, (0, 0, 0, seq - rlen))
    hs = hs + net.embed_image_indicator((ind == 2).long()) + net.reference_latent_indicator((ind == 5).long())
    cos, sin = d.rotary_emb(pos)
    for block in d.layers:
        hs = block(hs, None, (cos, sin), adaln)
    return d.final_layer(hs, conditioning=adaln)[:, -x.shape[1]:]


class NetworkTest(unittest.TestCase):
    def test_text_to_image_matches_diffusers(self):
        net = tiny()
        gen = torch.Generator().manual_seed(1)
        x = torch.randn(1, 12, 128, generator=gen)
        ctx = torch.randn(1, 5, 48, generator=gen)
        t = torch.tensor([0.3])
        with torch.no_grad():
            ours = net(x, ctx, t, (3, 4))
            d = diffusers_ideogram4(net)
            pos, ind = pipeline_ids(5, [], (3, 4))
            full = torch.zeros(1, 17, 128)
            full[:, 5:] = x
            seg = torch.ones(1, 17, dtype=torch.long)
            text = torch.zeros(1, 17, 48)
            text[:, :5] = ctx  # Ideogram 4 takes the text features over the whole sequence
            theirs = d(full, t, text, pos, seg, ind, return_dict=False)[0][:, 5:]
        torch.testing.assert_close(ours, theirs, rtol=1e-4, atol=1e-5)

    def test_references_match_the_46_forward(self):
        net = tiny(2)
        gen = torch.Generator().manual_seed(3)
        x = torch.randn(1, 6, 128, generator=gen)
        ctx = torch.randn(1, 4, 48, generator=gen)
        grids = [(2, 3), (1, 2)]
        refs = torch.randn(1, 8, 512, generator=gen)
        t = torch.tensor([0.7])
        with torch.no_grad():
            ours = net(x, ctx, t, (2, 3), refs, grids)
            theirs = reference_forward(net, x, ctx, t, (2, 3), refs, grids)
            plain = net(x, ctx, t, (2, 3))
        torch.testing.assert_close(ours, theirs, rtol=1e-4, atol=1e-5)
        self.assertGreater(float((ours - plain).abs().max()), 1e-3)

    def test_positions(self):
        grids = [(2, 3), (4, 1)]
        pos, _ = pipeline_ids(7, grids, (2, 2))
        self.assertTrue(torch.equal(positions(7, grids, (2, 2)), pos[0]))
        self.assertEqual(positions(7, grids, (2, 2))[7].tolist(), [7, 7, 7])  # the first reference lands after the text


class ScheduleTest(unittest.TestCase):
    def official(self, steps: int, width: int, height: int) -> torch.Tensor:
        """ideogram-oss/ideogram4.6 `scheduler.py` with the 4.6 dev preset (mu 1.25, std 2.25, alpha 0.25), as sigmas."""
        mean = C.MU + C.ALPHA * math.log(width * height / (512 * 512))
        s = torch.linspace(0.0, 1.0, steps + 1, dtype=torch.float32).to(torch.float64)
        t = 1 - torch.special.expit(mean + C.STD * torch.special.ndtri(s))
        t = t.clamp(1.0 / (1 + math.exp(0.5 * 18.0)), 1.0 / (1 + math.exp(0.5 * -15.0))).float()
        return torch.cat([(1 - t).flip(0)[:-1], torch.zeros(1)])

    def test_sigmas_follow_the_release(self):
        from graft_core.sampling.model_sampling import SamplingSpec
        from graft_core.sampling.schedulers import make_sigmas

        from graft_core.families.ideogram46.family import SPEC

        for steps, w, h in ((12, 2048, 2048), (2, 1024, 1024), (3, 1824, 1024)):
            spec = SamplingSpec.of({"arch": "ideogram46", "sampling": C.sampling_block("dev")}, SPEC.arch)
            ms = spec.build(width=w, height=h)
            sig = make_sigmas(ms, "ideogram_logit_normal", steps)
            torch.testing.assert_close(sig.float(), self.official(steps, w, h), rtol=0, atol=2e-6)
            self.assertEqual(float(sig[-1]), 0.0)
            self.assertEqual(len(sig), steps + 1)

    def test_family_defaults(self):
        from graft_core.families.ideogram46.family import SPEC

        d = SPEC.sampling("ideogram46")
        self.assertEqual((d.steps, d.cfg, d.sampler, d.scheduler), (12, 1.0, "euler", "ideogram_logit_normal"))


class LatentTest(unittest.TestCase):
    def test_vae_statistics_in_flux2_channel_order(self):
        from graft_core.components.vae.ideogram46 import statistics

        shift, scale = statistics()
        for c, pr, pc in ((0, 0, 0), (5, 1, 0), (31, 1, 1), (17, 0, 1)):
            # FLUX.2 packing: channel c * 4 + 2 * row + column; Ideogram's tables: (2 * row + column) * 32 + c.
            self.assertEqual(shift[c * 4 + 2 * pr + pc], torch.tensor(C.LATENT_SHIFT[(2 * pr + pc) * 32 + c]))
            self.assertEqual(scale[c * 4 + 2 * pr + pc], torch.tensor(C.LATENT_SCALE[(2 * pr + pc) * 32 + c]))

    def test_pack_matches_the_pipeline(self):
        from graft_core.families.ideogram46.adapter import pack, pack_reference, unpack

        gen = torch.Generator().manual_seed(4)
        z = torch.randn(1, 32, 8, 12, generator=gen)  # the VAE's 32-channel latent
        flux2 = z.view(1, 32, 4, 2, 6, 2).permute(0, 1, 3, 5, 2, 4).reshape(1, 128, 4, 6)  # Graft's FLUX.2 packing
        tokens = pack(flux2)
        # The pipeline's output packing: (B, C, gh, p, gw, p) -> (B, gh, gw, p, p, C).
        want = z.view(1, 32, 4, 2, 6, 2).permute(0, 2, 4, 3, 5, 1).reshape(1, 24, 128)
        self.assertTrue(torch.equal(tokens, want))
        self.assertTrue(torch.equal(unpack(tokens, 4, 6), flux2))
        refs, grid = pack_reference(flux2)
        self.assertEqual(grid, (2, 3))
        want = z.view(1, 32, 2, 4, 3, 4).permute(0, 2, 4, 3, 5, 1).reshape(1, 6, 512)  # `_encode_reference_image`
        self.assertTrue(torch.equal(refs, want))


class SizeTest(unittest.TestCase):
    def test_refusals(self):
        import graft as g

        from graft_core.families.ideogram46.adapter import check_output, check_references

        check_output(128, 128)  # 2048 x 2048
        for h, w in ((8, 64), (600, 16), (300, 300), (16, 112)):  # a side under 256, over 8192, past 4096^2 pixels, 7:1
            with self.assertRaises(g.UserError) as err:
                check_output(h, w)
            self.assertIn("Ideogram 4.6 takes", str(err.exception))
        check_references([(64, 64)])
        with self.assertRaises(g.UserError):
            check_references([(63, 64)])  # not a multiple of 32 pixels
        with self.assertRaises(g.UserError) as err:
            check_references([(256, 256), (256, 256)])  # 2 x 16,384 tokens
        self.assertIn("20480", str(err.exception))

    def test_reference_fit(self):
        from graft_core.families.ideogram46.nodes import reference_size

        self.assertEqual(reference_size(1000, 750), (992, 736))
        w, h = reference_size(6000, 4000)
        self.assertTrue(w * h <= 4096 * 4096 and w % 32 == 0 and h % 32 == 0)


class HeaderTest(unittest.TestCase):
    def header(self, **drop):
        from types import SimpleNamespace

        net = tiny()
        head = {}
        for k, v in net.state_dict().items():
            head["model.diffusion_model." + k] = SimpleNamespace(shape=tuple(v.shape), dtype="BF16")
        head["model.diffusion_model.layers.0.attention.comfy_attention.config"] = SimpleNamespace(shape=(4,), dtype="U8")
        for k in drop:
            head.pop("model.diffusion_model." + k.replace("__", "."))
        return head

    def test_single_file_sizes(self):
        from graft_core.families.ideogram46.inspect import detect

        info = detect(self.header())
        self.assertEqual((info.prefix, info.storage, info.config), ("model.diffusion_model.", "bf16", TINY))

    def test_other_layouts_are_refused(self):
        from graft_core.families.ideogram46.inspect import NotIdeogram46, detect

        with self.assertRaisesRegex(NotIdeogram46, "Ideogram 4 transformer"):
            detect(self.header(ref_latent_proj__weight=1))
        head = self.header()
        head["model.diffusion_model.layers.0.attention.to_q.weight"] = head.pop("model.diffusion_model.layers.0.attention.qkv.weight")
        with self.assertRaisesRegex(NotIdeogram46, "diffusers-layout"):
            detect(head)

    def test_int8_file_loads(self):
        import tempfile
        from pathlib import Path

        from graft_core.families.ideogram46.loaders import build
        from graft_core_dev.tiny import writers

        net = tiny(6)
        with tempfile.TemporaryDirectory() as tmp:
            weights = {k: v.detach() for k, v in net.state_dict().items()}
            layers = [k[: -len(".weight")] for k, v in weights.items() if k.startswith("layers.") and k.endswith(".weight") and v.ndim == 2]
            path = writers.write_quantized(Path(tmp) / "tiny-ideogram46-int8.safetensors", weights, "int8", convrot=16, layers=layers)
            model = build(str(path), compute_dtype=torch.float32)
            gen = torch.Generator().manual_seed(7)
            x, ctx = torch.randn(1, 4, 128, generator=gen), torch.randn(1, 3, 48, generator=gen)
            with torch.no_grad():
                a = model(x, ctx, torch.tensor([0.5]), (2, 2))
                b = net(x, ctx, torch.tensor([0.5]), (2, 2))
            self.assertLess(float((a - b).abs().max() / b.abs().max()), 0.05)


class LoraKeysTest(unittest.TestCase):
    def test_diffusers_names_land_in_the_fused_qkv(self):
        from graft_core.families.ideogram46.lora_keys import _index
        from graft_core.families.ideogram46 import lora_keys
        from graft_core.loras import targets as t

        net = tiny()
        shapes = t.weight_shapes(net)
        original = lora_keys._shapes
        lora_keys._shapes = lambda base: shapes
        try:
            index = _index(None)
        finally:
            lora_keys._shapes = original
        q = index.sources["layers.0.attention.to_q"].targets[0]
        v = index.sources["layers.0.attention.to_v"].targets[0]
        self.assertEqual(q.module, "layers.0.attention.qkv")
        self.assertEqual((q.into, v.into), ((0, 256), (512, 256)))
        self.assertEqual(index.sources["layers.1.attention.to_out.0"].targets[0].module, "layers.1.attention.o")
        self.assertIn("layers.0.attention.qkv", index.sources)
        self.assertIn("layers.0.adaln_modulation", index.sources)


class TextTest(unittest.TestCase):
    def test_taps_interleave_as_the_pipeline(self):
        from graft_core.families.ideogram46.text import RECIPE, TAPS, interleave

        self.assertEqual(TAPS, (1, 4, 7, 10, 13, 16, 19, 22, 25, 28, 31, 34, 36))
        self.assertTrue(RECIPE.taps.prenorm_last)
        states = [torch.randn(1, 5, 8) for _ in range(13)]
        want = torch.stack(states, dim=-1).reshape(1, 5, 8 * 13)  # the pipeline: stack(..., -1).flatten(-2)
        self.assertTrue(torch.equal(interleave(torch.stack(states, dim=1)[0]), want[0]))

    def test_edit_drops_the_generation_prompt(self):
        import graft as g

        from graft_core.conditioning import references
        from graft_core.families.ideogram46.text import conditioning, text_of

        features = torch.randn(1, 9, 48)
        cond = conditioning(features, "ideogram46")
        self.assertEqual(text_of(cond.entries[0]).shape[1], 9)
        edit = references.add(cond, torch.zeros(1, 128, 4, 4))
        self.assertTrue(torch.equal(text_of(edit.entries[0]), features[:, :6]))
        self.assertIsInstance(edit, g.ConditioningValue)


class MagicPromptTest(unittest.TestCase):
    def test_turns(self):
        from graft_core.families.ideogram46 import prompt as P

        self.assertEqual(P.lowest_terms(2048, 2048), "1:1")
        self.assertEqual(P.lowest_terms(1824, 1024), "57:32")
        self.assertEqual(P.lowest_terms(7000, 1000), "6:1")
        self.assertEqual(P.text_to_image_turn("1:1", "a cat"), "Aspect ratio: 1:1\nPrompt: a cat")
        self.assertEqual(P.image_to_image_turn("make it red", [(640, 480), (100, 700)]),
                         "REFERENCE IMAGE ASPECT RATIOS:\n  image 1: 4:3\n  image 2: 1:6\n\nUSER PROMPT:\nmake it red")

    def test_answers(self):
        from graft_core.families.ideogram46 import prompt as P

        self.assertEqual(P.parse_brief('```json\n{"aspect_ratio": "1:1", "prompt": "a brief"}\n```'), "a brief")
        answer = ('{"aspect_ratio":"1:1","high_level_description":"x","compositional_deconstruction":{"background":"b","elements":'
                  '[{"desc":"sign","bbox":[1,2,3,4],"text":"HELLO","type":"text"}]}}')
        self.assertEqual(P.parse_caption(answer), '{"high_level_description":"x","compositional_deconstruction":{"background":"b",'
                                                  '"elements":[{"type":"text","text":"HELLO","desc":"sign"}]}}')
        edit = '{"target_canvas":{"w":1},"instruction_caption":{"style_that_stay_the_same":[],"high_level_instruction":"red","x":1}}'
        self.assertEqual(P.parse_instruction(edit), '{"instruction_caption":{"high_level_instruction":"red","style_that_stay_the_same":[]}}')
        with self.assertRaises(P.PromptError):
            P.parse_caption("not json")

    def test_hooks_add_the_lora_only_inside(self):
        from types import SimpleNamespace

        from graft_core.families.ideogram46 import prompt as P

        torch.manual_seed(0)
        lin = torch.nn.Linear(16, 12, bias=False).to(torch.bfloat16)
        model = torch.nn.Module()
        model.layers = torch.nn.ModuleList([torch.nn.Module()])
        model.layers[0].self_attn = torch.nn.Module()
        model.layers[0].self_attn.q_proj = lin
        llm = SimpleNamespace(model=model, _encoder=None)
        a, b = torch.randn(4, 16), torch.randn(12, 4)
        x = torch.randn(3, 16, dtype=torch.bfloat16)
        before = lin(x)
        with P.hooked(llm, {"model.layers.0.self_attn.q_proj": (a, b)}, {"model.layers.0.self_attn.q_proj": 0.25}):
            inside = lin(x)
        merged = torch.nn.functional.linear(x.float(), lin.weight.float() + 0.25 * (b @ a))
        torch.testing.assert_close(inside.float(), merged, rtol=0.03, atol=0.05)
        self.assertTrue(torch.equal(lin(x), before))
        with self.assertRaises(P.PromptError):
            with P.hooked(llm, {"model.layers.0.self_attn.q_proj": (torch.randn(4, 8), b)}, {"model.layers.0.self_attn.q_proj": 1.0}):
                pass
        # Without an attached vision tower (a call without pictures) the tower's targets are left out.
        with P.hooked(llm, {"visual.blocks.0.attn.qkv": (a, b)}, {"visual.blocks.0.attn.qkv": 1.0}):
            self.assertTrue(torch.equal(lin(x), before))

    def test_comfy_lora_file(self):
        import tempfile
        from pathlib import Path

        from safetensors.torch import save_file

        from graft_core.families.ideogram46 import prompt as P

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "magic.safetensors"
            base = "text_encoders.transformer.model.layers.0.self_attn.q_proj"
            save_file({f"{base}.lora_A.weight": torch.ones(8, 16), f"{base}.lora_B.weight": torch.ones(12, 8), f"{base}.alpha": torch.tensor(2.0),
                       "text_encoders.transformer.visual.blocks.0.attn.qkv.lora_A.weight": torch.ones(8, 4),
                       "text_encoders.transformer.visual.blocks.0.attn.qkv.lora_B.weight": torch.ones(6, 8),
                       "text_encoders.transformer.visual.blocks.0.attn.qkv.alpha": torch.tensor(2.0)}, str(path))
            weights, scales = P.read_lora(path)
            self.assertEqual(set(weights), {"model.layers.0.self_attn.q_proj", "visual.blocks.0.attn.qkv"})
            self.assertEqual(scales["model.layers.0.self_attn.q_proj"], 0.25)
            with self.assertRaisesRegex(P.PromptError, "system prompts"):
                P.system_prompts(path)
            (Path(tmp) / "system_prompts.json").write_text('{"text_to_image_brief":{"text":"a"},"text_to_image_caption":{"text":"b"},'
                                                           '"image_to_image":{"text":"c"}}', encoding="utf-8")
            self.assertEqual(P.system_prompts(path)[P.IMAGE_TO_IMAGE], "c")


class CaptionTest(unittest.TestCase):
    def test_key_order_and_colours(self):
        import json

        from graft_core.families.ideogram46 import prompt as P

        text = P.caption(description="A cat holds a sign.", style="photo", aesthetics="warm", lighting="soft daylight", look="50 mm, f/2",
                         medium="photograph", colours="#aa0000, #FFFFFF", background="a kitchen",
                         elements='text: "hello world" | black marker on cardboard | #000000\na ginger cat | #D2691E')
        data = json.loads(text)
        self.assertEqual(list(data), ["high_level_description", "style_description", "compositional_deconstruction"])
        self.assertEqual(list(data["style_description"]), ["aesthetics", "lighting", "photo", "medium", "color_palette"])
        self.assertEqual(data["style_description"]["color_palette"], ["#AA0000", "#FFFFFF"])
        self.assertEqual(data["compositional_deconstruction"]["elements"],
                         [{"type": "text", "text": "hello world", "desc": "black marker on cardboard", "color_palette": ["#000000"]},
                          {"type": "obj", "desc": "a ginger cat", "color_palette": ["#D2691E"]}])
        self.assertNotIn(" ", text.replace("A cat holds a sign.", "").split('"elements"')[0].replace("soft daylight", "")
                         .replace("50 mm, f/2", "").replace("a kitchen", ""))
        art = json.loads(P.caption(description="d", style="art", aesthetics="", lighting="", look="ink wash", medium="", colours="",
                                   background="", elements=""))
        self.assertEqual(art["style_description"], {"art_style": "ink wash"})
        for bad in ("#12345", "red"):
            with self.assertRaises(P.PromptError):
                P.caption(description="d", style="art", aesthetics="", lighting="", look="x", medium="", colours=bad, background="", elements="")
        with self.assertRaises(P.PromptError):
            P.caption(description="d", style="art", aesthetics="", lighting="", look="x", medium="", colours="", background="",
                      elements="a | #000000 #111111 #222222 #333333 #444444 #555555")


class SnapbackTest(unittest.TestCase):
    def pictures(self):
        rng = np.random.default_rng(0)
        ref = (rng.random((96, 128, 3)) * 255).astype(np.uint8)
        out = ref.copy()
        out[30:60, 40:80] = 255 - out[30:60, 40:80]  # the edit
        out = np.clip(out.astype(int) + 3, 0, 255).astype(np.uint8)  # and a slight shade everywhere
        return out, ref

    def test_unchanged_pixels_come_back(self):
        from graft_core.families.ideogram46.snapback import snapback

        out, ref = self.pictures()
        res = snapback(out, ref, feather=10)
        self.assertTrue(np.array_equal(res[:5, :5], ref[:5, :5]))  # far from the edit: the reference
        self.assertGreater(np.abs(res[45, 60].astype(int) - ref[45, 60].astype(int)).mean(), 50)  # in it: the edit

    def test_ellipse_is_opencvs(self):
        from graft_core.families.ideogram46.snapback import ellipse

        self.assertEqual(ellipse(5).astype(int).tolist(),
                         [[0, 0, 1, 0, 0], [1, 1, 1, 1, 1], [1, 1, 1, 1, 1], [1, 1, 1, 1, 1], [0, 0, 1, 0, 0]])

    @unittest.skipUnless(importlib.util.find_spec("cv2"), "OpenCV is not installed")
    def test_matches_the_release(self):
        import cv2

        from graft_core.families.ideogram46.snapback import ellipse, from_lab, snapback, to_lab

        for size in (7, 21, 121):
            self.assertTrue(np.array_equal(ellipse(size), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size)).astype(bool)))
        rgb = np.random.default_rng(1).random((8, 8, 3)).astype(np.float32)
        np.testing.assert_allclose(to_lab(rgb), cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB), atol=0.3)  # OpenCV's tables round
        np.testing.assert_allclose(from_lab(to_lab(rgb)), rgb, atol=1e-4)
        out, ref = self.pictures()
        want = release_snapback(out, ref)
        got = snapback(out, ref)
        self.assertLess(np.abs(got.astype(int) - want.astype(int)).max(), 4)


def release_snapback(out_u8, ref_u8, threshold=15.0, blur=8.0, feather=60.0):
    """diffusers `diff_snapback` (Apache-2.0) on arrays, with OpenCV."""
    import cv2

    out, ref = out_u8.astype(np.float32), ref_u8.astype(np.float32)
    d = cv2.GaussianBlur(np.abs(out - ref).mean(-1), (0, 0), blur)
    core = (d >= threshold).astype(np.uint8)
    dist = cv2.distanceTransform(1 - core, cv2.DIST_L2, 5)
    a = np.clip(1.0 - dist / feather, 0.0, 1.0)
    a = a * a * (3 - 2 * a)
    ksz = 2 * max(int(round(feather)), 1) + 1
    ring = cv2.dilate(core, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksz, ksz))).astype(bool) & ~core.astype(bool)
    if ring.sum() > 50:
        lo = cv2.cvtColor(out.astype(np.uint8).astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)
        lr = cv2.cvtColor(ref.astype(np.uint8).astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)
        for c in range(3):
            lo[..., c] += float(lr[..., c][ring].mean() - lo[..., c][ring].mean())
        out = (cv2.cvtColor(lo, cv2.COLOR_LAB2RGB).clip(0, 1) * 255).round().astype(np.float32)
    a = a[..., None]
    return (ref * (1 - a) + out * a).clip(0, 255).astype(np.uint8)


if __name__ == "__main__":
    unittest.main()
