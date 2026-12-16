"""Models whose weights are streamed compute on the card, also when no block of them fits it: their inputs go there.

With another program on the card the streamer may keep none of a model's blocks, so between calls all of its large weights
are on the CPU. Every encoder, language model and VAE helper that places its own inputs runs here on tiny random networks on
a stand-in card (`tiny.fake_cuda`): whole on it, streamed with all, some and no blocks resident. The results must be the
plain CPU run's, bit for bit. Also: an embedding table kept quantised in host RAM, files without a final norm, encoders
built with fewer layers (down to one), pictures through the vision tower, the static key-value cache, and a manager that
finds nothing free.
"""

from __future__ import annotations

import sys
import tempfile
import traceback
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest import mock

import torch
from torch import nn

from graft_core_dev.tiny.fake_cuda import CARD, FakeCuda, manager

# The tiny networks count as large ones: weights over 1 KiB are streamed (the norms and biases stay on the card) and a stack
# is split into blocks whatever its share beside the full-size vocabularies.
TINY = {"SMALL": 1024, "STACK_SHARE": 0.0}
PLANS = ("whole", "all", "some", "none")


def tiny_blocks() -> Any:
    from graft_worker.models import offload

    return mock.patch.multiple(offload, **TINY)


def _flat(out: Any) -> list[torch.Tensor]:
    return [out] if isinstance(out, torch.Tensor) else list(out)


def _place(module: nn.Module, plan: str) -> Any:
    """`module` on the card as `plan` says; the streamer, or None for a whole module."""
    from graft_worker.models import offload

    if plan == "whole":
        offload.to_device(torch, module, CARD)
        return None
    s = offload.install(torch, module, CARD, available=None if plan == "all" else 0, depth=0 if plan == "some" else 2)
    sizes = [b.size for b in s.blocks]
    if plan == "some":  # networks of one or two blocks have no such plan: they run as with none
        tries = [s.rest_size + s.scratch + sum(sizes) * k // 20 for k in range(1, 20)]
        s.replan(next((t for t in tries if 0 < len(offload.plan(sizes, s.scratch, s.rest_size, t, 0)[0]) < len(sizes)), 0))
    resident = sum(b.resident for b in s.blocks)
    if not {"all": resident == len(sizes), "some": resident > 0 or len(sizes) < 3 or max(sizes) * 2 > sum(sizes), "none": resident == 0}[plan]:
        raise AssertionError(f"{resident} of {len(sizes)} blocks resident")
    return s


def same(problems: list[str], name: str, load: Callable[[], nn.Module], call: Callable[[nn.Module], Any], plans: tuple[str, ...] = PLANS) -> None:
    """`call` on the module of `load` gives on the card, for every plan, what it gives on the CPU."""
    with torch.inference_mode():
        want = _flat(call(load()))
    for plan in plans:
        module = load()
        try:
            with tiny_blocks(), FakeCuda() as card, torch.inference_mode():
                s = _place(module, plan)
                got = [t.cpu() if card.holds(t) else t for t in _flat(call(module))]
                if s is not None:
                    s.remove()
                    left = [n for n, p in module.named_parameters() if card.holds(p)]
                    if left:
                        problems.append(f"{name}, {plan}: {len(left)} weights left on the card after streaming ({left[:2]})")
        except Exception as err:  # noqa: BLE001 - every case is reported
            at = traceback.extract_tb(err.__traceback__)
            where = next((f"{Path(f.filename).name}:{f.lineno}" for f in reversed(at) if "graft_" in f.filename and "fake_cuda" not in f.filename), "?")
            problems.append(f"{name}, {plan}: {type(err).__name__} at {where}: {str(err)[:140]}")
            continue
        if len(got) != len(want) or not all(torch.equal(a, b) for a, b in zip(got, want)):
            problems.append(f"{name}, {plan}: the result differs from the CPU run")


# ---- decoder LLMs: encode, generate, pictures ----

IDS = [11, 25, 301, 7, 4999, 42, 1234, 9]


def _decoders(problems: list[str], root: Path) -> None:
    from graft_core.text.generate import generate_ids, load_llm
    from graft_core.text.load import build
    from graft_core.text.registry import inspect
    from graft_core.text.run import encode_ids
    from graft_core.text.spec import TapSpec
    from graft_core_dev.text_check import tiny_model
    from graft_core_dev.tiny.writers import write_quantized, write_safetensors

    state = {f"model.{k}": v.detach().clone() for k, v in tiny_model("qwen3").state_dict().items()}
    plain = write_safetensors(root / "llm.safetensors", state)
    no_norm = write_safetensors(root / "no-norm.safetensors", {k: v for k, v in state.items() if k != "model.norm.weight"})
    int8 = write_quantized(root / "int8.safetensors", state, "int8")

    def taps(*layers: int, **kw: Any) -> Callable[[nn.Module], Any]:
        spec = TapSpec(layers=layers, combine="single" if len(layers) == 1 else "concat", **kw)
        return lambda m: [*encode_ids(m, IDS, spec).extras["taps"], *encode_ids(m, IDS[:3], spec).extras["taps"]]

    def encoder(path: Path, layers: int | None = None) -> Callable[[], nn.Module]:
        return lambda: build(inspect(path, prefer="qwen3"), path, layers=layers)

    same(problems, "encode", encoder(plain), taps(0, 2, -1))
    same(problems, "encode, no final norm in the file", encoder(no_norm), taps(-2))
    same(problems, "encode, 2 of 4 layers", encoder(plain, 2), taps(2))
    same(problems, "encode, 1 of 4 layers", encoder(plain, 1), taps(1))
    table = encoder(int8)().model.embed_tokens
    if not getattr(table, "host", False):
        problems.append("the quantised embedding table of the int8 file is not kept in host RAM: that case is not checked")
    same(problems, "encode, quantised embedding table in host RAM", encoder(int8), taps(0, 2, -1))

    def text(cache: bool, **kw: Any) -> Callable[[nn.Module], Any]:
        def call(llm: Any) -> torch.Tensor:
            llm.set_fast(bool(kw.get("fast")))
            return torch.tensor(generate_ids(llm, IDS, {"max_new_tokens": 6, "greedy": True, "eos": (-1,), "cache": cache}))

        return call

    same(problems, "generate", lambda: load_llm(plain, prefer="qwen3"), text(True))
    same(problems, "generate without a cache", lambda: load_llm(plain, prefer="qwen3"), text(False))
    same(problems, "generate, quantised embedding table in host RAM", lambda: load_llm(int8, prefer="qwen3"), text(True))

    from graft_core.text import generate as gen

    with tiny_blocks(), FakeCuda(), torch.inference_mode():
        llm = load_llm(plain, prefer="qwen3")
        _place(llm, "none")
        llm.cache_len = 16
        if (kind := type(llm.new_cache()).__name__) != "StaticCache":
            problems.append(f"generate with no block resident takes a {kind}, not the static cache the card gets")
        llm.set_fast(True)
        call = llm._decode_call(torch.tensor([[1]]), llm.new_cache(), CARD)
        if isinstance(call, gen._Compiled):
            problems.append("a streamed model decodes through a recorded graph, which cannot follow weights that move")

    # the manager, with nothing free on the card: the plan of the failing run
    with tiny_blocks(), FakeCuda(free=0) as card, torch.inference_mode():
        models = manager(card)
        e = models.get("encoder", load=encoder(plain), bytes_hint=1 << 30, label="encoder")
        want = encode_ids(encoder(plain)(), IDS, TapSpec(layers=(-2,))).embeds
        try:
            with models.use(e):
                said = e.hooks.describe()
                got = encode_ids(e.module, IDS, TapSpec(layers=(-2,))).embeds
            if "0 resident" not in said or "plan for 0 MB" not in said:
                problems.append(f"nothing free on the card, but the plan is: {said}")
            if not torch.equal(got, want):
                problems.append("manager with nothing free: the result differs from the CPU run")
        except RuntimeError as err:
            problems.append(f"manager with nothing free: {str(err)[:140]}")


def _pictures(problems: list[str], root: Path) -> None:
    from graft_core.text.generate import generate_ids, load_llm
    from graft_core.text.load import build
    from graft_core.text.recipe import template
    from graft_core.text.registry import inspect
    from graft_core.text.run import encode
    from graft_core.text.spec import Recipe, TapSpec
    from graft_core.text.vision.processing import IMAGE, expand
    from graft_core_dev.text_check import write_layouts  # noqa: F401 - the same tiny sizes
    from graft_core_dev.tiny.writers import write_quantized
    from graft_core_dev.vision_check import tiny_vl, write_vl

    fam = "qwen3_vl"
    file = write_vl(fam, tiny_vl(fam), root)["vl"]
    picture = torch.rand(1, 64, 96, 3, generator=torch.Generator().manual_seed(3))
    render = template("<|im_start|>user\n{}<|im_end|>\n", image_block=IMAGE)
    recipe = Recipe(id="stream-devices", version=1, render=render, taps=TapSpec(layers=(0, -2), combine="concat"))

    def load() -> nn.Module:
        return build(inspect(file, prefer=fam), file)

    def pictures(m: nn.Module) -> Any:
        return [encode(m, recipe, ["a fox"], images=[[picture]]).embeds[0], encode(m, recipe, ["a fox"]).embeds[0]]

    same(problems, "encode with a picture", load, pictures)

    from safetensors.torch import load_file

    state = load_file(str(file))
    language = {k[: -len(".weight")] for k, v in state.items() if "language_model" in k and k.endswith(".weight") and v.ndim == 2}
    quant = write_quantized(root / "vl-int8.safetensors", state, "int8", layers=language)
    same(problems, "encode with a picture, quantised embedding table in host RAM", lambda: build(inspect(quant, prefer=fam), quant), pictures)

    ids, types, vision = expand(fam, render("a fox", [picture], None).text, [picture], [])

    def look(llm: Any) -> torch.Tensor:
        with llm.looking((vision, types)):
            return torch.tensor(generate_ids(llm, ids, {"max_new_tokens": 4, "greedy": True, "eos": (-1,)}))

    same(problems, "generate with a picture", lambda: load_llm(file, prefer=fam), look)


# ---- the other encoders ----


def _filled(module: nn.Module, seed: int = 5) -> nn.Module:
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for n, p in module.named_parameters():
            if p.is_floating_point() and p.ndim > 1 and "norm" not in n:
                p.copy_(torch.randn(p.shape, generator=gen) * 0.1)
    return module.eval().requires_grad_(False)


def _clip(projection: bool = False, hidden: int = 64) -> nn.Module:
    from transformers import CLIPTextConfig, CLIPTextModel, CLIPTextModelWithProjection

    cfg = CLIPTextConfig(vocab_size=49408, hidden_size=hidden, intermediate_size=96, num_hidden_layers=3, num_attention_heads=2, projection_dim=hidden)
    return _filled((CLIPTextModelWithProjection if projection else CLIPTextModel)(cfg))


def _text_encoders(problems: list[str], _root: Path) -> None:
    from transformers import T5Config, T5EncoderModel

    from graft_core.conditioning.sdxl_text import encode_sdxl
    from graft_core.configs import load_config
    from graft_core.families.sd15.text import encode_sd15
    from graft_core.flux.text import clip_pooled, t5_hidden
    from graft_core.text.encoders import forward_taps

    raw = dict(load_config("t5-xxl"), d_model=64, d_ff=96, d_kv=16, num_heads=2, num_layers=3)
    same(problems, "FLUX T5", lambda: _filled(T5EncoderModel(T5Config.from_dict(raw))), lambda m: t5_hidden(m, "a fox", 16)[0])
    same(problems, "FLUX CLIP-L", _clip, lambda m: clip_pooled(m, "a fox"))
    same(problems, "SD 1.5 CLIP-L", _clip, lambda m: encode_sd15(m, "a (fox:1.2)").context)

    class Pair(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.clip_l, self.clip_g = _clip(), _clip(True, 96)

    def both(m: Any) -> Any:
        out = encode_sdxl(m.clip_l, m.clip_g, "a (fox:1.2)")
        return [out.context, out.pooled]

    same(problems, "SDXL CLIP-L + CLIP-G", Pair, both)

    from graft_core.text.encoders import umt5
    from graft_core_dev.families.wan import tiny_text_encoder

    def holder() -> nn.Module:
        enc = nn.Module()
        enc.model = tiny_text_encoder(1).requires_grad_(False)
        enc.info = SimpleNamespace(kind="umt5")
        return enc

    assert umt5.parts
    for taps in ([(2, "norm", 1)], [(0, "embed", -1), (1, "layer", 0)]):
        same(problems, f"T3 encoders (umT5), tap {taps[-1][0]}", holder, lambda m, taps=taps: forward_taps(m, torch.tensor([[4, 5, 6, 1]]), None, None, taps))


def _other_encoders(problems: list[str], root: Path) -> None:
    import graft as g

    from graft_core.families.wan import nodes as wan_nodes
    from graft_core.families.wan.humo import audio as humo
    from graft_core.families.wan.infinitetalk import audio as talk
    from graft_core.families.wan.s2v import audio as s2v
    from graft_core.text.vision import towers
    from graft_core_dev.families import wan, wan_it, wan_mh, wan_s2v
    from graft_core_dev.tiny.writers import write_safetensors

    gen = torch.Generator().manual_seed(1)
    picture = torch.rand(1, 40, 40, 3, generator=gen)
    sound = g.AudioValue(waveform=torch.randn(1, 1, 16000, generator=gen) * 0.1, sample_rate=16000)
    same(problems, "Wan CLIP vision", lambda: wan.tiny_clip_vision(2).requires_grad_(False), lambda m: wan_nodes.clip_features(m, picture))
    same(problems, "HuMo Whisper", lambda: wan_mh.tiny_whisper(2).requires_grad_(False), lambda m: humo.features(m, sound))
    wave = write_safetensors(root / "wav.safetensors", wan_s2v.tiny_wav2vec2(1))
    same(problems, "S2V wav2vec2", lambda: s2v.build(wave), lambda m: s2v.hidden_states(m, s2v.prepare(sound)))
    base = write_safetensors(root / "wav-base.safetensors", wan_it.tiny_wav2vec2(1))
    same(problems, "InfiniteTalk wav2vec2", lambda: s2v.build(base), lambda m: talk.frame_states(m, talk.prepare(sound), 25.0))

    vision = write_safetensors(root / "clip-vision.safetensors", dict(wan.tiny_clip_vision(2).state_dict()))
    same(problems, "image encoder", lambda: towers.load_image_encoder(vision),
         lambda m: towers.encode_images(m, [picture], hidden_layer=-2, size={"shortest_edge": 28}, crop_size={"height": 28, "width": 28})["hidden"])
    _florence(problems)


def _florence(problems: list[str]) -> None:
    from transformers import Florence2Config, Florence2ForConditionalGeneration

    from graft_core.text.captioning import florence

    vocab = 1100
    vision = dict(embed_dim=[16, 32, 32, 64], num_heads=[1, 2, 2, 4], num_groups=[1, 2, 2, 4], depths=[1, 1, 1, 1], projection_dim=64, drop_path_rate=0.0)
    text = dict(model_type="bart", vocab_size=vocab, d_model=64, encoder_layers=2, decoder_layers=2, encoder_attention_heads=2,
                decoder_attention_heads=2, encoder_ffn_dim=96, decoder_ffn_dim=96, max_position_embeddings=1024, bos_token_id=0, eos_token_id=2,
                pad_token_id=1, decoder_start_token_id=2)

    class Words:
        bos_token_id, eos_token_id, pad_token_id = 0, 2, 1

        def __call__(self, _text: str, **_kw: Any) -> Any:
            return SimpleNamespace(input_ids=torch.tensor([[0, 5, 6, 7, 2]]))

        def convert_tokens_to_ids(self, _t: str) -> int:
            return vocab - florence.BINS

        def decode(self, ids: list[int], **_kw: Any) -> str:
            return " ".join(map(str, ids))

    picture = torch.rand(48, 48, 3, generator=torch.Generator().manual_seed(2))

    def load() -> nn.Module:
        cfg = Florence2Config(vision_config=vision, text_config=text, image_token_id=vocab - 1, tie_word_embeddings=True)
        return florence.Florence(_filled(getattr(florence, "model_class", lambda: Florence2ForConditionalGeneration)()(cfg)), Words())

    same(problems, "Florence-2", load, lambda m: torch.tensor([ord(c) for c in m.run(picture, "caption", max_new_tokens=6, num_beams=2)["text"]]))


# ---- VAEs ----


def _vaes(problems: list[str], _root: Path) -> None:
    from diffusers import AutoencoderKL

    from graft_core.components.vae import flux2
    from graft_core.components.vae import wan as wvae
    from graft_core.loading import vae as kl
    from graft_core.tiled.vae import TileCodec
    from graft_core_dev.families.moss import tiny_vae

    gen = torch.Generator().manual_seed(1)
    picture, latent = torch.rand(1, 3, 32, 32, generator=gen), torch.randn(1, 4, 8, 8, generator=gen)

    def small() -> nn.Module:
        torch.manual_seed(3)
        return AutoencoderKL(block_out_channels=(32, 32), down_block_types=("DownEncoderBlock2D",) * 2, up_block_types=("UpDecoderBlock2D",) * 2,
                             latent_channels=4, norm_num_groups=8).eval().requires_grad_(False)

    same(problems, "KL VAE encode", small, lambda m: kl.encode(m, picture))
    same(problems, "KL VAE decode", small, lambda m: kl.decode(m, latent))
    same(problems, "tiled upscale encode", small, lambda m: TileCodec.encode(SimpleNamespace(vae=m, custom=None), picture))
    same(problems, "FLUX.2 VAE", lambda: tiny_vae(1).requires_grad_(False), lambda m: [z := flux2.encode(m, picture), flux2.decode(m, z)])

    def wan_vae() -> nn.Module:
        torch.manual_seed(4)
        cfg = wvae.WanVaeConfig(z_dim=16, enc_dim=16, dec_dim=16, in_channels=3, out_channels=3, residual=False, dim_mult=(1, 2, 2, 2),
                                num_res_blocks=1, temporal_down=(False, True, True), kt=3, has_encoder=True)
        return wvae.WanVAE(cfg).eval().requires_grad_(False)

    same(problems, "Wan VAE", wan_vae, lambda m: [z := wvae.encode(m, torch.rand(1, 3, 5, 32, 32, generator=torch.Generator().manual_seed(2))),
                                                  wvae.decode_all(m, z)])


def _h3_vaes(problems: list[str], _root: Path) -> None:
    from graft_core.families.h3 import audio_vae, video_vae
    from graft_core.families.h3_image import vae as image_vae
    from graft_core_dev.families import h3

    gen = torch.Generator().manual_seed(1)
    picture, sound = torch.rand(1, 3, 64, 64, generator=gen), torch.randn(1, 2, 8000, generator=gen) * 0.1
    for k, (name, code, x) in enumerate((("video", video_vae, picture[:, :, None]), ("image", image_vae, picture), ("audio", audio_vae, sound))):
        same(problems, f"MiniMax H3 {name} VAE", lambda k=k: h3.modules(1)[k].eval().requires_grad_(False),
             lambda m, code=code, x=x: [z := code.encode(m, x), code.decode(m, z)])


def check() -> list[str]:
    problems: list[str] = []
    with tempfile.TemporaryDirectory(prefix="graft-stream-devices-") as d:
        for part in (_decoders, _pictures, _text_encoders, _other_encoders, _vaes, _h3_vaes):
            part(problems, Path(d))
    return problems


def run(family: Any, ctx: Any) -> list[str]:
    return check() if family.NAME == "wan" else []


if __name__ == "__main__":
    found = check()
    print("\n".join(f"FAIL {p}" for p in found) or "stream devices: OK")
    sys.exit(1 if found else 0)
