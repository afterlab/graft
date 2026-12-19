"""Harness file of Wan 2.2 S2V (families/wan/s2v, arch wan21.s2v): a tiny S2V DiT in the release names (causal audio
encoder, audio injectors with AdaLayerNorm, pose cond_encoder, FramePack motion projections), a tiny wav2vec2 in the
transformers CTC layout of the single-file release (weight_g / weight_v, lm_head), the tiny umT5, Wan 2.1 VAE and LoRA of
the Wan harness, and the chains: the first clip (reference, speech, no pose, no motion), the second clip continuing from
the first one's video with a pose video, LoRA 0 / 1.

Offline check beyond check_family (CPU, no weights): `oracle()` compares the network with the official
WanModel_S2V of Wan-Video/Wan2.2 (rev 1ea34ff, `wan/modules/s2v`, Apache-2.0; imported from a checkout named by
`WAN22_SRC`, flash attention replaced by SDPA) on the same tiny weights, with and without motion frames.

    WAN22_SRC=<checkout> python -c "from graft_core_dev.families import wan_s2v; raise SystemExit(wan_s2v.oracle())"
"""

from __future__ import annotations

from pathlib import Path

NAME = "wan_s2v"
PLUGIN = "python/plugins/graft-core-nodes"
EXAMPLES: list[str] = []
DRY = ("model",)
MODEL_FOLDER = "wan"
SIZE = 64  # an 8 x 8 latent: FramePack's 1/4 projection needs 8 latent rows
LENGTH = 8  # frames per clip (4n): 2 latent frames
AUDIO_DIM, AUDIO_LAYERS = 64, 2  # tiny wav2vec2: 64 wide, 2 layers (3 hidden states)

_VIDEO0 = (LENGTH - 3, SIZE, SIZE, 3)
SHAPES = {"clip0": {"decode.video": _VIDEO0}, "clip1": {"decode1.video": (2 * LENGTH - 3, SIZE, SIZE, 3)},
          "lora0": {"decode.video": _VIDEO0}, "lora1": {"decode.video": _VIDEO0}}
EQUAL = [("clip0", "decode.video", "lora0", "decode.video")]
DIFFERENT = [("clip0", "decode.video", "lora1", "decode.video"), ("clip0", "sample.latent", "clip1", "sample1.latent")]


def tiny_config(**kw):
    from graft_core.families.wan.network import WanConfig
    from graft_core.families.wan.s2v.network import S2VConfig

    base = WanConfig(dim=256, in_dim=16, out_dim=16, ffn_dim=512, num_layers=3, num_heads=2, text_dim=64, freq_dim=256)
    return S2VConfig(**{**dict(base=base, audio_dim=AUDIO_DIM, audio_layers=AUDIO_LAYERS + 1, audio_tokens=4, inject=(0, 2), cond_dim=16,
                               adain=True), **kw})


def tiny_weights(seed: int, **kw) -> dict:
    import torch

    from graft_core.families.wan.s2v.network import WanS2VModel

    torch.manual_seed(seed)
    out = {}
    for key, value in WanS2VModel(tiny_config(**kw)).state_dict().items():
        if key.endswith("modulation"):
            out[key] = torch.randn_like(value) * 0.1
        elif key.endswith(".bias"):
            out[key] = torch.randn_like(value) * 0.02
        elif key.endswith(("norm_q.weight", "norm_k.weight")) or ".norm3." in key:
            out[key] = 1.0 + torch.randn_like(value) * 0.1
        elif key.endswith("casual_audio_encoder.weights"):
            out[key] = torch.randn_like(value)
        elif key.endswith(("padding_tokens", "trainable_cond_mask.weight")):
            out[key] = torch.randn_like(value) * 0.1
        else:
            fan_in = value[0].numel() if value.ndim > 1 else value.numel()
            out[key] = torch.randn_like(value) * (0.6 / max(1, fan_in) ** 0.5)
    return out


def tiny_wav2vec2(seed: int) -> dict:
    """A tiny Wav2Vec2ForCTC state dict in the single-file release's names (weight_g / weight_v)."""
    import torch
    from transformers import Wav2Vec2Config, Wav2Vec2ForCTC

    cfg = Wav2Vec2Config(hidden_size=AUDIO_DIM, num_hidden_layers=AUDIO_LAYERS, num_attention_heads=1, intermediate_size=128, conv_dim=(32, 32),
                         conv_kernel=(10, 3), conv_stride=(5, 2), num_feat_extract_layers=2, feat_extract_norm="layer", do_stable_layer_norm=True,
                         conv_bias=True, num_conv_pos_embeddings=16, num_conv_pos_embedding_groups=4, vocab_size=33)
    torch.manual_seed(seed)
    model = Wav2Vec2ForCTC(cfg).eval()
    out = {}
    for k, v in model.state_dict().items():
        k = k.replace("conv.parametrizations.weight.original0", "conv.weight_g").replace("conv.parametrizations.weight.original1", "conv.weight_v")
        out[k] = v.detach().clone()
    return out


def write(root: Path, seed: int, repo: Path) -> dict[str, Path]:
    import torch

    from graft_core_dev.families import wan
    from graft_core_dev.tiny import writers

    files = wan.write(root / "wan", seed, repo)
    out = {"model": writers.write_safetensors(root / "tiny-wan2.2-s2v-14b.safetensors", tiny_weights(seed + 11), dtype=torch.bfloat16),
           "audio": writers.write_safetensors(root / "tiny-wav2vec2-large-english.safetensors", tiny_wav2vec2(seed + 12), dtype=torch.float16)}
    for role in ("text", "vae", "lora"):
        out[role] = files[role]
    return out


def _file(path: Path, kind: str, arch: str = "wan21") -> dict:
    return {"path": str(path), "name": path.name, "kind": kind, "arch": arch}


def chains(files: dict[str, Path]) -> dict[str, list[dict]]:
    image = str(Path(__file__).resolve().parents[6] / "examples/input/source.png")
    fr = lambda step, port: {"$from": f"{step}.{port}"}  # noqa: E731

    base = [{"id": "load", "node": "LoadWanS2VModel", "inputs": {"file": _file(files["model"], "diffusion_model", "wan21.s2v"), "weight_dtype": "auto",
                                                           "memory_mode": "auto"}},
            {"id": "te", "node": "LoadWanTextEncoder", "inputs": {"file": _file(files["text"], "text_encoder", "-"), "family": "wan21",
                                                                  "weight_dtype": "auto", "device": "cpu"}},
            {"id": "vae", "node": "LoadVAE", "inputs": {"vae": _file(files["vae"], "vae"), "family": "wan21", "dtype": "fp32"}},
            {"id": "cond", "node": "TextEncodeWan", "inputs": {"clip": fr("te", "clip"), "text": "a red fox running in snow"}},
            {"id": "neg", "node": "TextEncodeWan", "inputs": {"clip": fr("te", "clip"), "text": "static, blurry"}},
            {"id": "img", "node": "LoadImage", "inputs": {"file": {"path": image}}},
            {"id": "silent", "node": "VideoFromFrames", "inputs": {"images": fr("img", "image"), "fps": 16.0 / (2 * LENGTH)}},
            {"id": "speech", "node": "VideoFrames", "inputs": {"video": fr("silent", "video")}}]

    def s2v(step: str, model: str = "load.model", previous: str | None = None, pose: bool = False, clip: int = 0, suffix: str = "") -> list[dict]:
        inputs = {"positive": fr("cond", "conditioning"), "negative": fr("neg", "conditioning"), "vae": fr("vae", "vae"),
                  "audio_encoder": _file(files["audio"], "audio_encoder", "-"), "audio": fr("speech", "audio"), "reference_image": fr("img", "image"),
                  "segment": clip, "width": SIZE, "height": SIZE, "frames": LENGTH}
        if previous:
            inputs["previous_video"] = {"$from": previous}
        if pose:
            inputs["pose_video"] = fr("silent", "video")
        return [{"id": step, "node": "WanSoundToVideo", "inputs": inputs},
                {"id": "sample" + suffix, "node": "Sampler", "inputs": {"model": {"$from": model}, "positive": fr(step, "positive"),
                                                                     "negative": fr(step, "negative"), "latent": fr(step, "latent"), "seed": 7,
                                                                     "steps": 3, "cfg": 4.5, "sampler": "uni_pc", "scheduler": "simple",
                                                                     "denoise": 1.0}},
                {"id": "decode" + suffix, "node": "WanS2VDecode", "inputs": {"vae": fr("vae", "vae"), "latent": fr("sample" + suffix, "latent"),
                                                                           "positive": fr(step, "positive"),
                                                                           **({"previous_video": {"$from": previous}} if previous else {})}}]

    def lora(strength: float) -> dict:
        return {"id": "lora", "node": "LoadLoRA", "inputs": {"model": fr("load", "model"), "lora": _file(files["lora"], "lora"),
                                                             "strength_model": strength, "strength_clip": 0.0}}

    return {
        "clip0": [*base, *s2v("s2v")],
        "clip1": [*base, *s2v("s2v"), *s2v("s2v1", previous="decode.video", pose=True, clip=1, suffix="1")],
        "lora0": [*base, lora(0.0), *s2v("s2v", model="lora.model")],
        "lora1": [*base, lora(1.0), *s2v("s2v", model="lora.model")],
    }


def dry(header: dict):
    """The S2V network (or the wav2vec2 encoder) on meta, sized from the header, against the loader's key conversion."""
    from graft_core_dev.tiny.dry import dry_load

    if any("feature_extractor.conv_layers.0.conv.weight" in k for k in header):
        from graft_core.families.wan.s2v import audio as A

        prefix = A.find_prefix(header)

        def build_audio(shapes):
            from transformers import Wav2Vec2Model

            return Wav2Vec2Model(A.config_from(shapes, prefix))

        return dry_load(header, build_audio, lambda shapes: A.convert(shapes, prefix))

    from graft_core.families.wan.s2v.loaders import convert, detect
    from graft_core.families.wan.s2v.network import WanS2VModel

    info, cfg = detect(header)

    def build(shapes):
        return WanS2VModel(cfg)

    return dry_load(header, build, lambda shapes: convert({k: v for k, v in shapes.items() if not k.endswith((".scale_weight", ".scale_input"))},
                                                          info.prefix))


# -- offline oracle --------------------------------------------------------------------------------------------------


def _official():
    """The official WanModel_S2V with flash attention replaced by SDPA (the checkout's `wan` package, minimal imports)."""
    import importlib
    import os
    import sys
    import types

    import torch

    src = os.environ.get("WAN22_SRC")
    if not src:
        raise SystemExit("set WAN22_SRC to a Wan-Video/Wan2.2 checkout")
    sys.path.insert(0, src)
    for pkg in ("wan", "wan.modules", "wan.modules.s2v", "wan.distributed"):  # skip the packages' heavy __init__ imports
        mod = types.ModuleType(pkg)
        mod.__path__ = [str(Path(src, *pkg.split(".")))]
        sys.modules[pkg] = mod

    def sdpa(q, k, v, q_lens=None, k_lens=None, *args, **kwargs):
        out = torch.nn.functional.scaled_dot_product_attention(q.transpose(1, 2).float(), k.transpose(1, 2).float(), v.transpose(1, 2).float())
        return out.transpose(1, 2).to(v.dtype)

    attention = importlib.import_module("wan.modules.attention")
    attention.flash_attention = sdpa
    model = importlib.import_module("wan.modules.model")
    model.flash_attention = sdpa
    s2v = importlib.import_module("wan.modules.s2v.model_s2v")
    s2v.flash_attention = sdpa
    return s2v


def oracle(seed: int = 0) -> int:
    import torch

    from graft_core.families.wan.s2v.network import WanS2VModel

    s2v = _official()
    cfg = tiny_config(audio_layers=25)  # the official CausalAudioEncoder weights 25 hidden states
    weights = tiny_weights(seed, audio_layers=25)
    net = WanS2VModel(cfg).float().eval()
    net.load_state_dict(weights, strict=True)
    net.compute_dtype = torch.float32
    b = cfg.base
    ref = s2v.WanModel_S2V(cond_dim=16, audio_dim=AUDIO_DIM, num_audio_token=4, enable_adain=True, adain_mode="attn_norm",
                           audio_inject_layers=list(cfg.inject), zero_init=False, zero_timestep=True, enable_motioner=False, add_last_motion=True,
                           enable_framepack=True, framepack_drop_mode="padd", in_dim=16, dim=b.dim, ffn_dim=b.ffn_dim, freq_dim=b.freq_dim,
                           text_dim=b.text_dim, out_dim=16, num_heads=b.num_heads, num_layers=b.num_layers, cross_attn_norm=True).float().eval()
    missing, unexpected = ref.load_state_dict(weights, strict=False)
    lines, problems = [], []
    if missing or unexpected:
        problems.append(f"official names: missing {list(missing)[:4]}, unexpected {list(unexpected)[:4]}")
    gen = torch.Generator().manual_seed(seed + 3)
    t_lat, h, w = 3, 16, 24
    x = torch.randn(1, 16, t_lat, h, w, generator=gen)
    refl = torch.randn(1, 16, 1, h, w, generator=gen)
    motion = torch.randn(1, 16, 19, h, w, generator=gen)
    cond = torch.randn(1, 16, t_lat, h, w, generator=gen)
    audio = torch.randn(1, 25, AUDIO_DIM, 4 * t_lat, generator=gen)
    ctx = torch.randn(1, 7, b.text_dim, generator=gen)
    t = torch.tensor([700.0])
    for drop in (False, True):
        with torch.inference_mode():
            got = net(x, t, ctx, s2v=dict(ref=refl, motion=motion, cond=cond, audio=audio, drop_motion=drop))
            want = ref([x[0]], t=t, context=[ctx[0]], seq_len=None, ref_latents=[refl[0]], motion_latents=[motion[0]], cond_states=[cond[0]],
                       audio_input=audio, motion_frames=[73, 19], drop_motion_frames=drop)[0][None]
        rel = float((got - want).abs().max() / want.abs().max().clamp_min(1e-12))
        lines.append(f"s2v {'without' if drop else 'with'} motion frames: max |graft - official| / max |official| = {rel:.2e}")
        if not rel <= 1e-5:
            problems.append(f"{'drop' if drop else 'motion'}: relative difference {rel:.2e} above 1e-5")
    print("\n".join(lines + [f"PROBLEM {p}" for p in problems]))
    print("wan_s2v oracle:", "OK" if not problems else f"{len(problems)} problems")
    return 1 if problems else 0
