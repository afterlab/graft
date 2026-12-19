"""Harness file of InfiniteTalk / MultiTalk (families/wan/infinitetalk, arch wan21.infinitetalk): the tiny Wan 2.1 I2V DiT of the
Wan harness, a tiny InfiniteTalk file in the release names (audio_proj, per-block audio_cross_attn and norm_x), the same
merged into the Wan file, an fp8 copy of the InfiniteTalk file, a tiny wav2vec2 in chinese-wav2vec2-base's layout
(Wav2Vec2ForPreTraining names, group norm, no convolution biases, weight_g / weight_v), the tiny umT5, Wan 2.1 VAE, CLIP
vision and LoRA of the Wan harness, and the chains: clip 0 (text and audio guidance, three passes), clip 1 continuing
from clip 0's video, LoRA 0 / 1, the merged file (equal to the two files), the fp8 InfiniteTalk file, two speakers
(label RoPE), text guidance 1 (prompt with and without the speech) and MultiTalk's continuation.

Offline check beyond check_family (CPU, no weights): `oracle()` compares the network with the official WanModel of
MeiGen-AI/InfiniteTalk (rev 50aa0a9, `wan/modules/multitalk_model.py`, Apache-2.0; imported from a checkout named by
`INFINITETALK_SRC`, flash attention and xformers replaced by SDPA, its parallel / video helpers stubbed) on the same tiny
weights: one speaker, two speakers with their regions, silence.

    INFINITETALK_SRC=<checkout> python -c "from graft_core_dev.families import wan_it; raise SystemExit(wan_it.oracle())"
"""

from __future__ import annotations

from pathlib import Path

NAME = "wan_it"
PLUGIN = "python/plugins/graft-core-nodes"
EXAMPLES: list[str] = []
DRY = ("patch", "merged", "audio")
MODEL_FOLDER = "wan"
SIZE = 64  # an 8 x 8 latent, 4 x 4 tokens
LENGTH = 9  # 4n+1: 3 latent frames
MOTION = 5  # 4n+1 below LENGTH: 2 latent frames taken over
AUDIO_DIM, AUDIO_LAYERS = 64, 2  # tiny wav2vec2: 64 wide, 2 layers (the layer outputs: 2 x 64 values per frame)

_VIDEO0 = (LENGTH, SIZE, SIZE, 3)
SHAPES = {"clip0": {"decode.video": _VIDEO0}, "clip1": {"decode1.video": (2 * LENGTH - MOTION, SIZE, SIZE, 3)},
          "lora0": {"decode.video": _VIDEO0}, "lora1": {"decode.video": _VIDEO0}, "merged": {"decode.video": _VIDEO0},
          "fp8": {"decode.video": _VIDEO0}, "two": {"decode.video": _VIDEO0}, "cfg1": {"decode.video": _VIDEO0},
          "multitalk1": {"decode1.video": (2 * LENGTH - MOTION, SIZE, SIZE, 3)}}
EQUAL = [("clip0", "decode.video", "lora0", "decode.video"), ("clip0", "decode.video", "merged", "decode.video")]
DIFFERENT = [("clip0", "decode.video", "lora1", "decode.video"), ("clip0", "decode.video", "fp8", "decode.video"),
             ("clip0", "decode.video", "two", "decode.video"), ("clip0", "decode.video", "cfg1", "decode.video"),
             ("clip0", "sample.latent", "clip1", "sample1.latent"), ("clip1", "sample1.latent", "multitalk1", "sample1.latent")]
SPARSE = {"patch": {"kind": "model_patch"}, "audio": {"kind": "audio_encoder"}}


def base_config():
    from graft_core_dev.families import wan

    return wan.tiny_config(**wan.CONFIGS["i2v"])


def talk_config(base=None, **kw):
    from graft_core.families.wan.infinitetalk.network import WINDOW, TalkConfig

    return TalkConfig(**{**dict(base=base or base_config(), audio_in=WINDOW * AUDIO_LAYERS * AUDIO_DIM, intermediate=32, output_dim=48,
                                context_tokens=4), **kw})


def _is_audio(key: str) -> bool:
    return key.startswith("audio_proj.") or ".audio_cross_attn." in key or ".norm_x." in key


def tiny_patch(seed: int, cfg=None) -> dict:
    """The audio branch's tensors (the InfiniteTalk file) of a tiny network."""
    import torch

    from graft_core.families.wan.infinitetalk.network import InfiniteTalkModel

    torch.manual_seed(seed)
    out = {}
    for key, value in InfiniteTalkModel(cfg or talk_config()).state_dict().items():
        if not _is_audio(key):
            continue
        if key.endswith(".bias"):
            out[key] = torch.randn_like(value) * 0.02
        elif ".norm" in key:
            out[key] = 1.0 + torch.randn_like(value) * 0.1
        else:
            fan_in = value[0].numel() if value.ndim > 1 else value.numel()
            out[key] = torch.randn_like(value) * (1.0 / max(1, fan_in) ** 0.5)
    return out


def tiny_wav2vec2(seed: int) -> dict:
    """A tiny Wav2Vec2ForPreTraining state dict in chinese-wav2vec2-base's layout (group norm on the first convolution, no
    convolution biases, the post-norm encoder; weight_g / weight_v; quantizer and projection heads)."""
    import torch
    from transformers import Wav2Vec2Config, Wav2Vec2ForPreTraining

    cfg = Wav2Vec2Config(hidden_size=AUDIO_DIM, num_hidden_layers=AUDIO_LAYERS, num_attention_heads=1, intermediate_size=128, conv_dim=(32, 32),
                         conv_kernel=(10, 3), conv_stride=(5, 2), num_feat_extract_layers=2, feat_extract_norm="group", do_stable_layer_norm=False,
                         conv_bias=False, num_conv_pos_embeddings=16, num_conv_pos_embedding_groups=4, codevector_dim=16, proj_codevector_dim=16,
                         num_codevectors_per_group=8, num_codevector_groups=2)
    torch.manual_seed(seed)
    model = Wav2Vec2ForPreTraining(cfg).eval()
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
    patch = tiny_patch(seed + 21)
    base = wan.tiny_weights(seed + 3, **wan.CONFIGS["i2v"])  # the Wan harness's tiny I2V file
    out = {"base": files["i2v"],
           "patch": writers.write_safetensors(root / "tiny-infinitetalk-single.safetensors", patch, dtype=torch.bfloat16),
           "fp8": writers.write_fp8(root / "tiny-infinitetalk-single-fp8.safetensors", patch, rest=torch.float32),
           "merged": writers.write_safetensors(root / "tiny-wan2.1-i2v-14b-infinitetalk.safetensors",
                                               {**{f"model.diffusion_model.{k}": v for k, v in base.items()},
                                                **{f"model.diffusion_model.{k}": v for k, v in patch.items()}},
                                               dtype=torch.bfloat16),
           "audio": writers.write_safetensors(root / "tiny-chinese-wav2vec2-base.safetensors", tiny_wav2vec2(seed + 22), dtype=torch.float32)}
    for role in ("text", "vae", "lora", "clip_vision"):
        out[role] = files[role]
    return out


def _file(path: Path, kind: str, arch: str = "wan21") -> dict:
    return {"path": str(path), "name": path.name, "kind": kind, "arch": arch}


def chains(files: dict[str, Path]) -> dict[str, list[dict]]:
    image = str(Path(__file__).resolve().parents[6] / "examples/input/source.png")
    fr = lambda step, port: {"$from": f"{step}.{port}"}  # noqa: E731

    def load(model: str = "base", patch: str | None = "patch") -> dict:
        inputs = {"file": _file(files[model], "diffusion_model"), "weight_dtype": "auto", "memory_mode": "auto"}
        if patch:
            inputs["patch"] = _file(files[patch], "model_patch", "wan21.infinitetalk")
        return {"id": "load", "node": "LoadWanInfiniteTalkModel", "inputs": inputs}

    common = [{"id": "te", "node": "LoadWanTextEncoder", "inputs": {"file": _file(files["text"], "text_encoder", "-"), "family": "wan21",
                                                                    "weight_dtype": "auto", "device": "cpu"}},
              {"id": "vae", "node": "LoadVAE", "inputs": {"vae": _file(files["vae"], "vae"), "family": "wan21", "dtype": "fp32"}},
              {"id": "cond", "node": "TextEncodeWan", "inputs": {"clip": fr("te", "clip"), "text": "a red fox running in snow"}},
              {"id": "neg", "node": "TextEncodeWan", "inputs": {"clip": fr("te", "clip"), "text": "static, blurry"}},
              {"id": "img", "node": "LoadImage", "inputs": {"file": {"path": image}}},
              {"id": "silent", "node": "VideoFromFrames", "inputs": {"images": fr("img", "image"), "fps": 0.5}},
              {"id": "speech", "node": "VideoFrames", "inputs": {"video": fr("silent", "video")}}]

    def talk(step: str, model: str = "load.model", previous: str | None = None, clip: int = 0, suffix: str = "", two: bool = False,
             cfg: float = 5.0, mode: str = "infinitetalk") -> list[dict]:
        inputs = {"positive": fr("cond", "conditioning"), "negative": fr("neg", "conditioning"), "vae": fr("vae", "vae"),
                  "clip_vision": _file(files["clip_vision"], "clip_vision", "-"), "audio_encoder": _file(files["audio"], "audio_encoder", "-"),
                  "audio": fr("speech", "audio"), "reference_image": fr("img", "image"), "segment": clip, "width": SIZE, "height": SIZE,
                  "frames": LENGTH, "audio_cfg": 4.0, "mode": mode, "motion_frames": MOTION, "audio_order": "one after the other"}
        if previous:
            inputs["previous_video"] = {"$from": previous}
        if two:
            inputs["audio_2"] = fr("speech", "audio")
        return [{"id": step, "node": "WanInfiniteTalkToVideo", "inputs": inputs},
                {"id": "sample" + suffix, "node": "Sampler", "inputs": {"model": {"$from": model}, "positive": fr(step, "positive"),
                                                                     "negative": fr(step, "negative"), "latent": fr(step, "latent"), "seed": 7,
                                                                     "steps": 3, "cfg": cfg, "sampler": "euler", "scheduler": "simple",
                                                                     "denoise": 1.0}},
                {"id": "decode" + suffix, "node": "WanInfiniteTalkDecode",
                 "inputs": {"vae": fr("vae", "vae"), "latent": fr("sample" + suffix, "latent"), "positive": fr(step, "positive"),
                            "audio": fr(step, "audio"), **({"previous_video": {"$from": previous}} if previous else {})}}]

    def lora(strength: float) -> dict:
        return {"id": "lora", "node": "LoadLoRA", "inputs": {"model": fr("load", "model"), "lora": _file(files["lora"], "lora"),
                                                             "strength_model": strength, "strength_clip": 0.0}}

    base = [load(), *common]
    return {
        "clip0": [*base, *talk("it")],
        "clip1": [*base, *talk("it"), *talk("it1", previous="decode.video", clip=1, suffix="1")],
        "lora0": [*base, lora(0.0), *talk("it", model="lora.model")],
        "lora1": [*base, lora(1.0), *talk("it", model="lora.model")],
        "merged": [load("merged", None), *common, *talk("it")],
        "fp8": [load("base", "fp8"), *common, *talk("it")],
        "two": [*base, *talk("it", two=True)],
        "cfg1": [*base, *talk("it", cfg=1.0)],
        "multitalk1": [*base, *talk("it", mode="multitalk"), *talk("it1", previous="decode.video", clip=1, suffix="1", mode="multitalk")],
    }


def _patch_only(cfg):
    """The audio branch's modules alone (the InfiniteTalk / MultiTalk file's names)."""
    from torch import nn

    from graft_core.families.wan.infinitetalk.network import AudioCrossAttention, AudioProjection

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.audio_cross_attn = AudioCrossAttention(cfg.base.dim, cfg.output_dim, cfg.base.num_heads)
            if cfg.norm_input_visual:
                self.norm_x = nn.LayerNorm(cfg.base.dim, cfg.base.eps, elementwise_affine=True)

    class Patch(nn.Module):
        def __init__(self):
            super().__init__()
            self.audio_proj = AudioProjection(cfg)
            self.blocks = nn.ModuleList([Block() for _ in range(cfg.base.num_layers)])

    return Patch()


def dry(header: dict):
    """The InfiniteTalk / MultiTalk file against the audio branch's modules (sized from it; the base model's sizes from its
    q_linear width and block count), a merged file against the whole network, or the wav2vec2 encoder."""
    from graft_core_dev.tiny.dry import dry_load

    if any("feature_extractor.conv_layers.0.conv.weight" in k for k in header):
        from graft_core.families.wan.s2v import audio as A

        prefix = A.find_prefix(header)

        def build_audio(shapes):
            from transformers import Wav2Vec2Model

            return Wav2Vec2Model(A.config_from(shapes, prefix))

        return dry_load(header, build_audio, lambda shapes: A.convert(shapes, prefix))

    from graft_core.families.wan.infinitetalk.loaders import _names, patch_prefix
    from graft_core.families.wan.infinitetalk.network import InfiniteTalkModel, talk_config_from
    from graft_core.families.wan.inspect import SKIPPED, find_prefix
    from graft_core.families.wan.network import WanConfig, config_from
    from graft_core.families.wan.s2v.loaders import convert

    def strip(shapes):
        return {k: v for k, v in shapes.items() if not k.endswith((".scale_weight", ".scale_input", *SKIPPED))}

    if any(k.endswith("patch_embedding.weight") for k in header):  # a merged file (or a base + patch header pair)
        prefix = find_prefix(header)
        names = _names(header, prefix)
        cfg = talk_config_from(names, config_from(names))
        return dry_load(header, lambda shapes: InfiniteTalkModel(cfg), lambda shapes: convert(strip(shapes), prefix))
    prefix = patch_prefix(header)
    names = _names(header, prefix)
    q = tuple(getattr(names["blocks.0.audio_cross_attn.q_linear.weight"], "shape", ()))
    layers = len({k.split(".")[1] for k in names if k.startswith("blocks.")})
    base = WanConfig(dim=q[0], in_dim=36, ffn_dim=4 * q[0], num_layers=layers, num_heads=max(1, q[0] // 128), img_dim=1280)
    cfg = talk_config_from(names, base)
    return dry_load(header, lambda shapes: _patch_only(cfg), lambda shapes: convert(strip(shapes), prefix))


# -- offline oracle --------------------------------------------------------------------------------------------------


def _official():
    """The official InfiniteTalk WanModel with SDPA for flash attention and xformers (the checkout's `wan` package, its
    parallel and video helpers stubbed)."""
    import importlib
    import os
    import sys
    import types

    import torch
    import torch._dynamo

    src = os.environ.get("INFINITETALK_SRC")
    if not src:
        raise SystemExit("set INFINITETALK_SRC to a MeiGen-AI/InfiniteTalk checkout")
    torch._dynamo.config.disable = True
    sys.path.insert(0, src)
    for pkg in ("wan", "wan.modules", "wan.utils"):  # skip the packages' heavy __init__ imports
        mod = types.ModuleType(pkg)
        mod.__path__ = [str(Path(src, *pkg.split(".")))]
        sys.modules[pkg] = mod

    def sdpa(q, k, v, *args, **kwargs):  # [B, L, H, D]
        out = torch.nn.functional.scaled_dot_product_attention(q.transpose(1, 2).float(), k.transpose(1, 2).float(), v.transpose(1, 2).float())
        return out.transpose(1, 2).to(v.dtype)

    import importlib.machinery

    import diffusers  # noqa: F401  (its optional-package probes run before the stubs exist)

    stubs = {name: types.ModuleType(name) for name in ("xfuser", "xfuser.core", "xfuser.core.distributed", "xformers", "xformers.ops",
                                                        "imageio", "soundfile", "torchvision", "skimage", "skimage.color")}
    for fn in ("get_sequence_parallel_rank", "get_sequence_parallel_world_size", "get_sp_group"):
        setattr(stubs["xfuser.core.distributed"], fn, lambda *a, **k: 1)
    stubs["xformers.ops"].memory_efficient_attention = lambda q, k, v, attn_bias=None, op=None: sdpa(q, k, v)
    stubs["xformers"].ops = stubs["xformers.ops"]
    stubs["skimage"].color = stubs["skimage.color"]
    for name, mod in stubs.items():
        mod.__spec__ = importlib.machinery.ModuleSpec(name, None)
        try:
            importlib.import_module(name)
        except ImportError:
            sys.modules.setdefault(name, mod)
    utils = importlib.import_module("wan.utils.multitalk_utils")
    utils.torch_gc = lambda: None  # CUDA cache calls
    fn = utils.calculate_x_ref_attn_map
    utils.calculate_x_ref_attn_map = getattr(fn, "_torchdynamo_orig_callable", getattr(fn, "__wrapped__", fn))
    attention = importlib.import_module("wan.modules.attention")
    attention.flash_attention = sdpa
    model = importlib.import_module("wan.modules.multitalk_model")
    model.flash_attention = sdpa
    model.USE_SAGEATTN = False
    return model


def oracle(seed: int = 0) -> int:
    import torch

    from graft_core.families.wan.infinitetalk.network import InfiniteTalkModel
    from graft_core.families.wan.network import WanConfig

    official = _official()
    base = WanConfig(dim=160, in_dim=36, out_dim=16, ffn_dim=320, num_layers=2, num_heads=10, text_dim=64, freq_dim=256, img_dim=1280)
    cfg = talk_config(base, audio_in=5 * 12 * 768, intermediate=32, output_dim=48, context_tokens=4)
    torch.manual_seed(seed)
    net = InfiniteTalkModel(cfg).float().eval()
    weights = {}
    for key, value in net.state_dict().items():
        if key.endswith("modulation"):
            weights[key] = torch.randn_like(value) * 0.1
        elif key.endswith(".bias"):
            weights[key] = torch.randn_like(value) * 0.02
        elif value.ndim == 1:
            weights[key] = 1.0 + torch.randn_like(value) * 0.1
        else:
            fan_in = value[0].numel()
            weights[key] = torch.randn_like(value) * (1.0 / max(1, fan_in) ** 0.5)
    net.load_state_dict(weights, strict=True)
    net.compute_dtype = torch.float32
    ref = official.WanModel(model_type="i2v", in_dim=36, dim=base.dim, ffn_dim=base.ffn_dim, freq_dim=base.freq_dim, text_dim=base.text_dim,
                            out_dim=16, num_heads=base.num_heads, num_layers=base.num_layers, cross_attn_norm=True, audio_window=5,
                            intermediate_dim=32, output_dim=48, context_tokens=4, vae_scale=4, norm_input_visual=True, norm_output_audio=True,
                            weight_init=False).float().eval()
    ref.disable_teacache()
    missing, unexpected = ref.load_state_dict(weights, strict=False)
    lines, problems = [], []
    if missing or unexpected:
        problems.append(f"official names: missing {list(missing)[:4]}, unexpected {list(unexpected)[:4]}")
    gen = torch.Generator().manual_seed(seed + 3)
    t_lat, h, w = 3, 8, 12
    frames = 4 * (t_lat - 1) + 1
    x = torch.randn(1, 16, t_lat, h, w, generator=gen)
    y = torch.randn(1, 20, t_lat, h, w, generator=gen)
    ctx = torch.randn(1, 7, base.text_dim, generator=gen)
    clip = torch.randn(1, 257, 1280, generator=gen)
    t = torch.tensor([700.0])
    two = torch.zeros(3, h, w)
    two[0, 1:7, 0:5] = 1.0
    two[1, 1:7, 6:11] = 1.0
    two[2] = ((two[0] + two[1]) == 0).float()
    cases = {"one speaker": (torch.randn(1, frames, 5, 12, 768, generator=gen), torch.ones(3, h, w), False),
             "two speakers": (torch.randn(2, frames, 5, 12, 768, generator=gen), two, True),
             "silence": (torch.zeros(1, frames, 5, 12, 768), torch.ones(3, h, w), False)}
    for name, (audio, masks, people) in cases.items():
        with torch.inference_mode():
            row = {"audio": None if name == "silence" else audio, "masks": masks if people else None}
            got = net(torch.cat([x, y], dim=1), t, ctx, clip, talk=[row])
            want = ref([x[0]], t=t, context=[ctx[0]], seq_len=t_lat * h * w // 4, clip_fea=clip, y=y, audio=audio, ref_target_masks=masks)
        rel = float((got - want).abs().max() / want.abs().max().clamp_min(1e-12))
        lines.append(f"{name}: max |graft - official| / max |official| = {rel:.2e}")
        if not rel <= 1e-5:
            problems.append(f"{name}: relative difference {rel:.2e} above 1e-5")
    print("\n".join(lines + [f"PROBLEM {p}" for p in problems]))
    print("wan_it oracle:", "OK" if not problems else f"{len(problems)} problems")
    return 1 if problems else 0
