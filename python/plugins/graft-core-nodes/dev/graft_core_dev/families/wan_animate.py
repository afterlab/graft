"""Harness file of Wan 2.2 Animate and Animate-2 (families/wan/animate, arches wan21.animate and wan21.animate2): a tiny
Animate DiT in the release names (pose patch embedding, the LIA motion encoder at its real 512 x 512 size, the face
encoder and two face blocks), a tiny Animate-2 DiT in its file's names (blocks.N.block.*), the tiny umT5, CLIP vision,
Wan 2.1 VAE and LoRA of the Wan harness, and the chains: an animation segment, a second segment in replacement mode
continuing from the first one's video, LoRA 0 / 1, an Animate-2 segment.

Captured headers (Animate bf16 and int8, Animate-2 bf16, the relight LoRA) dry-load; the LoRA's targets are checked
against the Animate network's modules and shapes.

Offline check beyond check_family (CPU, no weights): `oracle()` compares the Animate network with the official
WanAnimateModel of Wan-Video/Wan2.2 (rev 1ea34ff, `wan/modules/animate`, Apache-2.0; from the checkout named by
`WAN22_SRC`, flash attention replaced by SDPA) on the same tiny weights.

    WAN22_SRC=<checkout> python -c "from graft_core_dev.families import wan_animate; raise SystemExit(wan_animate.oracle())"

`oracle2()` compares the Animate-2 network with diffusers' WanAnimate2Transformer3DModel (Apache-2.0; its flex block mask
built uncompiled) on tiny weights: the reference pass, then the cached pass on both branches.

    python -c "from graft_core_dev.families import wan_animate; raise SystemExit(wan_animate.oracle2())"
"""

from __future__ import annotations

from pathlib import Path

NAME = "wan_animate"
PLUGIN = "python/plugins/graft-core-nodes"
EXAMPLES: list[str] = []
DRY = ("model", "model2")
MODEL_FOLDER = "wan"
SIZE = 64  # an 8 x 8 latent
LENGTH = 5  # frames per segment (4n+1): 2 latent frames + the reference frame

_VIDEO = (LENGTH, SIZE, SIZE, 3)
SHAPES = {"anim0": {"decode.video": _VIDEO}, "anim1": {"decode1.video": (2 * LENGTH - 1, SIZE, SIZE, 3)},
          "lora0": {"decode.video": _VIDEO}, "lora1": {"decode.video": _VIDEO}, "anim2": {"decode.video": _VIDEO}}
EQUAL = [("anim0", "decode.video", "lora0", "decode.video")]
DIFFERENT = [("anim0", "decode.video", "lora1", "decode.video"), ("anim0", "sample.latent", "anim1", "sample1.latent"),
             ("anim0", "decode.video", "anim2", "decode.video")]


def tiny_base(**kw):
    from graft_core.families.wan.network import WanConfig
    from graft_core_dev.families.wan import CLIP_HIDDEN

    return WanConfig(**{**dict(dim=256, in_dim=36, out_dim=16, ffn_dim=512, num_layers=6, num_heads=2, text_dim=64, freq_dim=256,
                               img_dim=CLIP_HIDDEN), **kw})


def tiny_config(**kw):
    from graft_core.families.wan.animate.network import AnimateConfig

    return AnimateConfig(base=tiny_base(**kw), face_blocks=2)


def _init(model, seed: int) -> dict:
    import torch

    torch.manual_seed(seed)
    out = {}
    for key, value in model.state_dict().items():
        if key.endswith("kernel"):
            out[key] = value.clone()
        elif key.endswith(("modulation", "padding_tokens")):
            out[key] = torch.randn_like(value) * 0.1
        elif key.endswith(("norm_q.weight", "norm_k.weight", "norm_k_img.weight", "q_norm.weight", "k_norm.weight")) or ".norm3." in key:
            out[key] = 1.0 + torch.randn_like(value) * 0.1
        elif key.endswith(".bias"):
            out[key] = torch.randn_like(value) * 0.02
        elif "motion_encoder" in key:
            out[key] = torch.randn_like(value)
        elif ".proj.0." in key or ".proj.4." in key:
            out[key] = (1.0 if key.endswith("weight") else 0.0) + torch.randn_like(value) * 0.1
        else:
            fan_in = value[0].numel() if value.ndim > 1 else value.numel()
            out[key] = torch.randn_like(value) * (0.6 / max(1, fan_in) ** 0.5)
    return out


def tiny_weights(seed: int, **kw) -> dict:
    from graft_core.families.wan.animate.network import WanAnimateModel

    return _init(WanAnimateModel(tiny_config(**kw)), seed)


def tiny_weights2(seed: int) -> dict:
    from graft_core.families.wan.animate.animate2 import WanAnimate2Model

    return _init(WanAnimate2Model(tiny_base(num_layers=10)), seed)


def write(root: Path, seed: int, repo: Path) -> dict[str, Path]:
    import torch

    from graft_core_dev.families import wan
    from graft_core_dev.tiny import writers

    files = wan.write(root / "wan", seed, repo)
    out = {"model": writers.write_safetensors(root / "tiny-wan2.2-animate-14b.safetensors", tiny_weights(seed + 21), dtype=torch.bfloat16),
           "model2": writers.write_safetensors(root / "tiny-wan2.2-animate-2-14b.safetensors", tiny_weights2(seed + 22), dtype=torch.bfloat16)}
    for role in ("text", "vae", "lora", "clip_vision"):
        out[role] = files[role]
    return out


def _file(path: Path, kind: str, arch: str = "wan21") -> dict:
    return {"path": str(path), "name": path.name, "kind": kind, "arch": arch}


def chains(files: dict[str, Path]) -> dict[str, list[dict]]:
    image = str(Path(__file__).resolve().parents[6] / "examples/input/source.png")
    fr = lambda step, port: {"$from": f"{step}.{port}"}  # noqa: E731

    base = [{"id": "te", "node": "LoadWanTextEncoder", "inputs": {"file": _file(files["text"], "text_encoder", "-"), "family": "wan21",
                                                                  "weight_dtype": "auto", "device": "cpu"}},
            {"id": "vae", "node": "LoadVAE", "inputs": {"vae": _file(files["vae"], "vae"), "family": "wan21", "dtype": "fp32"}},
            {"id": "cond", "node": "TextEncodeWan", "inputs": {"clip": fr("te", "clip"), "text": "a person dancing"}},
            {"id": "neg", "node": "TextEncodeWan", "inputs": {"clip": fr("te", "clip"), "text": "static, blurry"}},
            {"id": "img", "node": "LoadImage", "inputs": {"file": {"path": image}}},
            {"id": "clipv", "node": "VideoFromFrames", "inputs": {"images": fr("img", "image"), "fps": 30.0}}]
    load = {"id": "load", "node": "LoadWanAnimateModel", "inputs": {"file": _file(files["model"], "diffusion_model", "wan21.animate"),
                                                               "weight_dtype": "auto", "memory_mode": "auto"}}

    def segment(step: str, model: str = "load.model", previous: str | None = None, replace: bool = False, index: int = 0,
                suffix: str = "") -> list[dict]:
        inputs = {"positive": fr("cond", "conditioning"), "negative": fr("neg", "conditioning"), "vae": fr("vae", "vae"),
                  "clip_vision": _file(files["clip_vision"], "clip_vision", "-"), "reference_image": fr("img", "image"),
                  "pose_video": fr("clipv", "video"), "face_video": fr("clipv", "video"), "segment": index, "overlap": 1,
                  "width": SIZE, "height": SIZE, "frames": LENGTH}
        if previous:
            inputs["previous_video"] = {"$from": previous}
        if replace:
            inputs["background_video"] = fr("clipv", "video")
            inputs["mask_video"] = fr("clipv", "video")
        return [{"id": step, "node": "WanAnimateToVideo", "inputs": inputs},
                {"id": "sample" + suffix, "node": "Sampler", "inputs": {"model": {"$from": model}, "positive": fr(step, "positive"),
                                                                     "negative": fr(step, "negative"), "latent": fr(step, "latent"), "seed": 7,
                                                                     "steps": 3, "cfg": 2.0, "sampler": "dpmpp_2m", "scheduler": "simple",
                                                                     "denoise": 1.0}},
                {"id": "decode" + suffix, "node": "WanAnimateDecode", "inputs": {"vae": fr("vae", "vae"), "latent": fr("sample" + suffix, "latent"),
                                                                               "positive": fr(step, "positive"), "max_frames": 0,
                                                                               **({"previous_video": {"$from": previous}} if previous else {})}}]

    def lora(strength: float) -> dict:
        return {"id": "lora", "node": "LoadLoRA", "inputs": {"model": fr("load", "model"), "lora": _file(files["lora"], "lora"),
                                                             "strength_model": strength, "strength_clip": 0.0}}

    anim2 = [{"id": "load2", "node": "LoadWanAnimate2Model", "inputs": {"file": _file(files["model2"], "diffusion_model", "wan21.animate2"),
                                                                   "weight_dtype": "auto", "memory_mode": "auto", "kv_cache_device": "cpu"}},
             {"id": "refp", "node": "TextEncodeWan", "inputs": {"clip": fr("te", "clip"), "text": "人物动作的参考视频"}},
             {"id": "a2", "node": "WanAnimate2ToVideo", "inputs": {"positive": fr("cond", "conditioning"), "negative": fr("neg", "conditioning"),
                                                                   "reference": fr("refp", "conditioning"), "vae": fr("vae", "vae"),
                                                                   "clip_vision": _file(files["clip_vision"], "clip_vision", "-"),
                                                                   "reference_image": fr("img", "image"), "driving_video": fr("clipv", "video"),
                                                                   "segment": 0, "overlap": 1, "width": SIZE, "height": SIZE, "frames": LENGTH}},
             {"id": "sample", "node": "Sampler", "inputs": {"model": fr("load2", "model"), "positive": fr("a2", "positive"),
                                                            "negative": fr("a2", "negative"), "latent": fr("a2", "latent"), "seed": 7, "steps": 3,
                                                            "cfg": 3.0, "sampler": "dpmpp_2m", "scheduler": "simple", "denoise": 1.0}},
             {"id": "decode", "node": "WanAnimateDecode", "inputs": {"vae": fr("vae", "vae"), "latent": fr("sample", "latent"),
                                                                     "positive": fr("a2", "positive"), "max_frames": 0}}]

    return {
        "anim0": [*base, load, *segment("anim")],
        "anim1": [*base, load, *segment("anim"), *segment("anim1", previous="decode.video", replace=True, index=1, suffix="1")],
        "lora0": [*base, load, lora(0.0), *segment("anim", model="lora.model")],
        "lora1": [*base, load, lora(1.0), *segment("anim", model="lora.model")],
        "anim2": [*base, *anim2],
    }


def _lora_report(header: dict):
    """The relight LoRA's targets against the Animate network (the release's 14B config) by module name and shape."""
    from graft_core.families.wan.animate.network import AnimateConfig, WanAnimateModel
    from graft_core.families.wan.network import WanConfig
    from graft_core.loading.meta import empty_module
    from graft_core_dev.tiny.dry import DryReport

    cfg = AnimateConfig(base=WanConfig(dim=5120, in_dim=36, out_dim=16, ffn_dim=13824, num_layers=40, num_heads=40, text_dim=4096,
                                       freq_dim=256, img_dim=1280))
    mods = dict(empty_module(lambda: WanAnimateModel(cfg)).named_modules())
    report = DryReport(formats={"lora": 1})
    for key, v in header.items():
        if not key.endswith(".lora_down.weight"):
            continue
        name = key[: -len(".lora_down.weight")].removeprefix("diffusion_model.")
        up = header.get(key.replace("lora_down", "lora_up"))
        mod = mods.get(name)
        if mod is None or not hasattr(mod, "weight"):
            report.missing.append(name)
        elif up is None or (tuple(up.shape)[0], tuple(v.shape)[1]) != tuple(mod.weight.shape[:2]):
            report.mismatched.append(name)
    return report


def dry(header: dict):
    """The Animate or Animate-2 network on meta, sized from the header, against the loader's key conversion (a LoRA
    header: its targets against the network)."""
    from graft_core_dev.tiny.dry import dry_load

    if any(k.endswith(".lora_down.weight") for k in header):
        return _lora_report(header)
    from graft_core.families.wan.animate import loaders
    from graft_core.families.wan.s2v.loaders import convert

    def names(info):
        return lambda shapes: convert({k: v for k, v in shapes.items() if not k.endswith((".scale_weight", ".scale_input"))}, info.prefix)

    if any(".block.self_attn." in k for k in header):
        from graft_core.families.wan.animate.animate2 import WanAnimate2Model

        info, cfg = loaders.detect2(header)
        return dry_load(header, lambda shapes: WanAnimate2Model(cfg), names(info))
    from graft_core.families.wan.animate.network import WanAnimateModel

    info, acfg = loaders.detect(header)
    return dry_load(header, lambda shapes: WanAnimateModel(acfg), names(info))


# -- offline oracle --------------------------------------------------------------------------------------------------

def _official():
    import importlib
    import os
    import sys
    import types

    import torch

    src = os.environ.get("WAN22_SRC")
    if not src:
        raise SystemExit("set WAN22_SRC to a Wan-Video/Wan2.2 checkout")
    sys.path.insert(0, src)
    for pkg in ("wan", "wan.modules", "wan.modules.animate", "wan.distributed"):
        mod = types.ModuleType(pkg)
        mod.__path__ = [str(Path(src, *pkg.split(".")))]
        sys.modules[pkg] = mod

    def sdpa(q, k, v, q_lens=None, k_lens=None, *args, **kwargs):
        out = torch.nn.functional.scaled_dot_product_attention(q.transpose(1, 2).float(), k.transpose(1, 2).float(), v.transpose(1, 2).float())
        return out.transpose(1, 2).to(v.dtype)

    importlib.import_module("wan.modules.attention").flash_attention = sdpa
    importlib.import_module("wan.modules.model").flash_attention = sdpa
    importlib.import_module("wan.modules.animate.face_blocks").flash_attn_func = lambda q, k, v: sdpa(q, k, v)
    animate = importlib.import_module("wan.modules.animate.model_animate")
    animate.flash_attention = sdpa
    return animate


def oracle(seed: int = 0) -> int:
    import torch

    from graft_core.families.wan.animate.network import WanAnimateModel, animate_config_from

    official = _official()
    torch.utils.checkpoint.checkpoint = lambda f, *a, **kw: f(*a)
    ref = official.WanAnimateModel(in_dim=36, dim=256, ffn_dim=512, freq_dim=256, text_dim=64, out_dim=16, num_heads=2, num_layers=10).float().eval()
    weights = _init(ref, seed)
    ref.load_state_dict(weights)
    net = WanAnimateModel(animate_config_from({k: v.shape for k, v in weights.items()})).float().eval()
    net.load_state_dict(weights, strict=True)
    net.compute_dtype = torch.float32
    gen = torch.Generator().manual_seed(seed + 1)
    lat, h, w = 3, 8, 12
    x = torch.randn(1, 16, lat + 1, h, w, generator=gen)
    y = torch.randn(1, 20, lat + 1, h, w, generator=gen)
    pose = torch.randn(1, 16, lat, h, w, generator=gen)
    face = torch.rand(1, 3, 4 * (lat - 1) + 1, 512, 512, generator=gen) * 2 - 1
    clip = torch.randn(1, 257, 1280, generator=gen)
    ctx = torch.randn(1, 9, 64, generator=gen)
    t = torch.tensor([600.0])
    with torch.inference_mode():
        got = net(torch.cat([x, y], 1), t, ctx, clip, animate={"pose": pose, "face": face})
        want = ref([x[0]], t=t, clip_fea=clip, context=[ctx[0]], seq_len=(lat + 1) * h * w // 4, y=[y[0]], pose_latents=pose,
                   face_pixel_values=face)[0][None]
    rel = float((got - want).abs().max() / want.abs().max().clamp_min(1e-12))
    print(f"animate: max |graft - official| / max |official| = {rel:.2e}")
    ok = rel <= 1e-5
    print("wan_animate oracle:", "OK" if ok else "PROBLEM")
    return 0 if ok else 1


def oracle2(seed: int = 0) -> int:
    import torch
    import diffusers.models.transformers.transformer_wan_animate_2 as D

    from graft_core.families.wan.animate.animate2 import WanAnimate2Model, animate2_config_from

    build_mask = D.create_block_mask
    D.create_block_mask = lambda *a, **k: build_mask(*a, **{**k, "_compile": False})
    torch.manual_seed(seed)
    layers = 10
    ref = D.WanAnimate2Transformer3DModel(dim=256, ffn_dim=512, num_heads=2, num_layers=layers, text_dim=64, freq_dim=256, in_dim=36).float().eval()
    with torch.no_grad():
        for n, p in ref.named_parameters():
            if n.endswith(("norm_q.weight", "norm_k.weight", "norm_added_k.weight")) or ".norm3." in n or n.startswith(("img_emb.proj.0", "img_emb.proj.4")):
                p.copy_((1.0 if n.endswith("weight") else 0.0) + torch.randn_like(p) * 0.1)
            elif n.endswith("modulation"):
                p.copy_(torch.randn_like(p) * 0.1)
            elif n.endswith(".bias"):
                p.copy_(torch.randn_like(p) * 0.02)
            else:
                p.copy_(torch.randn_like(p) * (0.6 / max(1, p[0].numel() if p.ndim > 1 else p.numel()) ** 0.5))
    sub = [("to_q", "q"), ("to_k", "k"), ("to_v", "v"), ("to_out.0", "o"), ("add_k_proj", "k_img"), ("add_v_proj", "v_img"), ("norm_added_k", "norm_k_img")]
    names = {}
    for k, v in ref.state_dict().items():  # diffusers names -> the release file's (blocks.N.block.*)
        if k.startswith("blocks."):
            parts = k.split(".")
            rest = "." + ".".join(parts[2:]) + "."
            for a, b in sub:
                rest = rest.replace(f".{a}.", f".{b}.")
            k = f"blocks.{parts[1]}.block{rest[:-1]}"
        names[k] = v
    net = WanAnimate2Model(animate2_config_from({k: v.shape for k, v in names.items()})).float().eval()
    net.load_state_dict(names, strict=True)
    net.compute_dtype = torch.float32
    gen = torch.Generator().manual_seed(seed + 1)
    T, h, w = 3, 4, 6
    drv = torch.randn(16, T, h, w, generator=gen)
    cond = torch.cat([torch.ones(4, T, h, w), drv])
    x, y = torch.randn(16, T + 1, h, w, generator=gen), torch.randn(20, T + 1, h, w, generator=gen)
    ctx_ref, ctx_pos, ctx_neg = (torch.randn(n, 64, generator=gen) for n in (9, 7, 5))
    clip_drv, clip_ref = torch.randn(1, 257, 1280, generator=gen), torch.randn(1, 257, 1280, generator=gen)
    t = torch.tensor([700.0])
    grid = torch.tensor([[T, h // 2, w // 2]])
    cache = D.WanAnimate2KVCache(layers)
    problems = []
    with torch.no_grad():
        ref([drv], timestep=t, encoder_hidden_states=[ctx_ref], condition_latents=[cond], kv_cache=cache, kv_cache_mode="extract",
            seq_len=T * (h // 2) * (w // 2), encoder_hidden_states_image=clip_drv, offset_grid_sizes=grid)
        for name, ctx, unc in (("conditional", ctx_pos, False), ("unconditional", ctx_neg, True)):
            want = ref([x], timestep=t, encoder_hidden_states=[ctx], condition_latents=[y], kv_cache=cache, kv_cache_mode="cached",
                       seq_len=(T + 1) * (h // 2) * (w // 2), encoder_hidden_states_image=clip_ref, reference_grid_sizes=grid,
                       origin_len=(T - 1) * 4 + 1, origin_area=[h * 8, w * 8], is_uncondtion=unc).sample[0][None]
            info = {"driving": torch.cat([drv, cond])[None], "context": ctx_ref[None], "clip": clip_drv, "uncond": unc}
            got = net(torch.cat([x, y])[None], t, ctx[None], clip_ref, animate2=[info])
            rel = float((got - want).abs().max() / want.abs().max().clamp_min(1e-12))
            print(f"animate-2 {name}: max |graft - diffusers| / max |diffusers| = {rel:.2e}")
            if not rel <= 1e-5:
                problems.append(name)
    print("wan_animate oracle2:", "OK" if not problems else f"PROBLEM {problems}")
    return 1 if problems else 0
