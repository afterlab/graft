"""Harness file of the Wan family (families/wan, archs wan21 and wan22): tiny DiTs in the release names (Wan 2.1 T2V bf16,
a legacy scaled-fp8 copy under `model.diffusion_model.`, a GGUF Q8_0 copy, I2V with a CLIP image projection, FLF2V with
its position table, two Wan 2.2 A14B experts named high_noise / low_noise, TI2V 5B on the 48-channel latent), a tiny umT5
encoder (the bundled umT5 tokenizer), tiny Wan 2.1 and Wan 2.2 VAEs, a tiny CLIP vision tower, a LoRA in the lightx2v /
ComfyUI layout (`diffusion_model.`, lora_down / lora_up / alpha, `diff_b`, plus the skipped `diff_m` and CLIP-branch
adapters of lightx2v's A14B files), and the chains: text to video, LoRA 0 / 1, fp8, GGUF, image to video, first/last
frame, the same as two keyframe guides (equal), the two-expert hand-off, TI2V text to video and image to video.

Offline check beyond check_family (CPU, no weights): `oracle()` compares the network with diffusers'
WanTransformer3DModel on tiny weights (T2V, I2V with CLIP tokens, FLF2V, TI2V per-token time), the names mapped by
diffusers' own `convert_wan_transformer_to_diffusers`.

    python -c "from graft_core_dev.families import wan; raise SystemExit(wan.oracle())"
"""

from __future__ import annotations

from pathlib import Path

NAME = "wan"
PLUGIN = "python/plugins/graft-core-nodes"
# The examples need the real files (the header rules know the release sizes only: a 4096-wide text projection); they are
# validated against the model folders, not the tiny files.
EXAMPLES: list[str] = []
DRY = ("model", "fp8", "gguf", "i2v", "flf2v", "ti2v")
MODEL_FOLDER = "wan"
SIZE = 64  # pixels: an 8 x 8 Wan 2.1 latent (4 x 4 tokens), a 4 x 4 Wan 2.2 latent
FRAMES = 9  # 4n+1: 3 latent frames
TEXT_DIM = 64
CLIP_HIDDEN = 64
CLIP_TOKENS = 5  # 28 px at patch 14: 2 x 2 patches + the class token

_VIDEO = {"decode.video": (FRAMES, SIZE, SIZE, 3)}
SHAPES = {name: _VIDEO for name in ("t2v", "lora0", "lora1", "fp8", "gguf", "i2v", "flf2v", "guides", "experts", "ti2v_t2v", "ti2v_i2v")}
EQUAL = [("t2v", "decode.video", "lora0", "decode.video"), ("flf2v", "decode.video", "guides", "decode.video")]
DIFFERENT = [("t2v", "decode.video", "lora1", "decode.video"), ("t2v", "decode.video", "fp8", "decode.video"),
             ("t2v", "decode.video", "gguf", "decode.video"), ("t2v", "decode.video", "experts", "decode.video"),
             ("i2v", "decode.video", "flf2v", "decode.video"), ("ti2v_t2v", "decode.video", "ti2v_i2v", "decode.video")]
SPARSE = {"lora": {"kind": "lora"}}


def tiny_config(**kw):
    from graft_core.families.wan.network import WanConfig

    return WanConfig(**{**dict(dim=256, in_dim=16, out_dim=16, ffn_dim=512, num_layers=2, num_heads=2, text_dim=TEXT_DIM, freq_dim=256), **kw})


CONFIGS = {
    "model": {},
    "i2v": dict(in_dim=36, img_dim=CLIP_HIDDEN),
    "flf2v": dict(in_dim=36, img_dim=CLIP_HIDDEN, img_pos=2 * CLIP_TOKENS),
    "ti2v": dict(in_dim=48, out_dim=48),
}


def tiny_weights(seed: int, **kw) -> dict:
    import torch

    from graft_core.families.wan.network import WanModel

    torch.manual_seed(seed)
    out = {}
    for key, value in WanModel(tiny_config(**kw)).state_dict().items():
        if key.endswith("modulation"):
            out[key] = torch.randn_like(value) * 0.1
        elif key.endswith(".bias"):
            out[key] = torch.randn_like(value) * 0.02
        elif key.endswith("norm_q.weight") or key.endswith("norm_k.weight") or key.endswith("norm_k_img.weight") or ".norm3." in key:
            out[key] = 1.0 + torch.randn_like(value) * 0.1
        elif key.endswith("emb_pos"):
            out[key] = torch.randn_like(value) * 0.1
        elif ".proj.0." in key or ".proj.4." in key:  # image projection LayerNorms
            out[key] = (1.0 if key.endswith("weight") else 0.0) + torch.randn_like(value) * 0.1
        else:
            fan_in = value[0].numel() if value.ndim > 1 else value.numel()
            out[key] = torch.randn_like(value) * (0.6 / max(1, fan_in) ** 0.5)
    return out


WORDS = ("a", "red", "fox", "running", "in", "snow", "static", "blurry", "the", "cat", "on", "beach")
MARK = chr(0x2581)  # SentencePiece's word-start mark


def _varint(n: int) -> bytes:
    out = bytearray()
    while True:
        b, n = n & 0x7F, n >> 7
        out.append(b | (0x80 if n else 0))
        if not n:
            return bytes(out)


def _field(num: int, wire: int, payload: bytes) -> bytes:
    return _varint(num << 3 | wire) + (_varint(len(payload)) + payload if wire == 2 else payload)


def tiny_spiece() -> bytes:
    """A tiny SentencePiece unigram ModelProto (the layout of umT5's spiece_model): pad, eos, unk, whole words with the
    word-start mark, single letters."""
    import struct

    pieces = [("<pad>", 0.0, 3), ("</s>", 0.0, 3), ("<unk>", 0.0, 2), (MARK, -2.0, 1)]
    pieces += [(MARK + w, -1.0 - i * 0.01, 1) for i, w in enumerate(WORDS)]
    pieces += [(c, -5.0, 1) for c in "abcdefghijklmnopqrstuvwxyz,."]
    body = b""
    for piece, score, kind in pieces:
        body += _field(1, 2, _field(1, 2, piece.encode()) + _field(2, 5, struct.pack("<f", score)) + _field(3, 0, _varint(kind)))
    return body


def tiny_text_encoder(seed: int):
    import torch
    from transformers import UMT5Config, UMT5EncoderModel

    from graft_core.text.encoders import spm_proto
    from graft_core.text.encoders.umt5 import EXTRA_IDS, RELEASE

    vocab = len(spm_proto(tiny_spiece())[0]) + EXTRA_IDS
    cfg = UMT5Config(**dict(RELEASE, d_model=TEXT_DIM, d_ff=128, d_kv=32, num_heads=2, num_layers=2, num_decoder_layers=2, vocab_size=vocab,
                            relative_attention_num_buckets=32, use_cache=False))
    torch.manual_seed(seed)
    model = UMT5EncoderModel(cfg)
    with torch.no_grad():
        for name, p in model.named_parameters():
            p.normal_(1.0, 0.1) if "layer_norm" in name else p.normal_(0.0, 0.3)
    return model.eval()


def tiny_clip_vision(seed: int):
    import torch
    from transformers import CLIPVisionConfig, CLIPVisionModelWithProjection

    cfg = CLIPVisionConfig(hidden_size=CLIP_HIDDEN, intermediate_size=128, num_hidden_layers=3, num_attention_heads=16, patch_size=14,
                           image_size=28, projection_dim=32, hidden_act="gelu")
    torch.manual_seed(seed)
    return CLIPVisionModelWithProjection(cfg).eval()


def write(root: Path, seed: int, repo: Path) -> dict[str, Path]:
    import torch

    from graft_core.components.vae import wan as wvae
    from graft_core_dev.tiny import writers

    weights = tiny_weights(seed)
    blocks = [k[: -len(".weight")] for k in weights if k.endswith(".weight") and weights[k].ndim == 2 and k.startswith("blocks.")]
    prefixed = {f"model.diffusion_model.{k}": v for k, v in weights.items()}
    files = {
        "model": writers.write_safetensors(root / "tiny-wan2.1-t2v-1.3b.safetensors", weights, dtype=torch.bfloat16),
        "fp8": writers.write_quantized(root / "tiny-wan2.1-t2v-1.3b-fp8-scaled.safetensors", prefixed, "fp8_legacy",
                                       layers=[f"model.diffusion_model.{k}" for k in blocks], style="legacy"),
        "gguf": writers.write_gguf_q8_0(root / "tiny-wan2.1-t2v-1.3b-Q8_0.gguf", weights, arch="wan"),
        "i2v": writers.write_safetensors(root / "tiny-wan2.1-i2v-14b.safetensors", tiny_weights(seed + 3, **CONFIGS["i2v"]), dtype=torch.bfloat16),
        "flf2v": writers.write_safetensors(root / "tiny-wan2.1-flf2v-14b.safetensors", tiny_weights(seed + 4, **CONFIGS["flf2v"]),
                                           dtype=torch.bfloat16),
        "high": writers.write_safetensors(root / "tiny-wan2.2-t2v-a14b-high_noise.safetensors", tiny_weights(seed + 5), dtype=torch.bfloat16),
        "low": writers.write_safetensors(root / "tiny-wan2.2-t2v-a14b-low_noise.safetensors", tiny_weights(seed + 6), dtype=torch.bfloat16),
        "ti2v": writers.write_safetensors(root / "tiny-wan2.2-ti2v-5b.safetensors", tiny_weights(seed + 7, **CONFIGS["ti2v"]), dtype=torch.bfloat16),
    }
    enc = tiny_text_encoder(seed)
    te = {k: v.detach().to(torch.bfloat16).clone() for k, v in enc.state_dict().items() if k != "encoder.embed_tokens.weight"}
    te["spiece_model"] = torch.frombuffer(bytearray(tiny_spiece()), dtype=torch.uint8)
    files["text"] = writers.write_safetensors(root / "tiny-umt5.safetensors", te)
    cv = tiny_clip_vision(seed + 1)
    files["clip_vision"] = writers.write_safetensors(root / "tiny-clip-vision-h.safetensors",
                                                     {k: v.detach().contiguous() for k, v in cv.state_dict().items()})
    torch.manual_seed(seed + 2)
    vae21 = wvae.WanVAE(wvae.WanVaeConfig(16, 8, 8, (1, 2, 4, 4), 1, (False, True, True), 3, 3, 3, False, True))
    files["vae"] = writers.write_safetensors(root / "tiny-wan2.1-vae.safetensors", {k: v.detach().contiguous() for k, v in vae21.state_dict().items()})
    vae22 = wvae.WanVAE(wvae.WanVaeConfig(48, 8, 12, (1, 2, 4, 4), 2, (False, True, True), 12, 12, 3, True, True, patch=2))
    files["vae22"] = writers.write_safetensors(root / "tiny-wan2.2-vae.safetensors", {k: v.detach().contiguous() for k, v in vae22.state_dict().items()})
    gen = torch.Generator().manual_seed(seed + 1)
    targets = {"blocks.0.self_attn.q": (256, 256), "blocks.1.cross_attn.k": (256, TEXT_DIM and 256), "blocks.0.ffn.0": (512, 256),
               "blocks.1.ffn.2": (256, 512), "head.head": (64, 256)}
    lora = {}
    for module, (out_dim, in_dim) in targets.items():
        lora[f"diffusion_model.{module}.lora_down.weight"] = torch.randn(4, in_dim, generator=gen) * 0.3
        lora[f"diffusion_model.{module}.lora_up.weight"] = torch.randn(out_dim, 4, generator=gen) * 0.3
        lora[f"diffusion_model.{module}.alpha"] = torch.tensor(4.0)
    lora["diffusion_model.blocks.0.self_attn.q.diff_b"] = torch.randn(256, generator=gen) * 0.1
    lora["diffusion_model.blocks.0.norm3.diff"] = torch.randn(256, generator=gen) * 0.1
    # what lightx2v's A14B files also carry: modulation offsets and (on a network without it) the CLIP branch; both skipped
    lora["diffusion_model.blocks.0.diff_m"] = torch.randn(1, 6, 256, generator=gen) * 0.1
    lora["diffusion_model.blocks.1.cross_attn.k_img.lora_down.weight"] = torch.randn(4, 256, generator=gen) * 0.3
    lora["diffusion_model.blocks.1.cross_attn.k_img.lora_up.weight"] = torch.randn(256, 4, generator=gen) * 0.3
    files["lora"] = writers.write_safetensors(root / "tiny-wan-lora.safetensors", lora, dtype=torch.bfloat16)
    return files


def _file(path: Path, kind: str, arch: str = "wan21") -> dict:
    return {"path": str(path), "name": path.name, "kind": kind, "arch": arch}


def chains(files: dict[str, Path]) -> dict[str, list[dict]]:
    image = str(Path(__file__).resolve().parents[6] / "examples/input/source.png")

    def load(role: str = "model", family: str = "wan21", expert: str = "auto", vae: str = "vae") -> list[dict]:
        return [{"id": "load", "node": "LoadWanModel", "inputs": {"file": _file(files[role], "diffusion_model", family), "expert": expert,
                                                             "weight_dtype": "auto", "memory_mode": "auto"}},
                {"id": "te", "node": "LoadWanTextEncoder", "inputs": {"file": _file(files["text"], "text_encoder", "-"), "family": family,
                                                                      "weight_dtype": "auto", "device": "cpu"}},
                {"id": "vae", "node": "LoadVAE", "inputs": {"vae": _file(files[vae], "vae", family), "family": family, "dtype": "fp32"}},
                {"id": "cond", "node": "TextEncodeWan", "inputs": {"clip": {"$from": "te.clip"}, "text": "a red fox running in snow"}},
                {"id": "neg", "node": "TextEncodeWan", "inputs": {"clip": {"$from": "te.clip"}, "text": "static, blurry"}}]

    def empty(family: str = "wan21") -> dict:
        return {"id": "empty", "node": "EmptyLatent", "inputs": {"arch": family, "preset": "custom", "width": SIZE, "height": SIZE, "batch": 1,
                                                                 "frames": FRAMES}}

    def i2v(end: bool = False, clip: bool = True) -> list[dict]:
        steps = [{"id": "img", "node": "LoadImage", "inputs": {"file": {"path": image}}}]
        inputs = {"positive": {"$from": "cond.conditioning"}, "negative": {"$from": "neg.conditioning"}, "vae": {"$from": "vae.vae"},
                  "start_image": {"$from": "img.image"}, "width": SIZE, "height": SIZE, "frames": FRAMES, "batch": 1}
        if clip:
            inputs["clip_vision"] = _file(files["clip_vision"], "clip_vision", "-")
        if end:
            steps.append({"id": "flip", "node": "ImageScale", "inputs": {"image": {"$from": "img.image"}, "mode": "to_size", "width": 96,
                                                                         "height": 64}})
            inputs["end_image"] = {"$from": "flip.image"}
        return [*steps, {"id": "i2v", "node": "WanImageToVideo", "inputs": inputs}]

    def sample(model: str = "load.model", latent: str = "empty.latent", pos: str = "cond.conditioning", neg: str = "neg.conditioning",
               model_2: str | None = None) -> dict:
        inputs = {"model": {"$from": model}, "positive": {"$from": pos}, "negative": {"$from": neg}, "latent": {"$from": latent}, "seed": 7,
                  "steps": 4, "cfg": 5.0, "sampler": "uni_pc", "scheduler": "simple", "denoise": 1.0}
        if model_2:
            inputs["model_2"] = {"$from": model_2}
            inputs["cfg_2"] = 3.0
        return {"id": "sample", "node": "Sampler", "inputs": inputs}

    def decode(latent: str = "sample.latent") -> dict:
        return {"id": "decode", "node": "VAEDecodeVideo", "inputs": {"vae": {"$from": "vae.vae"}, "latent": {"$from": latent}, "fps": 0.0,
                                                                    "tiled": False, "tile_size": 512, "overlap": 64, "temporal_chunk": 0}}

    def lora(strength: float) -> dict:
        return {"id": "lora", "node": "LoadLoRA", "inputs": {"model": {"$from": "load.model"}, "lora": _file(files["lora"], "lora"),
                                                             "strength_model": strength, "strength_clip": 0.0}}

    def keyframes() -> list[dict]:  # FLF2V's two pictures as frame guides at 0 and -1 (= start_image / end_image)
        return [{"id": "img", "node": "LoadImage", "inputs": {"file": {"path": image}}},
                {"id": "flip", "node": "ImageScale", "inputs": {"image": {"$from": "img.image"}, "mode": "to_size", "width": 96, "height": 64}},
                {"id": "g0", "node": "FrameGuide", "inputs": {"image": {"$from": "img.image"}, "frame_index": 0, "strength": 1.0, "role": "keyframe"}},
                {"id": "g1", "node": "FrameGuide", "inputs": {"guides": {"$from": "g0.guides"}, "image": {"$from": "flip.image"}, "frame_index": -1,
                                                             "strength": 1.0, "role": "keyframe"}},
                {"id": "i2v", "node": "WanImageToVideo", "inputs": {"positive": {"$from": "cond.conditioning"}, "negative": {"$from": "neg.conditioning"},
                                                                   "vae": {"$from": "vae.vae"}, "guides": {"$from": "g1.guides"},
                                                                   "clip_vision": _file(files["clip_vision"], "clip_vision", "-"), "width": SIZE,
                                                                   "height": SIZE, "frames": FRAMES, "batch": 1}}]

    i2v_sample = [sample(latent="i2v.latent", pos="i2v.positive", neg="i2v.negative"), decode()]
    low = {"id": "low", "node": "LoadWanModel", "inputs": {"file": _file(files["low"], "diffusion_model"), "expert": "auto", "weight_dtype": "auto",
                                                       "memory_mode": "auto"}}
    return {
        "t2v": [*load(), empty(), sample(), decode()],
        "lora0": [*load(), lora(0.0), empty(), sample("lora.model"), decode()],
        "lora1": [*load(), lora(1.0), empty(), sample("lora.model"), decode()],
        "fp8": [*load("fp8"), empty(), sample(), decode()],
        "gguf": [*load("gguf"), empty(), sample(), decode()],
        "i2v": [*load("i2v"), *i2v(), *i2v_sample],
        "flf2v": [*load("flf2v"), *i2v(end=True), *i2v_sample],
        "guides": [*load("flf2v"), *keyframes(), *i2v_sample],
        "experts": [*load("high"), low, empty(), sample(model_2="low.model"), decode()],
        "ti2v_t2v": [*load("ti2v", "wan22", vae="vae22"), empty("wan22"), sample(), decode()],
        "ti2v_i2v": [*load("ti2v", "wan22", vae="vae22"), *i2v(clip=False), *i2v_sample],
    }


def dry(header: dict):
    """The network on meta, sized from the header, against the loader's key conversion."""
    from graft_core_dev.tiny.dry import dry_load

    from graft_core.families.wan.inspect import detect
    from graft_core.families.wan.loaders import convert

    gguf = any(k.startswith("blocks.") and getattr(v, "dtype", "") not in ("BF16", "F16", "F32", "F8_E4M3", "F8_E5M2", "I8", "U8")
               for k, v in header.items()) and not any(k.endswith(".comfy_quant") for k in header)
    info = detect(header, gguf=False)

    def build(shapes):
        from graft_core.families.wan.network import WanModel

        return WanModel(info.config)

    def names(shapes):
        return convert({k: v for k, v in shapes.items() if not k.endswith((".scale_weight", ".scale_input"))}, info)

    del gguf
    return dry_load(header, build, names)


# -- offline oracle --------------------------------------------------------------------------------------------------


def _rel(a, b) -> float:
    return float((a.float() - b.float()).abs().max() / b.float().abs().max().clamp_min(1e-12))


def transformer_oracle(seed: int = 0) -> list[str]:
    """The network against diffusers' WanTransformer3DModel with the same tiny weights in fp32: T2V, I2V (CLIP tokens),
    FLF2V (two pictures, the position table) and TI2V 5B (model time per token, frame 0 at t = 0)."""
    import torch
    from diffusers import WanTransformer3DModel
    from diffusers.loaders.single_file_utils import convert_wan_transformer_to_diffusers

    from graft_core.families.wan.network import WanModel

    lines, problems = [], []
    gen = torch.Generator().manual_seed(seed + 9)
    cases = {"t2v": CONFIGS["model"], "i2v": CONFIGS["i2v"], "flf2v": CONFIGS["flf2v"], "ti2v": CONFIGS["ti2v"]}
    for case, kw in cases.items():
        cfg = tiny_config(**kw)
        weights = tiny_weights(seed, **kw)
        net = WanModel(cfg).float().eval()
        net.load_state_dict(weights, strict=True)
        net.compute_dtype = torch.float32
        ref = WanTransformer3DModel(patch_size=cfg.patch, num_attention_heads=cfg.num_heads, attention_head_dim=cfg.dim // cfg.num_heads,
                                    in_channels=cfg.in_dim, out_channels=cfg.out_dim, text_dim=cfg.text_dim, freq_dim=cfg.freq_dim,
                                    ffn_dim=cfg.ffn_dim, num_layers=cfg.num_layers, cross_attn_norm=cfg.cross_attn_norm, eps=cfg.eps,
                                    image_dim=cfg.img_dim, added_kv_proj_dim=cfg.dim if cfg.img_dim else None, rope_max_seq_len=1024,
                                    pos_embed_seq_len=cfg.img_pos).float().eval()
        converted = convert_wan_transformer_to_diffusers(dict(weights))
        if "img_emb.emb_pos" in converted:  # FLF2V's position table: diffusers 0.43's converter leaves it unrenamed
            converted["condition_embedder.image_embedder.pos_embed"] = converted.pop("img_emb.emb_pos")
        missing, unexpected = ref.load_state_dict(converted, strict=False)
        if missing or unexpected:
            problems.append(f"{case}: diffusers names missing {missing[:3]}, unexpected {unexpected[:3]}")
        b, t, h, w = 2, 3, 6, 8
        x = torch.randn(b, cfg.in_dim, t, h, w, generator=gen)
        ctx = torch.randn(b, 512, cfg.text_dim, generator=gen)
        clip = torch.randn(b, cfg.img_pos or CLIP_TOKENS, cfg.img_dim, generator=gen) if cfg.img_dim else None
        if case == "ti2v":
            seq = t * (h // 2) * (w // 2)
            ts = torch.tensor([900.0, 400.0])[:, None].expand(b, seq).clone()
            ts[:, : (h // 2) * (w // 2)] = 0.0  # frame 0 kept clean
        else:
            ts = torch.tensor([900.0, 400.0])
        with torch.inference_mode():
            got = net(x, ts, ctx, clip)
            # diffusers takes FLF2V's two pictures stacked on the batch ([2 B, 257, 1280]) and folds them per item
            ref_clip = clip if clip is None or not cfg.img_pos else clip.reshape(-1, cfg.img_pos // 2, clip.shape[-1])
            want = ref(x, ts, ctx, encoder_hidden_states_image=ref_clip, return_dict=False)[0]
        rel = _rel(got, want)
        lines.append(f"transformer {case}: max |graft - diffusers| / max |diffusers| = {rel:.2e}")
        if not rel <= 1e-5:
            problems.append(f"transformer {case}: relative difference {rel:.2e} above 1e-5")
    return lines + [f"PROBLEM {p}" for p in problems]


def oracle(seed: int = 0) -> int:
    lines = transformer_oracle(seed)
    print("\n".join(lines))
    bad = [line for line in lines if line.startswith("PROBLEM")]
    print("wan oracle:", "OK" if not bad else f"{len(bad)} problems")
    return 1 if bad else 0
