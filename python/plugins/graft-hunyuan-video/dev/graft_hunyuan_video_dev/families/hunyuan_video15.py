"""Harness file of the HunyuanVideo 1.5 family (`python -m graft_core_dev.check_family hunyuan_video15`).

Tiny files with the release's names: the transformer (2 blocks of 2 x 32, bf16, bare names as the Comfy-Org split files),
its legacy scaled-fp8 copy (`scaled_fp8` marker + `scale_weight`, the released fp8 files' format), a MeanFlow copy with
`time_r_in` (the step-distilled I2V layout) and the 480p I2V metadata, the VAE (32 latent channels, small widths), a
Qwen2.5-VL text encoder (the shared text-check tiny), a byT5 encoder and a SigLIP vision tower; one ComfyUI-named LoRA and
one diffusers / PEFT-named LoRA (split q / k / v into the fused qkv, the swapped `norm_out`); a super-resolution
transformer (98-channel input, MeanFlow, 720p SR metadata) and both latent upsampler layouts.
Chains: T2V at CFG 2 and CFG 1, fp8, LoRA 0 / 1, the diffusers LoRA, I2V on the MeanFlow file from a frame of the T2V
clip, super-resolution (T2V -> 720p-layout upsampler to twice the size -> SR transformer, with the start image), and the
1080p-layout upsampler alone. Captured headers
(`$GRAFT_SCRATCH_DIR/headers/hunyuan_video15/`) dry-load against the network and VAE; the LoRA header's modules must all
resolve in the LoRA index of the 480p transformer header.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

NAME = "hunyuan_video15"
PLUGIN = "python/plugins/graft-hunyuan-video"
EXAMPLES = ["python/plugins/graft-hunyuan-video/examples/hunyuan-video15-t2v.graft",
            "python/plugins/graft-hunyuan-video/examples/hunyuan-video15-i2v.graft",
            "python/plugins/graft-hunyuan-video/examples/hunyuan-video15-t2v-sr.graft"]
DRY = ("model", "fp8", "meanflow", "vae", "sr", "up720", "up1080")
MODEL_FOLDER = "hunyuan_video15"
SIZE = 64
LENGTH = 5

_VIDEO = {"decode.video": (LENGTH, SIZE, SIZE, 3), "sample.latent": (1, 32, 2, SIZE // 16, SIZE // 16)}
SHAPES = {n: _VIDEO for n in ("t2v", "cfg1", "fp8", "lora0", "lora1")}
SHAPES["loader"] = {"empty.latent": (1, 32, 2, SIZE // 16, SIZE // 16)}
SHAPES["i2v"] = {"i2v.latent": (1, 32, 2, SIZE // 16, SIZE // 16), "decode2.video": (LENGTH, SIZE, SIZE, 3)}
SHAPES["lorad"] = _VIDEO
SR = 2 * SIZE
SHAPES["sr"] = {"up.latent": (1, 32, 2, SR // 16, SR // 16), "srcond.latent": (1, 32, 2, SR // 16, SR // 16),
                "sample3.latent": (1, 32, 2, SR // 16, SR // 16), "decode3.video": (LENGTH, SR, SR, 3)}
SHAPES["up1080"] = {"up.latent": (1, 32, 2, SR // 16, SR // 16)}
EQUAL = [("t2v", "decode.video", "lora0", "decode.video")]
DIFFERENT = [("t2v", "decode.video", "lora1", "decode.video"), ("t2v", "decode.video", "cfg1", "decode.video"),
             ("t2v", "decode.video", "fp8", "decode.video"), ("t2v", "decode.video", "lorad", "decode.video")]
SPARSE = {"model": {"kind": "diffusion_model", "arch": NAME}, "vae": {"kind": "vae", "arch": NAME}, "sr": {"kind": "diffusion_model", "arch": NAME},
          "up720": {"kind": "latent_upscaler", "arch": NAME}, "up1080": {"kind": "latent_upscaler", "arch": NAME}}

TEXT = 256  # the tiny Qwen2.5-VL hidden size
GLYPH = 32
VISION = 64
LORA = {"double_blocks.0.img_attn.qkv": (192, 64), "double_blocks.1.txt_mlp.0": (256, 64)}
LORA_DIFFUSERS = {"transformer_blocks.0.attn.to_k": (64, 64), "transformer_blocks.1.attn.add_v_proj": (64, 64),
                  "transformer_blocks.1.ff_context.net.2": (64, 256), "norm_out.linear": (128, 64)}


def _tiny_dit(meanflow: bool, in_channels: int = 65):
    from graft_hunyuan_video.network import HV15Config, HunyuanVideo15DiT

    cfg = HV15Config(hidden=64, heads=2, layers=2, refiner_layers=1, mlp_hidden=256, refiner_mlp_hidden=256, text_dim=TEXT, byt5_dim=GLYPH,
                     byt5_hidden=64, vision_dim=VISION, meanflow=meanflow, in_channels=in_channels)
    return HunyuanVideo15DiT(cfg)


def _weights(module, seed: int):
    import torch

    gen = torch.Generator().manual_seed(seed)
    out = {}
    for key, value in module.state_dict().items():
        if key.endswith(("norm.weight", "layernorm.weight", "norm1.weight", "norm2.weight", "proj.0.weight", "proj.4.weight")) and value.ndim == 1:
            out[key] = 1.0 + torch.randn(value.shape, generator=gen) * 0.1
        elif key.endswith(".bias") or value.ndim == 1:
            out[key] = torch.randn(value.shape, generator=gen) * 0.02
        else:
            fan = max(1, value[0].numel())
            out[key] = torch.randn(value.shape, generator=gen) * (0.15 / fan**0.5)
    # A small output projection keeps the velocity small, so the cross-family attention check's tolerance sees kernel
    # differences rather than bf16 rounding of an order-one prediction (as the FLUX.2 harness does).
    out["final_layer.linear.weight"] = out["final_layer.linear.weight"] * 0.05
    return out


def _tiny_vae(seed: int):
    import torch

    from graft_hunyuan_video.vae import HunyuanVideo15VAE

    cfg = {"latent": 32, "enc_widths": [8, 16, 32, 64, 64], "enc_layers": 1, "enc_temporal": [False, False, True, True, False],
           "enc_resample": [True, True, True, True, False], "dec_widths": [64, 64, 32, 16, 8], "dec_layers": 2,
           "dec_temporal": [True, True, False, False, False], "dec_resample": [True, True, True, True, False]}
    torch.manual_seed(seed)
    vae = HunyuanVideo15VAE(cfg)
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in vae.named_parameters():
            if name.endswith("gamma"):
                p.copy_(1.0 + torch.randn(p.shape, generator=gen) * 0.1)
    return vae


def _tiny_byt5(seed: int):
    import torch
    from transformers import T5Config, T5EncoderModel

    torch.manual_seed(seed)
    cfg = T5Config(vocab_size=1510, d_model=GLYPH, d_kv=8, d_ff=64, num_layers=2, num_heads=4, feed_forward_proj="gated-gelu",
                   relative_attention_num_buckets=32, relative_attention_max_distance=128, is_encoder_decoder=False, use_cache=False)
    return T5EncoderModel(cfg).eval()


def _tiny_siglip(seed: int):
    import torch
    from transformers import SiglipVisionConfig, SiglipVisionModel

    torch.manual_seed(seed)
    cfg = SiglipVisionConfig(hidden_size=VISION, intermediate_size=128, num_hidden_layers=1, num_attention_heads=16, image_size=384, patch_size=14)
    return SiglipVisionModel(cfg).eval()


def write(root: Path, seed: int, repo: Path) -> dict[str, Path]:
    import torch

    from graft_core_dev.text_check import tiny_model
    from graft_core_dev.tiny import writers

    root.mkdir(parents=True, exist_ok=True)
    weights = _weights(_tiny_dit(False), seed)
    mf = {**weights, **{k.replace("time_in.", "time_r_in."): v * 0.5 for k, v in weights.items() if k.startswith("time_in.")}}
    linears = [k[: -len(".weight")] for k, v in weights.items() if k.endswith(".weight") and v.ndim == 2 and k != "cond_type_embedding.weight"]
    files = {
        "model": writers.write_safetensors(root / "tiny-hv15-480p-t2v.safetensors", weights, dtype=torch.bfloat16,
                                           metadata={"model_type": "hunyuanvideo1.5_480p_t2v"}),
        "fp8": writers.write_quantized(root / "tiny-hv15-480p-t2v-fp8.safetensors", weights, "fp8_legacy", layers=linears, style="metadata"),
        "meanflow": writers.write_safetensors(root / "tiny-hv15-480p-i2v-step.safetensors", mf, dtype=torch.bfloat16,
                                              metadata={"model_type": "hunyuanvideo1.5_480p_i2v_step_distilled"}),
    }
    vae = _tiny_vae(seed + 1)
    files["vae"] = writers.write_safetensors(root / "tiny-hv15-vae.safetensors", {k: v.detach().contiguous() for k, v in vae.state_dict().items()},
                                             dtype=torch.float16)
    enc = tiny_model("qwen2_5_vl", seed)
    te = {f"model.{k}": v.detach().clone() for k, v in enc.state_dict().items()}
    te["visual.patch_embed.proj.weight"] = torch.zeros(8, 3, 2, 14, 14, dtype=torch.bfloat16)
    files["text"] = writers.write_safetensors(root / "tiny-qwen25vl.safetensors", te)
    files["glyph"] = writers.write_safetensors(root / "tiny-byt5.safetensors", {k: v.detach().contiguous() for k, v in _tiny_byt5(seed + 2).state_dict().items()
                                                                                 if k != "encoder.embed_tokens.weight"})
    files["siglip"] = writers.write_safetensors(root / "tiny-siglip.safetensors", {k: v.detach().contiguous() for k, v in _tiny_siglip(seed + 3).state_dict().items()},
                                                dtype=torch.float16)
    gen = torch.Generator().manual_seed(seed + 4)
    lora = {}
    for module, (out_dim, in_dim) in LORA.items():
        lora[f"diffusion_model.{module}.lora_down.weight"] = torch.randn(4, in_dim, generator=gen) * 0.5
        lora[f"diffusion_model.{module}.lora_up.weight"] = torch.randn(out_dim, 4, generator=gen) * 0.5
        lora[f"diffusion_model.{module}.alpha"] = torch.tensor(4.0)
    files["lora"] = writers.write_safetensors(root / "tiny-hv15-lora.safetensors", lora, dtype=torch.bfloat16)
    lora = {}
    for module, (out_dim, in_dim) in LORA_DIFFUSERS.items():
        lora[f"transformer.{module}.lora_A.weight"] = torch.randn(4, in_dim, generator=gen) * 0.5
        lora[f"transformer.{module}.lora_B.weight"] = torch.randn(out_dim, 4, generator=gen) * 0.5
    files["lorad"] = writers.write_safetensors(root / "tiny-hv15-lora-diffusers.safetensors", lora, dtype=torch.bfloat16)
    files["sr"] = writers.write_safetensors(root / "tiny-hv15-720p-sr.safetensors", _weights(_tiny_dit(True, 98), seed + 5), dtype=torch.bfloat16,
                                            metadata={"model_type": "hunyuanvideo1.5_720p_sr_distilled"})
    from graft_hunyuan_video import sr

    torch.manual_seed(seed + 6)
    files["up720"] = writers.write_safetensors(root / "tiny-hv15-latent-upsampler-720p.safetensors",
                                               {k: v.detach().contiguous() * 0.3 for k, v in sr.Upsampler720(32, 16, 32, 2).state_dict().items()},
                                               dtype=torch.float32)
    up = sr.Upsampler1080(32, [16, 24], 2, 32)
    files["up1080"] = writers.write_safetensors(root / "tiny-hv15-latent-upsampler-1080p.safetensors",
                                                {k: v.detach().contiguous() for k, v in up.state_dict().items()}, dtype=torch.float32)
    return files


def _file(path: Path, kind: str, arch: str = NAME) -> dict:
    return {"path": str(path), "name": path.name, "kind": kind, "arch": arch}


def chains(files: dict[str, Path]) -> dict[str, list[dict]]:
    def load(role: str = "model") -> list[dict]:
        return [{"id": "load", "node": "LoadHunyuanVideo15Model", "inputs": {"file": _file(files[role], "diffusion_model"), "variant": "auto",
                                                                             "weight_dtype": "auto", "memory_mode": "auto"}},
                {"id": "te", "node": "LoadHunyuanVideo15TextEncoder", "inputs": {"file": _file(files["text"], "text_encoder", "-"),
                                                                                 "storage": "auto", "device": "cpu"}},
                {"id": "gl", "node": "LoadHunyuanVideo15GlyphEncoder", "inputs": {"file": _file(files["glyph"], "text_encoder", "-"), "device": "cpu"}},
                {"id": "vae", "node": "LoadVAE", "inputs": {"vae": _file(files["vae"], "vae"), "family": "auto", "dtype": "fp32"}},
                {"id": "cond", "node": "TextEncodeHunyuanVideo15", "inputs": {"clip": {"$from": "te.clip"}, "glyph": {"$from": "gl.glyph"},
                                                                              "text": 'a red fox holding a sign that says "hello"'}},
                {"id": "neg", "node": "TextEncodeHunyuanVideo15", "inputs": {"clip": {"$from": "te.clip"}, "text": ""}}]

    empty = {"id": "empty", "node": "EmptyHunyuanVideo15Latent", "inputs": {"width": SIZE, "height": SIZE, "length": LENGTH, "batch": 1}}

    def sample(model: str = "load.model", *, cfg: float = 2.0, latent: str = "empty.latent", pos: str = "cond.conditioning",
               neg: str = "neg.conditioning", sid: str = "sample", steps: int = 2) -> dict:
        return {"id": sid, "node": "Sampler", "inputs": {"model": {"$from": model}, "positive": {"$from": pos}, "negative": {"$from": neg},
                                                        "latent": {"$from": latent}, "seed": 7, "steps": steps, "cfg": cfg, "sampler": "euler",
                                                        "scheduler": "simple", "denoise": 1.0}}

    def decode(did: str = "decode", latent: str = "sample.latent") -> dict:
        return {"id": did, "node": "VAEDecodeVideo", "inputs": {"vae": {"$from": "vae.vae"}, "latent": {"$from": latent}, "fps": 0.0,
                                                               "tiled": False, "tile_size": 512, "overlap": 64, "temporal_chunk": 0}}

    def lora(strength: float) -> list[dict]:
        return [{"id": "lora", "node": "LoadLoRA", "inputs": {"model": {"$from": "load.model"}, "lora": _file(files["lora"], "lora"),
                                                              "strength_model": strength, "strength_clip": 0.0}},
                empty, sample("lora.model"), decode()]

    i2v = [
        {"id": "frames", "node": "VideoFrames", "inputs": {"video": {"$from": "decode.video"}}},
        {"id": "load2", "node": "LoadHunyuanVideo15Model", "inputs": {"file": _file(files["meanflow"], "diffusion_model"), "variant": "auto",
                                                                      "weight_dtype": "auto", "memory_mode": "auto"}},
        {"id": "i2v", "node": "HunyuanVideo15ImageToVideo", "inputs": {"positive": {"$from": "cond.conditioning"}, "negative": {"$from": "neg.conditioning"},
                                                                       "vae": {"$from": "vae.vae"}, "image_encoder": _file(files["siglip"], "clip_vision", "-"),
                                                                       "start_image": {"$from": "frames.images"}, "width": SIZE, "height": SIZE,
                                                                       "length": LENGTH, "batch": 1}},
        sample("load2.model", cfg=1.0, latent="i2v.latent", pos="i2v.positive", neg="i2v.negative", sid="sample2", steps=3),
        decode("decode2", "sample2.latent"),
    ]
    def upsample(role: str) -> dict:
        return {"id": "up", "node": "HunyuanVideo15LatentUpsample", "inputs": {"latent": {"$from": "sample.latent"},
                                                                             "upsampler": _file(files[role], "latent_upscaler"),
                                                                             "width": SR, "height": SR}}

    super_res = [
        upsample("up720"),
        {"id": "frames", "node": "VideoFrames", "inputs": {"video": {"$from": "decode.video"}}},
        {"id": "load3", "node": "LoadHunyuanVideo15Model", "inputs": {"file": _file(files["sr"], "diffusion_model"), "variant": "auto",
                                                                      "weight_dtype": "auto", "memory_mode": "auto"}},
        {"id": "srcond", "node": "HunyuanVideo15SuperResolution", "inputs": {"positive": {"$from": "cond.conditioning"},
                                                                             "negative": {"$from": "neg.conditioning"}, "latent": {"$from": "up.latent"},
                                                                             "noise_augmentation": 0.7, "noise_seed": 3, "vae": {"$from": "vae.vae"},
                                                                             "start_image": {"$from": "frames.images"}}},
        sample("load3.model", cfg=1.0, latent="srcond.latent", pos="srcond.positive", neg="srcond.negative", sid="sample3", steps=2),
        decode("decode3", "sample3.latent"),
    ]
    lorad = [{"id": "lora", "node": "LoadLoRA", "inputs": {"model": {"$from": "load.model"}, "lora": _file(files["lorad"], "lora"),
                                                           "strength_model": 1.0, "strength_clip": 0.0}},
             empty, sample("lora.model"), decode()]
    return {
        "loader": [load()[0], empty],
        "lorad": [*load(), *lorad],
        "sr": [*load(), empty, sample(), decode(), *super_res],
        "up1080": [*load(), empty, sample(), upsample("up1080")],
        "t2v": [*load(), empty, sample(), decode()],
        "cfg1": [*load(), empty, sample(cfg=1.0), decode()],
        "fp8": [*load("fp8"), empty, sample(), decode()],
        "lora0": [*load(), *lora(0.0)],
        "lora1": [*load(), *lora(1.0)],
        "i2v": [*load(), empty, sample(), decode(), *i2v],
    }


def _lora_report(header: dict):
    """Every module the LoRA names resolves in the transformer's LoRA index (built from the captured 480p T2V header)."""
    from graft_core_dev.tiny.dry import DryReport, read_captured

    from graft_hunyuan_video.lora import transformer_index
    from graft_hunyuan_video.network import strip

    report = DryReport()
    root = Path(os.environ.get("GRAFT_SCRATCH_DIR", "")) / "headers" / NAME
    base = sorted(root.glob("*480p_t2v*.header.json"))
    if not base:
        report.error = "no captured 480p T2V header to index"
        return report
    table, _ = strip({k: v.shape for k, v in read_captured(base[0]).items()})
    index = transformer_index({k: tuple(v) for k, v in table.items() if not k.endswith((".scale_weight",)) and k != "scaled_fp8"})
    mods = sorted({k[len("diffusion_model."):].rsplit(".", 2)[0] if k.endswith((".lora_down.weight", ".lora_up.weight")) else None
                   for k in header} - {None})
    report.missing = [m for m in mods if index.get(m) is None]
    report.formats = {"lora modules": len(mods)}
    return report


def dry(header: dict):
    """The VAE or the transformer on meta, config from the header's shapes; a LoRA header against the LoRA index."""
    from graft_core_dev.tiny.dry import dry_load

    if any(k.endswith(".lora_down.weight") for k in header):
        return _lora_report(header)
    if "in_conv.conv.weight" in header or "up.0.block.0.conv1.conv.weight" in header:
        from graft_hunyuan_video.sr import build_from_shapes

        return dry_load(header, lambda shapes: build_from_shapes(shapes)[0])
    if "decoder.conv_in.conv.weight" in header:
        from graft_hunyuan_video.vae import HunyuanVideo15VAE, config_from_shapes

        return dry_load(header, lambda shapes: HunyuanVideo15VAE(config_from_shapes(shapes)))

    from graft_hunyuan_video.network import HunyuanVideo15DiT, config_from_shapes, fused_shapes, strip

    def names(shapes):
        table, _ = strip(shapes)
        return fused_shapes({k: v for k, v in table.items() if k != "scaled_fp8" and not k.endswith(".scale_weight")})

    return dry_load(header, lambda shapes: HunyuanVideo15DiT(config_from_shapes(names(shapes))), names)


def _host_for(plugin_dir: Path):
    """Both packs in one host (the HunyuanVideo nodes run on the core pack's shared nodes)."""
    from graft_worker import _protocol as p

    from graft_core_dev.tools.node_harness import NodeHost

    repo = Path(__file__).resolve().parents[6]
    host = NodeHost(repo / "python/plugins/graft-core-nodes")
    root = Path(plugin_dir).resolve()
    manifest = json.loads((root / "graft-plugin.json").read_text(encoding="utf-8"))
    host.plugins.load(p.PluginLoad(name=manifest["name"], version=manifest["version"], root=str(root), manifest_hash=manifest["manifest_hash"]))
    host.nodes = {n.spec["id"]: n for n in host.plugins.by_entry.values()}
    return host


def _install_host() -> None:
    from graft_core_dev.tiny import chain

    chain.host_for = _host_for


_install_host()
