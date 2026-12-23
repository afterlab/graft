"""Harness file of the MiniMax H3 family (`python -m graft_core_dev.check_family h3`): the video, audio and H3-Image VAEs,
and the video-with-sound transformer (T2VA, FL2VA) on the shared MiniMax DiT.

Tiny files in the published single-file layout: the video VAE (36-layer naming, fp16, latent statistics in the metadata),
the same weights in the 24-layer variant's naming (`decoder.blocks.*`, no mask token), the H3-Image VAE and the audio VAE
(fp32). Chains: picture -> H3-Image VAE encode -> decode, and picture -> video VAE encode (one frame) through the core
VAE nodes; both video namings must give the same latent. The audio VAE is loaded and dispatched (its encode and decode
run in the tiny differential check against diffusers, dev/graft_core_dev/families/h3_oracle.py).

Transformer: a tiny pruned-layout file in the release's names (float32 patch projections, heads and table; audio_patch_proj
and final_layer.audio_out), its GGUF Q8_0 copy (the published files are GGUF), a tiny 50-layer Qwen3-VL export (the H3-Image
harness's) an ai-toolkit LoRA that also targets the audio projection, a Kijai-layout LoRA (lora_down / lora_up / alpha, norm .diff and
bias .diff_b offsets, the turbo distillation files' layout) and a lightx2v / diffusers-named LoRA (split q / k / v, [value;
gate] fc1). Chains: T2VA on Empty MiniMax H3 latent (22
frames, 4 steps, one pass) -> Split audio-video latent -> VAE decode of the video; LoRA 0 / 1; the GGUF file; FL2VA with a
first and a last keyframe (Frame guide nodes) and with the first only; both other LoRA layouts at strength 1; Ref2VA with a
picture, a 30 fps video with its (silent) sound and an audio clip, and with the picture alone.

Offline checks beyond check_family (CPU, no weights): `oracle()` compares the network with diffusers'
MiniMaxH3Transformer3DModel on the same tiny weights (full layout) in the T2VA and FL2VA layouts of diffusers'
build_packed_sequence (positions, tags, row timesteps), the adapter with -diffusers velocity, and the two sigma schedules
with MiniMaxH3Scheduler (shift 12 / 3, linspace(1, 0, steps + 1)); `oracle_ref2va()` (run by `oracle()`) the Ref2VA layout
(positions, tags, row timesteps against build_ref2va_packed_sequence / build_row_timesteps in Graft's row order), the network
and the adapter on a picture + audio + video-with-sound + picture request, the presentation (vendored Qwen3-VL tokenizer)
and the picture / video normalisation against MiniMaxH3Ref2VASetupStep.

    python -c "from graft_core_dev.families import h3; raise SystemExit(h3.oracle())"
"""

from __future__ import annotations

import json
from pathlib import Path

NAME = "h3"
PLUGIN = "python/plugins/graft-core-nodes"
MODEL_FOLDER = "h3"
# examples/h3-t2va.graft and h3-fl2va.graft need graft.media (audio decode, Save Video), which check_family's validate does not
# load: validate them with GRAFT_PLUGIN_DIRS = graft-core-nodes, graft-media, graft-std over the tiny model folder.
EXAMPLES = ["examples/h3-image-vae-roundtrip.graft"]
DRY = ("video", "video_blocks", "image", "audio", "model")
SIZE = 64
FRAMES = 22  # 17n+5, n = 1: 7 latent frames; 37 audio latents per channel
INPUT: dict[str, Path] = {}

ENC = {"widths": (32, 32, 32, 32, 32, 64), "layers": 1, "out_channels": 48}
DEC_VIDEO = {"latent": 24, "dim": 128, "layers": 2, "inner": 512, "patch": 16, "patch_t": 4, "axes": 3, "rope_ratio": 0.75, "registers": 4,
             "mask_token": True}
DEC_IMAGE = {**DEC_VIDEO, "patch_t": 1, "axes": 2, "rope_ratio": 0.5}
AUDIO = {"encoder_dim": 4, "latent_dim": 256, "latent_channels": 32, "decoder_dim": 256, "decoder_kernels": (9, 9, 4, 4, 4, 4, 4)}

_AV = {"split.video": (1, 24, 7, 4, 4), "split.audio": (1, 64, 37), "decode.image": (FRAMES, SIZE, SIZE, 3)}
SHAPES = {"image": {"enc.latent": (1, 24, 4, 4), "dec.image": (1, SIZE, SIZE, 3)},
          "video": {"enc.latent": (1, 24, 1, 4, 4)}, "video_blocks": {"enc.latent": (1, 24, 1, 4, 4)},
          **{name: _AV for name in ("t2va", "lora0", "lora1", "gguf", "fl2va", "fl2va_first", "lora_kijai", "lora_lightx2v", "ref2va",
                                    "ref2va_image", "ref2va_guides")},
          **{name: {**_AV, "split2.video": (1, 24, 7, 6, 6), "split2.audio": (1, 64, 37), "decode2.image": (FRAMES, 96, 96, 3)}
             for name in ("relay", "relay_dense", "relay_wide")}}
EQUAL = [("video", "enc.latent", "video_blocks", "enc.latent"), ("t2va", "split.video", "lora0", "split.video"),
         ("t2va", "split.audio", "lora0", "split.audio"), ("relay_dense", "split2.video", "relay_wide", "split2.video"),
         ("relay", "split2.audio", "relay_dense", "split2.audio"), ("relay", "split2.audio", "relay", "split.audio")]
DIFFERENT = [("t2va", "split.video", "lora1", "split.video"), ("t2va", "split.audio", "lora1", "split.audio"),
             ("t2va", "split.video", "gguf", "split.video"), ("t2va", "split.video", "fl2va", "split.video"),
             ("fl2va", "split.video", "fl2va_first", "split.video"), ("t2va", "split.video", "lora_kijai", "split.video"),
             ("t2va", "split.audio", "lora_kijai", "split.audio"), ("t2va", "split.video", "lora_lightx2v", "split.video"),
             ("t2va", "split.audio", "lora_lightx2v", "split.audio"), ("t2va", "split.video", "ref2va_image", "split.video"),
             ("ref2va_image", "split.video", "ref2va", "split.video"), ("ref2va_image", "split.audio", "ref2va", "split.audio"),
             ("ref2va_image", "split.video", "ref2va_guides", "split.video"), ("relay", "split2.video", "relay_dense", "split2.video")]
# The transformer: widths of 256, 128-wide heads, a 96-wide video row and a 32-wide audio row, one output head.
TINY = dict(layers=2, hidden=256, heads=2, head_dim=128, mlp_hidden=256, refiner_layers=2, patch_dim=96, text_dim=64, out_heads=1,
            rope_freq_dim=16, audio_dim=32)
# The scan with the plugin's rules (GRAFT_SCAN_BIN) claims every file by its family rule.
SPARSE = {"video": {"kind": "vae", "arch": "h3"}, "image": {"kind": "vae", "arch": "h3_image"}, "audio": {"kind": "vae", "arch": "h3"},
          "model": {"kind": "diffusion_model", "arch": "h3"}, "gguf": {"kind": "diffusion_model", "arch": "h3"},
          "lora_kijai": {"kind": "lora", "arch": "h3"}}


def jitter(module, seed: int):
    """Default init plus random norms, layer scales and register tokens (zeros or ones would hide whole paths)."""
    import torch

    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in module.named_parameters():
            leaf = name.rsplit(".", 1)[-1]
            if leaf in ("scale1", "scale2", "register_tokens", "mask_token", "q_bias", "v_bias"):
                p.copy_(torch.randn(p.shape, generator=gen) * 0.5)
            elif p.ndim == 1 and ("norm" in name or leaf in ("alpha", "beta")):
                base = 0.0 if leaf in ("bias", "beta") or (leaf == "alpha" and "act" in name) else 1.0
                p.copy_(base + torch.randn(p.shape, generator=gen) * 0.1)
            elif leaf == "alpha":  # Snake alpha [1, C, 1]
                p.copy_(1.0 + torch.rand(p.shape, generator=gen))
    return module


def _ordered() -> None:
    """Import the plugin's node modules the way the worker does (manifest.collect, glob order) before importing a family
    module directly: declarations (arch choices, model rules) are recorded in first-import order, and the node host
    compares their hash with the manifest's."""
    from graft import manifest

    manifest.collect(Path(__file__).resolve().parents[3])


def modules(seed: int):
    import torch

    _ordered()
    from graft_core.families.h3 import audio_vae, video_vae
    from graft_core.families.h3_image import vae as image_vae

    torch.manual_seed(seed)
    return (jitter(video_vae.H3VideoVAE(ENC, DEC_VIDEO), seed), jitter(image_vae.H3ImageVAE(ENC, DEC_IMAGE), seed + 1),
            jitter(audio_vae.H3AudioVAE(AUDIO), seed + 2))


def write(root: Path, seed: int, repo: Path) -> dict[str, Path]:
    import numpy as np
    import torch
    from PIL import Image

    _ordered()
    from graft_core.families.h3 import audio_vae, video_vae
    from graft_core_dev.tiny import writers

    video, image, audio = modules(seed)
    vstate = video.state_dict()
    stats = {"latents_mean": list(video_vae.LATENTS_MEAN), "latents_std": list(video_vae.LATENTS_STD)}
    astats = {"latents_mean": list(audio_vae.LATENTS_MEAN), "latents_std": list(audio_vae.LATENTS_STD), "sample_rate": 32000}
    blocks = {("decoder.blocks." + k[len("decoder.transformer_blocks."):] if k.startswith("decoder.transformer_blocks.") else k): v
              for k, v in vstate.items() if k != "decoder.mask_token"}
    files = {
        "video": writers.write_safetensors(root / "tiny_h3_video_vae_fp16.safetensors", vstate, dtype=torch.float16,
                                           metadata={video_vae.META_KEY: json.dumps(stats)}),
        "video_blocks": writers.write_safetensors(root / "tiny_h3_video_vae_24l_fp16.safetensors", blocks, dtype=torch.float16,
                                                  metadata={video_vae.META_KEY: json.dumps(stats)}),
        "image": writers.write_safetensors(root / "tiny_h3_image_vae_fp16.safetensors",
                                           {k: v for k, v in image.state_dict().items() if not k.startswith("latents_")}, dtype=torch.float16),
        "audio": writers.write_safetensors(root / "tiny_h3_audio_vae_fp32.safetensors", audio.state_dict(), dtype=torch.float32,
                                           metadata={audio_vae.META_KEY: json.dumps(astats)}),
    }
    gen = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:SIZE, 0:SIZE]
    pic = np.stack([xx * 4, yy * 4, (xx + yy) * 2], -1) + gen.integers(0, 32, (SIZE, SIZE, 3))
    INPUT["picture"] = root.parent / "input" / "picture.png"
    INPUT["picture"].parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.clip(pic, 0, 255).astype(np.uint8)).save(INPUT["picture"])
    INPUT["picture2"] = root.parent / "input" / "picture2.png"
    Image.fromarray(gen.integers(0, 255, (48, 80, 3)).astype(np.uint8)).save(INPUT["picture2"])
    INPUT["clip"] = root.parent / "input" / "clip.png"  # 30 frames (an animated PNG), played at 30 fps as a reference video
    clip = [Image.fromarray(np.clip(np.roll(pic, 2 * i, axis=1)[:48], 0, 255).astype(np.uint8)) for i in range(30)]
    clip[0].save(INPUT["clip"], save_all=True, append_images=clip[1:], duration=33, loop=0)
    files.update(write_transformer(root, seed))
    return files


def tiny_config(pruned: bool = True):
    from graft_core.families.minimax_dit.network import NetConfig

    return NetConfig(**TINY, pruned=pruned, time_width=8 if pruned else 32, time_hidden=64)


def tiny_weights(seed: int, pruned: bool = True) -> dict:
    """Release-named weights of the tiny video-with-sound transformer, in the release's dtypes."""
    import torch

    from graft_core.families.minimax_dit.network import MiniMaxDiT

    torch.manual_seed(seed + (0 if pruned else 11))
    out = {}
    for key, value in MiniMaxDiT(tiny_config(pruned)).state_dict().items():
        if key.endswith("norm.weight"):
            out[key] = 1.0 + torch.randn_like(value) * 0.1
        elif key == "adaln_t_table":
            grid = torch.linspace(0, 1, value.shape[0])[:, None]
            out[key] = torch.cos(grid * torch.arange(1, value.shape[1] + 1)[None] * 3.0) * 0.5
        elif key == "rope.inv_freq":
            out[key] = value.clone()
        elif key.endswith(".bias"):
            out[key] = torch.randn_like(value) * 0.02
        else:
            out[key] = torch.randn_like(value) * (0.6 / max(1, value.shape[-1]) ** 0.5)
            if key.endswith("attn.out_proj.weight"):  # keeps bf16 kernel-order noise under the attention check's tolerance
                out[key] *= 0.25
    for key in list(out):
        keep = key.startswith(("video_patch_proj.", "audio_patch_proj.", "final_layer.video_out.", "final_layer.audio_out.", "time_embedder.",
                               "adaln_t_table", "rope."))
        out[key] = out[key].float() if keep else out[key].to(torch.bfloat16)
    return out


def write_transformer(root: Path, seed: int) -> dict[str, Path]:
    import torch

    from graft_core_dev.families import h3_image as image_harness
    from graft_core_dev.tiny import writers

    weights = tiny_weights(seed)
    files = {"model": writers.write_safetensors(root / "tiny_minimax_h3_fl2va.safetensors", weights),
             "gguf": writers.write_gguf_q8_0(root / "tiny_minimax_h3_fl2va-Q8_0.gguf", weights, arch="minimax_h3"),
             "text": image_harness.tiny_text_files(root, seed)}
    gen = torch.Generator().manual_seed(seed + 1)
    targets = {"blocks.0.attn.qkv_proj": (3 * 256, 256), "blocks.1.mlp.fc1": (512, 256), "audio_patch_proj": (256, 32),
               "final_layer.audio_out": (32, 256), "final_layer.video_out": (96, 256)}
    aitk = {}
    for module, (out_dim, in_dim) in targets.items():
        aitk[f"diffusion_model.{module}.lora_A.weight"] = torch.randn(4, in_dim, generator=gen) * 0.1
        aitk[f"diffusion_model.{module}.lora_B.weight"] = torch.randn(out_dim, 4, generator=gen) * 0.1
    files["lora"] = writers.write_safetensors(root / "tiny_h3_lora_aitk.safetensors", aitk, dtype=torch.bfloat16)
    # Kijai / ComfyUI distillation layout (the pdmd / DMAD / taomate turbo LoRAs): lora_down / lora_up + alpha under
    # diffusion_model., full-weight offsets (.diff) of norms and bias offsets (.diff_b)
    kijai = {}
    for module, (out_dim, in_dim) in targets.items():
        kijai[f"diffusion_model.{module}.lora_down.weight"] = torch.randn(4, in_dim, generator=gen) * 0.1
        kijai[f"diffusion_model.{module}.lora_up.weight"] = torch.randn(out_dim, 4, generator=gen) * 0.1
        kijai[f"diffusion_model.{module}.alpha"] = torch.tensor(2.0)
    for name, size in (("blocks.0.norm1", 256), ("blocks.1.attn.q_norm", 128), ("final_layer.norm", 256)):
        kijai[f"diffusion_model.{name}.diff"] = torch.randn(size, generator=gen) * 0.05
    for name, size in (("video_patch_proj", 256), ("final_layer.video_out", 96)):
        kijai[f"diffusion_model.{name}.diff_b"] = torch.randn(size, generator=gen) * 0.05
    files["lora_kijai"] = writers.write_safetensors(root / "tiny_h3_lora_kijai.safetensors", kijai, dtype=torch.bfloat16)
    # lightx2v / diffusers layout: diffusers module names, split q / k / v onto the fused qkv rows, [value; gate] fc1
    lx = {}
    for name, (out_dim, in_dim) in {"transformer_blocks.0.attn.to_q": (256, 256), "transformer_blocks.0.attn.to_k": (256, 256),
                                    "transformer_blocks.0.attn.to_v": (256, 256), "transformer_blocks.1.ff.net.0.proj": (512, 256),
                                    "audio_proj_in": (256, 32), "proj_out": (96, 256)}.items():
        lx[f"{name}.lora_A.weight"] = torch.randn(4, in_dim, generator=gen) * 0.1
        lx[f"{name}.lora_B.weight"] = torch.randn(out_dim, 4, generator=gen) * 0.04  # small: bf16 kernel-order noise stays in tolerance
    files["lora_lightx2v"] = writers.write_safetensors(root / "tiny_h3_lora_lightx2v.safetensors", lx, dtype=torch.bfloat16)
    return files


def _file(path: Path) -> dict:
    return {"path": str(path), "name": path.name, "kind": "vae", "arch": "h3"}


def chains(files: dict[str, Path]) -> dict[str, list[dict]]:
    pic = {"id": "pic", "node": "LoadImage", "inputs": {"file": {"path": str(INPUT["picture"])}}}

    def load(role, arch="h3"):
        return {"id": "vae", "node": "LoadVAE", "inputs": {"vae": {**_file(files[role]), "arch": arch}, "dtype": "fp32"}}

    enc = {"id": "enc", "node": "VAEEncode", "inputs": {"vae": {"$from": "vae.vae"}, "image": {"$from": "pic.image"}, "tiled": False}}
    dec = {"id": "dec", "node": "VAEDecode", "inputs": {"vae": {"$from": "vae.vae"}, "latent": {"$from": "enc.latent"}, "tiled": False}}
    return {
        "image": [pic, load("image", "h3_image"), enc, dec],
        "video": [pic, load("video"), enc],
        "video_blocks": [pic, load("video_blocks"), enc],
        "audio": [load("audio")],
        **av_chains(files),
    }


def av_chains(files: dict[str, Path]) -> dict[str, list[dict]]:
    def f(role: str, kind: str, arch: str = "h3") -> dict:
        return {"path": str(files[role]), "name": files[role].name, "kind": kind, "arch": arch}

    def load(role: str = "model") -> list[dict]:
        return [{"id": "load", "node": "LoadMiniMaxH3Model", "inputs": {"file": f(role, "diffusion_model"), "weight_dtype": "auto", "memory_mode": "auto"}},
                {"id": "te", "node": "LoadTextEncoder", "inputs": {"file": f("text", "text_encoder", "-"), "family": "h3", "weight_dtype": "auto",
                                                                   "device": "cpu", "vision": "auto"}},
                {"id": "vae", "node": "LoadVAE", "inputs": {"vae": f("video", "vae"), "dtype": "fp32"}},
                {"id": "latent", "node": "EmptyMiniMaxH3Latent", "inputs": {"width": SIZE, "height": SIZE, "frames": FRAMES, "batch": 1}}]

    t2va = {"id": "cond", "node": "TextEncodeMiniMaxH3", "inputs": {"clip": {"$from": "te.clip"}, "text": "a red fox in snow, wind and footsteps"}}

    def rest(model: str = "load.model", cond: str = "cond.conditioning") -> list[dict]:
        return [{"id": "sample", "node": "Sampler", "inputs": {"model": {"$from": model}, "positive": {"$from": cond}, "latent": {"$from": "latent.latent"},
                                                              "seed": 7, "steps": 4, "cfg": 1.0, "sampler": "euler", "scheduler": "simple", "denoise": 1.0}},
                {"id": "split", "node": "SplitAVLatent", "inputs": {"latent": {"$from": "sample.latent"}}},
                {"id": "decode", "node": "VAEDecode", "inputs": {"vae": {"$from": "vae.vae"}, "latent": {"$from": "split.video"}, "tiled": False,
                                                                "tile_size": 512, "overlap": 64}}]

    def lora(strength: float, role: str = "lora") -> dict:
        return {"id": "lora", "node": "LoadLoRA", "inputs": {"model": {"$from": "load.model"}, "lora": f(role, "lora"), "strength_model": strength,
                                                             "strength_clip": 0.0}}

    def refs(full: bool) -> list[dict]:
        steps = [{"id": "avae", "node": "LoadVAE", "inputs": {"vae": f("audio", "vae"), "dtype": "fp32"}},
                 {"id": "pic", "node": "LoadImage", "inputs": {"file": {"path": str(INPUT["picture"])}}},
                 {"id": "r1", "node": "MiniMaxH3Reference", "inputs": {"image": {"$from": "pic.image"}, "video_sound": True}}]
        last = "r1"
        if full:
            steps += [{"id": "frames", "node": "LoadImage", "inputs": {"file": {"path": str(INPUT["clip"])}}},
                      {"id": "silent", "node": "VideoFromFrames", "inputs": {"images": {"$from": "frames.image"}, "fps": 30.0}},
                      {"id": "vf", "node": "VideoFrames", "inputs": {"video": {"$from": "silent.video"}}},
                      {"id": "clip", "node": "VideoFromFrames", "inputs": {"images": {"$from": "frames.image"}, "fps": 30.0, "audio": {"$from": "vf.audio"}}},
                      {"id": "r2", "node": "MiniMaxH3Reference", "inputs": {"references": {"$from": "r1.references"}, "video": {"$from": "clip.video"},
                                                                            "video_sound": True}},
                      {"id": "r3", "node": "MiniMaxH3Reference", "inputs": {"references": {"$from": "r2.references"}, "audio": {"$from": "vf.audio"},
                                                                            "video_sound": True}}]
            last = "r3"
        steps.append({"id": "cond", "node": "TextEncodeMiniMaxH3References",
                      "inputs": {"clip": {"$from": "te.clip"}, "vae": {"$from": "vae.vae"}, "audio_vae": {"$from": "avae.vae"},
                                 "latent": {"$from": "latent.latent"}, "references": {"$from": f"{last}.references"},
                                 "text": "Picture 1 walks through the room of Video 1, speaking with the voice of Audio 1"}})
        return steps

    def keyframes(both: bool) -> list[dict]:
        steps = [{"id": "pic", "node": "LoadImage", "inputs": {"file": {"path": str(INPUT["picture"])}}},
                 {"id": "g1", "node": "FrameGuide", "inputs": {"image": {"$from": "pic.image"}, "frame_index": 0, "strength": 1.0, "role": "keyframe"}}]
        if both:
            steps += [{"id": "pic2", "node": "LoadImage", "inputs": {"file": {"path": str(INPUT["picture2"])}}},
                      {"id": "g2", "node": "FrameGuide", "inputs": {"guides": {"$from": "g1.guides"}, "image": {"$from": "pic2.image"}, "frame_index": -1,
                                                                    "strength": 1.0, "role": "keyframe"}}]
        steps.append({"id": "cond", "node": "TextEncodeMiniMaxH3Keyframes",
                      "inputs": {"clip": {"$from": "te.clip"}, "vae": {"$from": "vae.vae"}, "latent": {"$from": "latent.latent"},
                                 "guides": {"$from": "g2.guides" if both else "g1.guides"}, "text": "the fox from Picture 1 walks into Picture 2"}})
        return steps

    def guided() -> list[dict]:
        """Ref2VA with a picture and keyframe guides at the first and the last frame (H3 Image to Splat's guided orbits)."""
        steps = refs(False)
        cond = steps[-1]
        return [*steps[:-1],
                {"id": "pic2", "node": "LoadImage", "inputs": {"file": {"path": str(INPUT["picture2"])}}},
                {"id": "g1", "node": "FrameGuide", "inputs": {"image": {"$from": "pic2.image"}, "frame_index": 0, "strength": 1.0, "role": "keyframe"}},
                {"id": "g2", "node": "FrameGuide", "inputs": {"guides": {"$from": "g1.guides"}, "image": {"$from": "pic2.image"}, "frame_index": -1,
                                                              "strength": 1.0, "role": "keyframe"}},
                {**cond, "inputs": {**cond["inputs"], "guides": {"$from": "g2.guides"}}}]

    def relay(window: int) -> list[dict]:
        """The T2VA take redrawn at 96 x 96 (relay hires: Lanczos, two steps from 0.6), in temporal windows of `window`."""
        return [{"id": "relay", "node": "MiniMaxH3RelayHires", "inputs": {"model": {"$from": "load.model"}, "positive": {"$from": "cond.conditioning"},
                                                                         "latent": {"$from": "sample.latent"}, "images": {"$from": "decode.image"},
                                                                         "vae": {"$from": "vae.vae"}, "width": 96, "height": 96, "sigma_start": 0.6,
                                                                         "steps": 2, "window": window, "anchor_stride": 3, "seed": 5, "tiled": False}},
                {"id": "split2", "node": "SplitAVLatent", "inputs": {"latent": {"$from": "relay.latent"}}},
                {"id": "decode2", "node": "VAEDecode", "inputs": {"vae": {"$from": "vae.vae"}, "latent": {"$from": "split2.video"}, "tiled": False,
                                                                  "tile_size": 512, "overlap": 64}}]

    return {
        "t2va": [*load(), t2va, *rest()],
        "lora0": [*load(), t2va, lora(0.0), *rest("lora.model")],
        "lora1": [*load(), t2va, lora(1.0), *rest("lora.model")],
        "gguf": [*load("gguf"), t2va, *rest()],
        "fl2va": [*load(), *keyframes(True), *rest()],
        "fl2va_first": [*load(), *keyframes(False), *rest()],
        "lora_kijai": [*load(), t2va, lora(1.0, "lora_kijai"), *rest("lora.model")],
        "lora_lightx2v": [*load(), t2va, lora(1.0, "lora_lightx2v"), *rest("lora.model")],
        "ref2va": [*load(), *refs(True), *rest()],
        "ref2va_image": [*load(), *refs(False), *rest()],
        "ref2va_guides": [*load(), *guided(), *rest()],
        "relay": [*load(), t2va, *rest(), *relay(2)],
        "relay_dense": [*load(), t2va, *rest(), *relay(0)],
        "relay_wide": [*load(), t2va, *rest(), *relay(8)],
    }


QUANT = (".weight_scale", ".comfy_quant", ".input_scale")


def dry(header: dict):
    """The VAE the header describes, built on meta from its shapes. Quantised files: the key layout is checked against the
    network with the scale tensors set aside; their storage format is the quantised-weights loader's to read."""
    _ordered()
    from graft_core.families.h3 import audio_vae, video_vae
    from graft_core.families.h3_image import vae as image_vae
    from graft_core_dev.tiny.dry import Info, dry_load

    if any(k.endswith("audio_patch_proj.weight") for k in header):
        from graft_core_dev.families import h3_image as image_harness

        return image_harness.dry(header)
    quant = sorted({k.rsplit(".", 1)[0] for k in header if k.endswith(QUANT)})
    plain = {k: (Info("F16", tuple(v.shape)) if getattr(v, "dtype", "") in ("I8", "U8") else v) for k, v in header.items()
             if not k.endswith(QUANT)}
    shapes = {k: tuple(v.shape) for k, v in plain.items()}
    kind = video_vae.kind_of(shapes) or ("audio" if audio_vae.detect(shapes) else None)

    def build(s):
        if kind == "audio":
            return audio_vae.H3AudioVAE(audio_vae.config(s))
        enc, dec = video_vae.configs(s, axes=3 if kind == "video" else 2)
        return (video_vae.H3VideoVAE if kind == "video" else image_vae.H3ImageVAE)(enc, dec)

    def convert(s):
        s = video_vae.module_keys(s)
        if "latents_mean" not in s and kind == "image":  # the H3-Image file carries no statistics (the buffers are not read)
            s = {**s, "latents_mean": (24,), "latents_std": (24,)}
        return s

    if kind is None:
        from graft_core_dev.tiny.dry import DryReport

        return DryReport(error="not a MiniMax H3 VAE layout")
    report = dry_load(plain, build, convert)
    if quant:
        report.formats = {**report.formats, "fp16": report.formats.get("fp16", 0) - len(quant), "int8 (comfy_quant)": len(quant)}
    return report


# -- offline oracle ---------------------------------------------------------------------------------------------------


def diffusers_names(weights: dict) -> dict:
    """The release names in diffusers' MiniMaxH3Transformer3DModel layout (convert_minimax_h3_transformer_checkpoint_to_diffusers,
    stacked qkv)."""
    import torch

    out = {}
    for key, value in weights.items():
        if key == "rope.inv_freq":
            continue
        new = key
        if new.startswith("blocks."):
            new = "transformer_blocks." + new[len("blocks."):]
        for a, b in (("token_refiner.blocks.", "token_refiner.refiner_blocks."), ("time_embedder.proj_in.", "time_embedder.linear_1."),
                     ("time_embedder.proj_out.", "time_embedder.linear_2."), ("video_patch_proj.", "proj_in."), ("audio_patch_proj.", "audio_proj_in."),
                     ("condition_proj.", "context_embedder."), ("final_layer.norm.", "norm_out.norm."),
                     ("final_layer.adaln_proj.linear.", "norm_out.linear."), ("final_layer.video_out.", "proj_out."),
                     ("final_layer.audio_out.", "audio_proj_out."), (".attn.q_norm.", ".attn.norm_q."), (".attn.k_norm.", ".attn.norm_k."),
                     (".attn.out_proj.", ".attn.to_out.0."), (".mlp.fc1.", ".ff.net.0.proj."), (".mlp.fc2.", ".ff.net.2.")):
            new = new.replace(a, b)
        if new.endswith(".attn.qkv_proj.weight"):
            for name, part in zip(("to_q", "to_k", "to_v"), value.chunk(3, dim=0)):
                out[new.replace("qkv_proj", name)] = part
            continue
        if new.endswith(".ff.net.0.proj.weight"):
            gate, val = value.chunk(2, dim=0)
            value = torch.cat([val, gate], dim=0)
        out[new] = value
    return out


def oracle(seed: int = 0) -> int:
    """The network and the adapter vs diffusers on tiny weights (full layout: diffusers has no pruned table) in the T2VA and
    FL2VA layouts, and the two sigma schedules vs MiniMaxH3Scheduler."""
    from types import SimpleNamespace

    import graft as g
    import torch
    from diffusers import MiniMaxH3Scheduler, MiniMaxH3Transformer3DModel
    from diffusers.modular_pipelines.minimax_h3.before_denoise import (MiniMaxH3PrepareLayoutStep, MiniMaxH3SetTimestepsStep,
                                                                       patchify_video_latents)

    from graft_core.conditioning import references
    from graft_core.families.h3 import adapter as A
    from graft_core.families.h3 import config as C
    from graft_core.families.minimax_dit.network import MiniMaxDiT
    from graft_core.sampling.model_sampling import FlowSchedule
    from graft_core.sampling.schedulers import make_sigmas
    from graft_core.sampling.state import PartState

    lines, problems = [], []
    t = TINY
    weights = tiny_weights(seed, pruned=False)
    ref = MiniMaxH3Transformer3DModel(num_attention_heads=t["heads"], attention_head_dim=t["head_dim"], hidden_size=t["hidden"], num_layers=t["layers"],
                                      num_refiner_layers=t["refiner_layers"], ffn_dim=t["mlp_hidden"], in_channels=24, audio_in_channels=32,
                                      text_dim=t["text_dim"], time_embed_hidden_dim=64, time_embed_dim=32, rope_freq_dim=t["rope_freq_dim"]).eval()
    ref.load_state_dict({k: v.float() for k, v in diffusers_names(weights).items()}, strict=True)
    ours = MiniMaxDiT(tiny_config(pruned=False)).eval()
    ours.load_state_dict({k: v.float() for k, v in weights.items()}, strict=True)
    ours.compute_dtype = torch.float32
    gen = torch.Generator().manual_seed(seed + 3)
    length, frames, h, w = 9, 7, 6, 8
    n_audio = 12
    text = torch.randn(1, length, t["text_dim"], generator=gen)
    video = torch.randn(1, 24, frames, h, w, generator=gen)
    audio = torch.randn(1, 64, n_audio, generator=gen)
    keys = [torch.randn(1, 24, 1, h, w, generator=gen), torch.randn(1, 24, 1, h, w, generator=gen)]
    tags = torch.tensor([1, 1, 0, 0, 0, 1, 1, 1, 1])
    for case, anchors in (("t2va", ()), ("fl2va", ("first", "last")), ("fl2va_last", ("last",))):
        text_tags = torch.ones(length, dtype=torch.long) if not anchors else tags
        pos_ref, tag_ref, v_idx, a_idx, t_idx, n_cond, _ = MiniMaxH3PrepareLayoutStep.build_packed_sequence(
            text_tags, frames, h, w, n_audio, (1, 2, 2), 2, 2, 0, anchors)
        pos = A.positions(length, frames, h, w, n_audio, anchors)
        same = torch.equal(pos, pos_ref)
        lines.append(f"{case}: positions == diffusers build_packed_sequence (float64, bit-identical): {same}")
        if not same:
            problems.append(f"{case}: positions differ by {float((pos - pos_ref).abs().max())}")
        tags_ours = torch.cat([text_tags, torch.zeros(n_cond, dtype=torch.long), torch.full((2 * n_audio,), 2), torch.zeros(frames * h * w // 4, dtype=torch.long)])
        if not torch.equal(tags_ours, tag_ref):
            problems.append(f"{case}: modality tags differ from diffusers")
        cond = [k for k, _a in zip(keys, anchors)]
        rows_ref = torch.cat([patchify_video_latents(k, (1, 2, 2)) for k in cond] + [patchify_video_latents(video, (1, 2, 2))])
        rows = torch.cat([A.patchify(k) for k in cond] + [A.patchify(video)], dim=1)
        if not torch.equal(rows[0], rows_ref):
            problems.append(f"{case}: video patchify differs from diffusers")
        a_rows_ref = torch.cat([audio[0, :32].T, audio[0, 32:].T])  # the decoder step's inverse: (2, 32, L) <- (2L, 32) rows
        if not torch.equal(A.audio_rows(audio)[0], a_rows_ref) or not torch.equal(A.audio_latent(A.audio_rows(audio)), audio):
            problems.append(f"{case}: audio row layout differs from the release's channel-major rows")
        for tv, ta in ((0.0, 0.0), (0.4, 0.7), (0.95, 0.5)):
            uniq_ref, index_ref = MiniMaxH3SetTimestepsStep.build_row_timesteps(v_idx, a_idx, n_cond, 0, length, tv, ta, max(tv, 0.999), 1.0)
            uniq, index = A.row_timesteps(length, n_cond, 2 * n_audio, frames * h * w // 4, tv, ta)
            if not (torch.equal(uniq, uniq_ref) and torch.equal(index, index_ref)):
                problems.append(f"{case} t {tv}/{ta}: row timesteps differ from diffusers")
            with torch.inference_mode():
                want_v, want_a = ref(rows, A.audio_rows(audio), text, uniq_ref, index_ref, tag_ref, pos_ref, v_idx, a_idx, t_idx, return_dict=False)
                got_v, got_a = ours(rows, text, uniq, index, tags_ours, pos, out_rows=frames * h * w // 4, audio=A.audio_rows(audio), condition_rows=n_cond)
            ev = float((got_v - want_v[:, n_cond:]).abs().max() / want_v.abs().max())
            ea = float((got_a - want_a).abs().max() / want_a.abs().max())
            lines.append(f"{case} t video {tv} audio {ta}: network == diffusers MiniMaxH3Transformer3DModel (fp32): video rel err {ev:.2g}, audio {ea:.2g}")
            if not (ev < 1e-5 and ea < 1e-5):
                problems.append(f"{case} t {tv}/{ta}: video rel err {ev:.3g}, audio {ea:.3g}")
        # the adapter (data-ward velocity negated; keyframes noised to 0.999 with the fixed seeded noise)
        extras = {A.TAGS_KEY: text_tags}
        cv = g.ConditioningValue(arch="h3", entries=[g.CondEntry(cross_attn=text, extras=extras)])
        for k, anchor in zip(cond, anchors):
            cv = references.add(cv, k, desc=f"keyframe {anchor}")
        adapter = A.H3Adapter(ours, torch.device("cpu"), {"compute_dtype": "fp32"})
        sv, sa = 0.6, 0.3
        with torch.inference_mode():
            got = adapter(PartState({"video": video, "audio": audio}), PartState({"video": torch.tensor(sv), "audio": torch.tensor(sa)}), cv.entries)
            noised = [0.999 * k + (1.0 - torch.tensor(0.999)) * A.keyframe_noise(k, i) for i, k in enumerate(cond)]
            rows_n = torch.cat([patchify_video_latents(k, (1, 2, 2)) for k in noised] + [patchify_video_latents(video, (1, 2, 2))])[None]
            uniq_ref, index_ref = MiniMaxH3SetTimestepsStep.build_row_timesteps(v_idx, a_idx, n_cond, 0, length, 1 - sv, 1 - sa, max(1 - sv, 0.999), 1.0)
            want_v, want_a = ref(rows_n, A.audio_rows(audio), text, uniq_ref, index_ref, tag_ref, pos_ref, v_idx, a_idx, t_idx, return_dict=False)
        want_v = -A.unpatchify(want_v[:, n_cond:], frames, h, w)
        want_a = -A.audio_latent(want_a)
        ev = float((got["video"] - want_v).abs().max() / want_v.abs().max())
        ea = float((got["audio"] - want_a).abs().max() / want_a.abs().max())
        lines.append(f"{case}: adapter == -diffusers velocity at sigma video {sv} / audio {sa}: rel err video {ev:.2g}, audio {ea:.2g}")
        if not (ev < 1e-5 and ea < 1e-5):
            problems.append(f"{case}: adapter rel err video {ev:.3g}, audio {ea:.3g}")
    # the two schedules: Graft's simple scheduler on the sigma shift == MiniMaxH3Scheduler over linspace(1, 0, steps + 1)
    for steps in (4, 8, 20):
        for shift in (C.VIDEO_SHIFT, C.AUDIO_SHIFT):
            sched = MiniMaxH3Scheduler(shift=shift)
            sched.set_timesteps(steps + 1)
            ours_s = make_sigmas(FlowSchedule(None, shift=shift), "simple", steps)
            err = float((ours_s - sched.sigmas).abs().max())
            ok = len(ours_s) == len(sched.sigmas) and err < 1e-6
            lines.append(f"{steps} steps, shift {shift}: sigmas == MiniMaxH3Scheduler(num_inference_steps={steps + 1}) (max diff {err:.2g}): {ok}")
            if not ok:
                problems.append(f"{steps} steps shift {shift}: schedule differs by {err:.3g}")
    # one Euler step of Graft's flow convention (x0 = x - sigma * pred, pred = -v) == the scheduler's blend
    sched = MiniMaxH3Scheduler(shift=C.VIDEO_SHIFT)
    sched.set_timesteps(9)
    x, v = torch.randn(1, 96, 5, generator=gen), torch.randn(1, 96, 5, generator=gen)
    want = sched.step(v, sched.timesteps[2], x, return_dict=False)[0]
    s, sn = sched.sigmas[2], sched.sigmas[3]
    x0 = x - s * (-v)
    got = x + (sn - s) * (x - x0) / s
    err = float((got - want).abs().max())
    lines.append(f"euler step (Graft flow convention, negated velocity) == MiniMaxH3Scheduler.step: max diff {err:.2g}")
    if not err < 1e-5:
        problems.append(f"euler step differs by {err:.3g}")
    _ = SimpleNamespace
    ref_lines, ref_problems = oracle_ref2va(seed)
    lines += ref_lines
    problems += ref_problems
    print("\n".join(lines + [f"PROBLEM {p}" for p in problems]))
    print("h3 oracle:", "OK" if not problems else f"{len(problems)} problems")
    return 1 if problems else 0


def oracle_ref2va(seed: int = 0) -> tuple[list[str], list[str]]:
    """Ref2VA against diffusers (module docstring)."""
    from types import SimpleNamespace

    import graft as g
    import numpy as np
    import torch
    from diffusers import MiniMaxH3Transformer3DModel
    from diffusers.modular_pipelines.minimax_h3.before_denoise import (MiniMaxH3Ref2VAPrepareLayoutStep, MiniMaxH3SetTimestepsStep,
                                                                       patchify_video_latents)
    from diffusers.modular_pipelines.minimax_h3.before_encoder import MiniMaxH3Ref2VASetupStep
    from diffusers.modular_pipelines.minimax_h3.encoders import MiniMaxH3Ref2VATextEncoderStep
    from PIL import Image

    from graft_core.conditioning import references
    from graft_core.families.h3 import adapter as A
    from graft_core.families.h3 import ref2va as R
    from graft_core.families.minimax_dit.network import MiniMaxDiT
    from graft_core.sampling.state import PartState
    from graft_core.text.vision.processing import processor

    lines, problems = [], []
    t = TINY
    weights = tiny_weights(seed, pruned=False)
    ref = MiniMaxH3Transformer3DModel(num_attention_heads=t["heads"], attention_head_dim=t["head_dim"], hidden_size=t["hidden"], num_layers=t["layers"],
                                      num_refiner_layers=t["refiner_layers"], ffn_dim=t["mlp_hidden"], in_channels=24, audio_in_channels=32,
                                      text_dim=t["text_dim"], time_embed_hidden_dim=64, time_embed_dim=32, rope_freq_dim=t["rope_freq_dim"]).eval()
    ref.load_state_dict({k: v.float() for k, v in diffusers_names(weights).items()}, strict=True)
    ours = MiniMaxDiT(tiny_config(pruned=False)).eval()
    ours.load_state_dict({k: v.float() for k, v in weights.items()}, strict=True)
    ours.compute_dtype = torch.float32
    gen = torch.Generator().manual_seed(seed + 5)
    length, frames, h, w, n_audio = 11, 7, 6, 8, 12
    text = torch.randn(1, length, t["text_dim"], generator=gen)
    video = torch.randn(1, 24, frames, h, w, generator=gen)
    audio = torch.randn(1, 64, n_audio, generator=gen)
    text_tags = torch.tensor([1, 1, 0, 0, 0, 1, 0, 0, 1, 1, 1])
    # picture (4x6), audio clip (5 latents), video (7 frames, 4x8) with its sound (9 latents), picture (6x4); then a
    # video whose sound is longer than its frames' span (2 frames, 30 latents)
    cases = {
        "mixed": [("image", (1, 4, 6), 0), ("audio", None, 5), ("video", (7, 4, 8), 9), ("image", (1, 6, 4), 0)],
        "long_sound": [("video", (2, 4, 4), 30), ("image", (1, 4, 4), 0)],
        "video_silent": [("video", (3, 6, 8), 0)],
    }
    for case, spec in cases.items():
        refs_ns, cond_lat, audio_lat, descs, lats = [], [], [], [], []
        for kind, geom, n in spec:
            refs_ns.append(SimpleNamespace(kind=kind, has_audio=n > 0))
            if n:
                snd = torch.randn(1, 64, n, generator=gen)
                audio_lat.append(A.audio_rows(snd)[0])
                descs.append(R.REF_AUDIO if kind == "audio" else R.REF_SOUND)
                lats.append(snd)
            if geom is not None:
                lat = torch.randn(1, 24, *geom, generator=gen)
                cond_lat.append(lat)
                descs.append(R.REF_IMAGE if kind == "image" else R.REF_VIDEO)
                lats.append(lat)
        pos_ref, tag_ref, v_idx, a_idx, t_idx, n_rv, n_ra = MiniMaxH3Ref2VAPrepareLayoutStep.build_ref2va_packed_sequence(
            text_tags, refs_ns, cond_lat, audio_lat, frames, h, w, n_audio, (1, 2, 2), 2, 2, 0)
        perm = torch.cat([t_idx, v_idx[:n_rv], a_idx[:n_ra], a_idx[n_ra:], v_idx[n_rv:]])
        blocks = R.blocks_of(descs, lats)
        pos, n_cond, n_snd = R.positions(length, blocks, frames, h, w, n_audio)
        same = torch.equal(pos, pos_ref[perm]) and (n_cond, n_snd) == (n_rv, n_ra)
        lines.append(f"ref2va {case}: positions == diffusers build_ref2va_packed_sequence in Graft's row order (float64, bit-identical): {same}")
        if not same:
            problems.append(f"ref2va {case}: positions differ (max {float((pos - pos_ref[perm]).abs().max()) if pos.shape == pos_ref.shape else 'shape'})")
        n_target = frames * h * w // 4
        tags_ours = torch.cat([text_tags, torch.zeros(n_cond, dtype=torch.long), torch.full((n_snd + 2 * n_audio,), 2),
                               torch.zeros(n_target, dtype=torch.long)])
        if not torch.equal(tags_ours, tag_ref[perm]):
            problems.append(f"ref2va {case}: modality tags differ from diffusers")
        rows_ref = torch.cat([patchify_video_latents(c, (1, 2, 2)) for c in cond_lat] + [patchify_video_latents(video, (1, 2, 2))])
        snd_ref = torch.cat(audio_lat + [A.audio_rows(audio)[0]]) if audio_lat else A.audio_rows(audio)[0]
        for tv, ta in ((0.3, 0.6), (0.9995, 0.2)):
            uniq_ref, index_ref = MiniMaxH3SetTimestepsStep.build_row_timesteps(v_idx, a_idx, n_rv, n_ra, length, tv, ta, max(tv, 0.999), 1.0)
            uniq, index = R.row_timesteps(length, n_cond, n_snd, 2 * n_audio, n_target, tv, ta)
            if not (torch.equal(uniq, uniq_ref) and torch.equal(index, index_ref[perm])):
                problems.append(f"ref2va {case} t {tv}/{ta}: row timesteps differ from diffusers")
            with torch.inference_mode():
                want_v, want_a = ref(rows_ref[None], snd_ref[None], text, uniq_ref, index_ref, tag_ref, pos_ref, v_idx, a_idx, t_idx, return_dict=False)
                got_v, got_a = ours(rows_ref[None], text, uniq, index, tags_ours, pos, out_rows=n_target, audio=snd_ref[None], condition_rows=n_cond)
            ev = float((got_v - want_v[:, n_rv:]).abs().max() / want_v.abs().max())
            ea = float((got_a[:, n_ra:] - want_a[:, n_ra:]).abs().max() / want_a.abs().max())
            lines.append(f"ref2va {case} t video {tv} audio {ta}: network == diffusers (fp32, other row order): video rel err {ev:.2g}, audio {ea:.2g}")
            if not (ev < 1e-5 and ea < 1e-5):
                problems.append(f"ref2va {case} t {tv}/{ta}: video rel err {ev:.3g}, audio {ea:.3g}")
        # the adapter: references from the conditioning, visual ones noised to 0.999 with the fixed noise of their position
        cv = g.ConditioningValue(arch="h3", entries=[g.CondEntry(cross_attn=text, extras={A.TAGS_KEY: text_tags})])
        for desc, lat in zip(descs, lats):
            cv = references.add(cv, lat, desc=desc)
        adapter = A.H3Adapter(ours, torch.device("cpu"), {"compute_dtype": "fp32", "variant": "ref2va"})
        sv, sa = 0.55, 0.35
        noised = []
        for i, (desc, lat) in enumerate(zip(descs, lats)):
            if desc in (R.REF_IMAGE, R.REF_VIDEO):
                noised.append(0.999 * lat + (1.0 - torch.tensor(0.999)) * A.keyframe_noise(lat, i))
        rows_n = torch.cat([patchify_video_latents(c, (1, 2, 2)) for c in noised] + [patchify_video_latents(video, (1, 2, 2))])
        uniq_ref, index_ref = MiniMaxH3SetTimestepsStep.build_row_timesteps(v_idx, a_idx, n_rv, n_ra, length, 1 - sv, 1 - sa, max(1 - sv, 0.999), 1.0)
        with torch.inference_mode():
            got = adapter(PartState({"video": video, "audio": audio}), PartState({"video": torch.tensor(sv), "audio": torch.tensor(sa)}), cv.entries)
            want_v, want_a = ref(rows_n[None], snd_ref[None], text, uniq_ref, index_ref, tag_ref, pos_ref, v_idx, a_idx, t_idx, return_dict=False)
        want_v = -A.unpatchify(want_v[:, n_rv:], frames, h, w)
        want_a = -A.audio_latent(want_a[:, n_ra:])
        ev = float((got["video"] - want_v).abs().max() / want_v.abs().max())
        ea = float((got["audio"] - want_a).abs().max() / want_a.abs().max())
        lines.append(f"ref2va {case}: adapter == -diffusers velocity at sigma video {sv} / audio {sa}: rel err video {ev:.2g}, audio {ea:.2g}")
        if not (ev < 1e-5 and ea < 1e-5 and got["audio"].shape == audio.shape):
            problems.append(f"ref2va {case}: adapter rel err video {ev:.3g}, audio {ea:.3g}, audio shape {tuple(got['audio'].shape)}")
    # the presentation with the vendored Qwen3-VL tokenizer
    tok = processor("qwen3_vl").tokenizer
    refs_ns = [SimpleNamespace(kind="image", has_audio=False), SimpleNamespace(kind="video", has_audio=True),
               SimpleNamespace(kind="audio", has_audio=True), SimpleNamespace(kind="image", has_audio=False),
               SimpleNamespace(kind="video", has_audio=False)]
    args = ([5, 3], [4, 2], [[0.2, 1.2, 2.2], [0.2]])
    want = MiniMaxH3Ref2VATextEncoderStep._build_presentation(tok, "Picture 1 talks in Video 1's room.", refs_ns, *args)
    got = R.presentation(tok, "Picture 1 talks in Video 1's room.", refs_ns, *args)
    same = list(want[0]) == list(got[0]) and list(want[1]) == list(got[1])
    lines.append(f"ref2va presentation == diffusers _build_presentation ({len(got[0])} tokens, labels per kind, timestamps): {same}")
    if not same:
        problems.append("ref2va presentation differs from diffusers")
    # normalisation: a picture and a 30 fps video against MiniMaxH3Ref2VASetupStep
    rng = np.random.default_rng(seed)
    pic = rng.integers(0, 255, (300, 500, 3)).astype(np.uint8)
    setup = MiniMaxH3Ref2VASetupStep()
    from diffusers.image_processor import VaeImageProcessor

    proc = VaeImageProcessor(vae_scale_factor=16)
    wd, ht = 500, 300
    scale = 2048 / min(wd, ht)
    want_pic = proc.resize(Image.fromarray(pic), height=max(32, round(ht * scale / 32) * 32), width=max(32, round(wd * scale / 32) * 32))
    got_pic = R.normalize_image(torch.from_numpy(pic.astype(np.float32) / 255.0))
    same = got_pic.size == want_pic.size and np.array_equal(np.asarray(got_pic), np.asarray(want_pic))
    lines.append(f"ref2va picture normalisation == diffusers (500x300 -> {got_pic.size[0]}x{got_pic.size[1]}, pixels equal): {same}")
    if not same:
        problems.append("ref2va picture normalisation differs from diffusers")
    sizes = [R.image_size(w, h, area=640 * 384) for w, h in ((640, 384), (500, 300), (768, 768), (3000, 2000))]
    fits = sizes == [(640, 384), (512, 288), (480, 480), (608, 416)]
    lines.append(f"ref2va pictures at the clip's pixel area: {sizes}: {fits}")
    if not fits:
        problems.append("ref2va picture sizes at the clip's area")
    vid = rng.integers(0, 255, (45, 90, 160, 3)).astype(np.uint8)
    for fps, n in ((30.0, 39), (12.5, 73), (24.0, 22)):
        want_v = setup._normalize_video_condition(vid, fps, n, 32, 768, 768 * 1344, 24.0)
        got_v = R.normalize_video(vid, fps, n)
        same = want_v.shape == got_v.shape and np.array_equal(want_v, got_v)
        lines.append(f"ref2va video normalisation at {fps:g} fps cut to {n} == diffusers ({tuple(got_v.shape)}): {same}")
        if not same:
            problems.append(f"ref2va video normalisation at {fps:g} fps differs from diffusers")
    for fps in (24.0, 30.0):
        frames_ = [np.full((4, 4, 3), i, np.uint8) for i in range(53)]
        from graft_core.text.vision.resize import h3_video_frames

        want_f, want_s = MiniMaxH3Ref2VATextEncoderStep._sample_video_condition_frames(np.stack(frames_), fps, 2.0, 2)
        got_f, got_s = h3_video_frames(frames_, fps, 2.0, 2)
        if not ([int(f[0, 0, 0]) for f in want_f] == [int(f[0, 0, 0]) for f in got_f] and list(want_s) == list(got_s)):
            problems.append(f"ref2va 2 fps sampling at {fps:g} fps differs from diffusers")
    lines.append("ref2va 2 fps reference sampling and block timestamps == diffusers at 24 and 30 fps: " + str(not any("sampling" in p for p in problems)))
    return lines, problems
