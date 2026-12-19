"""Harness file of Wan MAGREF and HuMo (families/wan/{magref,humo}): a tiny Wan 2.1 I2V network as the MAGREF file, tiny
HuMo 17B (36 input channels, no CLIP branch) and HuMo 1.7B (16) networks with the audio projection and audio
cross-attention in the release names (`model.diffusion_model.` prefix, as the ComfyUI files), a tiny Whisper encoder
(`model.encoder.`), and the Wan harness's umT5, Wan 2.1 VAE and CLIP vision files. Chains: MAGREF with one
reference picture, HuMo 17B and 1.7B with a reference picture, HuMo 17B text only.

MAGREF with several pictures on the indexed variadic port and the audio path (Whisper features, the per-latent-frame
windows, the audio cross-attention and the guidance passes) run in `extra()`, in-process chains with resident values
(check_family's chains cannot carry an Audio value or indexed ports):

    python -c "from graft_core_dev.families import wan_mh; raise SystemExit(wan_mh.extra())"
"""

from __future__ import annotations

from pathlib import Path

from graft_core_dev.families import wan as W

NAME = "wan_mh"
PLUGIN = "python/plugins/graft-core-nodes"
EXAMPLES: list[str] = []  # the examples name the release files (validated against the model folders)
DRY = ("magref", "humo17b", "humo1_7b")
MODEL_FOLDER = "wan"
SIZE, FRAMES = W.SIZE, W.FRAMES
WHISPER = 64  # tiny Whisper width (the release: 1280)
AUDIO = dict(audio_in=8 * 5 * WHISPER, audio_hidden=32, audio_tokens=4, audio_dim=48)

_VIDEO = {"decode.video": (FRAMES, SIZE, SIZE, 3)}
SHAPES = {name: _VIDEO for name in ("magref", "humo17b_image", "humo1_7b_image", "humo17b_text")}
DIFFERENT = [("humo17b_image", "decode.video", "humo17b_text", "decode.video"), ("humo17b_image", "decode.video", "humo1_7b_image", "decode.video")]
SPARSE = {"whisper": {"kind": "audio_encoder", "arch": "whisper"}}


def humo_config(**kw):
    from graft_core.families.wan.humo.network import HuMoConfig

    return HuMoConfig(wan=W.tiny_config(**kw), **AUDIO)


def humo_weights(seed: int, **kw) -> dict:
    import torch

    from graft_core.families.wan.humo.network import HuMoModel

    torch.manual_seed(seed)
    out = {}
    for key, value in HuMoModel(humo_config(**kw)).state_dict().items():
        if key.endswith("modulation"):
            out[key] = torch.randn_like(value) * 0.1
        elif key.endswith(".bias"):
            out[key] = torch.randn_like(value) * 0.02
        elif key.endswith(("norm_q.weight", "norm_k.weight")) or ".norm3." in key or "norm1_audio" in key or "glob_norm" in key:
            out[key] = (1.0 if key.endswith("weight") else 0.0) + torch.randn_like(value) * 0.1
        else:
            fan_in = value[0].numel() if value.ndim > 1 else value.numel()
            out[key] = torch.randn_like(value) * (0.6 / max(1, fan_in) ** 0.5)
    return out


def tiny_whisper(seed: int):
    import torch
    from transformers import WhisperConfig
    from transformers.models.whisper.modeling_whisper import WhisperEncoder

    cfg = WhisperConfig(d_model=WHISPER, num_mel_bins=128, encoder_layers=4, encoder_attention_heads=1, encoder_ffn_dim=128,
                        max_source_positions=1500, decoder_layers=1, decoder_attention_heads=1, decoder_ffn_dim=8, vocab_size=8)
    torch.manual_seed(seed)
    return WhisperEncoder(cfg).eval()


def write(root: Path, seed: int, repo: Path) -> dict[str, Path]:
    import torch

    from graft_core.components.vae import wan as wvae
    from graft_core_dev.tiny import writers

    files = {
        "magref": writers.write_safetensors(root / "tiny-wan2.1-magref-14b.safetensors", W.tiny_weights(seed + 3, **W.CONFIGS["i2v"]),
                                            dtype=torch.bfloat16),
        "humo17b": writers.write_safetensors(root / "tiny-humo-17b.safetensors",
                                             {f"model.diffusion_model.{k}": v for k, v in humo_weights(seed + 11, in_dim=36).items()},
                                             dtype=torch.bfloat16),
        "humo1_7b": writers.write_safetensors(root / "tiny-humo-1.7b.safetensors",
                                              {f"model.diffusion_model.{k}": v for k, v in humo_weights(seed + 12).items()},
                                              dtype=torch.bfloat16),
    }
    enc = W.tiny_text_encoder(seed)
    te = {k: v.detach().to(torch.bfloat16).clone() for k, v in enc.state_dict().items() if k != "encoder.embed_tokens.weight"}
    te["spiece_model"] = torch.frombuffer(bytearray(W.tiny_spiece()), dtype=torch.uint8)
    files["text"] = writers.write_safetensors(root / "tiny-umt5.safetensors", te)
    cv = W.tiny_clip_vision(seed + 1)
    files["clip_vision"] = writers.write_safetensors(root / "tiny-clip-vision-h.safetensors",
                                                     {k: v.detach().contiguous() for k, v in cv.state_dict().items()})
    torch.manual_seed(seed + 2)
    vae21 = wvae.WanVAE(wvae.WanVaeConfig(16, 8, 8, (1, 2, 4, 4), 1, (False, True, True), 3, 3, 3, False, True))
    files["vae"] = writers.write_safetensors(root / "tiny-wan2.1-vae.safetensors", {k: v.detach().contiguous() for k, v in vae21.state_dict().items()})
    wh = tiny_whisper(seed + 13)
    files["whisper"] = writers.write_safetensors(root / "tiny-whisper.safetensors",
                                                 {f"model.encoder.{k}": v.detach().contiguous() for k, v in wh.state_dict().items()},
                                                 dtype=torch.float16)
    return files


def _file(path: Path, kind: str, arch: str = "wan21") -> dict:
    return {"path": str(path), "name": path.name, "kind": kind, "arch": arch}


def _image() -> str:
    return str(Path(__file__).resolve().parents[6] / "examples/input/source.png")


def _common(files: dict[str, Path], model: list[dict]) -> list[dict]:
    return [*model,
            {"id": "te", "node": "LoadWanTextEncoder", "inputs": {"file": _file(files["text"], "text_encoder", "-"), "family": "wan21",
                                                                  "weight_dtype": "auto", "device": "cpu"}},
            {"id": "vae", "node": "LoadVAE", "inputs": {"vae": _file(files["vae"], "vae"), "family": "wan21", "dtype": "fp32"}},
            {"id": "cond", "node": "TextEncodeWan", "inputs": {"clip": {"$from": "te.clip"}, "text": "a red fox running in snow"}},
            {"id": "neg", "node": "TextEncodeWan", "inputs": {"clip": {"$from": "te.clip"}, "text": "static, blurry"}},
            {"id": "img", "node": "LoadImage", "inputs": {"file": {"path": _image()}}}]


def _sample(pos: str, neg: str, latent: str, cfg: float = 5.0) -> dict:
    return {"id": "sample", "node": "Sampler", "inputs": {"model": {"$from": "load.model"}, "positive": {"$from": pos}, "negative": {"$from": neg},
                                                         "latent": {"$from": latent}, "seed": 7, "steps": 3, "cfg": cfg, "sampler": "uni_pc",
                                                         "scheduler": "simple", "denoise": 1.0}}


def _decode(latent: str) -> dict:
    return {"id": "decode", "node": "VAEDecodeVideo", "inputs": {"vae": {"$from": "vae.vae"}, "latent": {"$from": latent}, "fps": 0.0,
                                                                "tiled": False, "tile_size": 512, "overlap": 64, "temporal_chunk": 0}}


def magref_steps(files: dict[str, Path], references=None) -> list[dict]:
    """`references`: None = the loaded picture on the unindexed port; else {"references.<i>": value} (resident values)."""
    load = [{"id": "load", "node": "LoadWanModel", "inputs": {"file": _file(files["magref"], "diffusion_model"), "expert": "auto",
                                                         "weight_dtype": "auto", "memory_mode": "auto"}}]
    mg = {"id": "mg", "node": "WanMagrefToVideo",
          "inputs": {"positive": {"$from": "cond.conditioning"}, "negative": {"$from": "neg.conditioning"}, "vae": {"$from": "vae.vae"},
                     "clip_vision": _file(files["clip_vision"], "clip_vision", "-"), "width": SIZE, "height": SIZE, "frames": FRAMES, "batch": 1,
                     **(references or {"references": {"$from": "img.image"}})}}
    return [*_common(files, load), mg, _sample("mg.positive", "mg.negative", "mg.latent"), _decode("sample.latent")]


def humo_steps(files: dict[str, Path], role: str, *, picture: bool = True, audio=None, references=None) -> list[dict]:
    load = [{"id": "load", "node": "LoadWanHuMoModel", "inputs": {"file": _file(files[role], "diffusion_model"), "weight_dtype": "auto",
                                                             "memory_mode": "auto"}}]
    inputs = {"positive": {"$from": "cond.conditioning"}, "negative": {"$from": "neg.conditioning"}, "vae": {"$from": "vae.vae"},
              "width": SIZE, "height": SIZE, "frames": FRAMES, "audio_scale": 5.5, "image_scale": 4.0, "step_change": 980.0, "batch": 1}
    if references:
        inputs.update(references)
    elif picture:
        inputs["references"] = {"$from": "img.image"}
    if audio is not None:
        inputs["audio"] = audio
        inputs["audio_encoder"] = _file(files["whisper"], "audio_encoder", "whisper")
    hm = {"id": "hm", "node": "WanHuMoToVideo", "inputs": inputs}
    trim = {"id": "trim", "node": "WanHuMoTrimLatent", "inputs": {"latent": {"$from": "sample.latent"}, "positive": {"$from": "hm.positive"}}}
    return [*_common(files, load), hm, _sample("hm.positive", "hm.negative", "hm.latent"), trim, _decode("trim.latent")]


def chains(files: dict[str, Path]) -> dict[str, list[dict]]:
    return {
        "magref": magref_steps(files),
        "humo17b_image": humo_steps(files, "humo17b"),
        "humo1_7b_image": humo_steps(files, "humo1_7b"),
        "humo17b_text": humo_steps(files, "humo17b", picture=False),
    }


def dry(header: dict):
    """The network on meta, sized from the header, against the loader's key conversion: HuMo files by their audio
    tensors, the Whisper encoder by its `encoder.` tensors, everything else (MAGREF) as the Wan network."""
    from graft_core_dev.tiny.dry import dry_load

    if any(k.endswith("encoder.conv1.weight") for k in header):
        from graft_core.families.wan.humo.audio import encoder_prefix, whisper_config

        def build_w(shapes):
            from transformers.models.whisper.modeling_whisper import WhisperEncoder

            return WhisperEncoder(whisper_config(header))

        p = encoder_prefix(header)
        return dry_load(header, build_w, lambda shapes: {k[len(p):]: v for k, v in shapes.items() if k.startswith(p)})
    if any(k.endswith("audio_proj.audio_proj_glob_1.layer.weight") for k in header):
        from graft_core.families.wan.humo.loaders import convert, detect

        info = detect(header)

        def build_h(shapes):
            from graft_core.families.wan.humo.network import HuMoModel

            return HuMoModel(info.config)

        return dry_load(header, build_h, lambda shapes: convert({k: v for k, v in shapes.items() if not k.endswith((".scale_weight", ".scale_input"))}, info))
    return W.dry(header)


def extra(seed: int = 0) -> int:
    """Chains check_family cannot express (in-process, resident values): MAGREF with three pictures of different sizes on
    the indexed variadic port (the engine's form), HuMo 17B and 1.7B with a picture and 0.5 s of audio (finite, right
    shapes, the same output twice, audio and no audio differ), HuMo 17B with two pictures (two reference frames trimmed);
    then the audio windows of a known feature ramp against the release's indexing."""
    import math
    import tempfile

    import graft as g
    import torch

    from graft_core.families.wan.humo.audio import windows
    from graft_core_dev.tiny import chain

    repo = Path(__file__).resolve().parents[6]
    work = Path(tempfile.mkdtemp(prefix="graft-wan-mh-extra-"))
    files = write(work / "files", seed, repo)
    host = chain.host_for(repo / PLUGIN)
    gen = torch.Generator().manual_seed(seed)

    def picture(w: int, h: int):
        return host.resident(g.ImageValue(tensor=torch.rand(1, h, w, 3, generator=gen)), "Image")

    problems, lines = [], []
    three = {f"references.{i}": picture(w, h) for i, (w, h) in enumerate(((64, 64), (96, 48), (40, 80)))}
    m3, m3b, m1 = (chain.run(host, magref_steps(files, three)), chain.run(host, magref_steps(files, three)), chain.run(host, magref_steps(files)))
    problems += [f"magref3: {p}" for p in chain.check(m3, run_b=m3b, shapes={**_VIDEO, "mg.canvas": (1, SIZE, SIZE, 3)})]
    if chain.same(m3, "decode.video", m1, "decode.video"):
        problems.append("magref: three pictures give the same clip as one")
    lines.append("magref3: " + " | ".join(x for x in m3.logs if "MAGREF" in x)[:240])
    t = torch.arange(int(0.5 * 22050)) / 22050.0
    wave = torch.stack([torch.sin(2 * math.pi * 220.0 * t), torch.sin(2 * math.pi * 330.0 * t)])[None] * 0.3
    sound = host.resident(g.AudioValue(waveform=wave.float(), sample_rate=22050), "Audio")
    for role in ("humo17b", "humo1_7b"):
        a = chain.run(host, humo_steps(files, role, audio=sound))
        b = chain.run(host, humo_steps(files, role, audio=sound))
        quiet = chain.run(host, humo_steps(files, role))
        problems += [f"{role}: {p}" for p in chain.check(a, run_b=b, shapes=_VIDEO)]
        if chain.same(a, "decode.video", quiet, "decode.video"):
            problems.append(f"{role}: the audio changes nothing")
        lines.append(f"{role} + audio: " + " | ".join(x for x in a.logs if "sampler extensions" in x or "audio:" in x or "Wan HuMo:" in x)[:400])
    two = {f"references.{i}": picture(w, h) for i, (w, h) in enumerate(((64, 64), (48, 96)))}
    r2 = chain.run(host, humo_steps(files, "humo17b", audio=sound, references=two))
    problems += [f"humo17b two pictures: {p}" for p in chain.check(r2, shapes={**_VIDEO, "hm.latent": (1, 16, 3 + 2, 8, 8)})]
    emb = torch.arange(1, 12, dtype=torch.float32)[:, None, None].expand(11, 5, 2)  # feature frame i has value i + 1
    win = windows(emb, 9, extra=1)[0, :, :, 0, 0]
    want = torch.tensor([[0, 0, 0, 0, 0, 1, 2, 3], [0, 1, 2, 3, 4, 5, 6, 7], [4, 5, 6, 7, 8, 9, 10, 11], [0] * 8], dtype=torch.float32)
    if not torch.equal(win, want):
        problems.append(f"audio windows {win.tolist()} != {want.tolist()}")
    lines.append(f"windows of 9 frames + 1 reference frame: {win.tolist()}")
    print("\n".join(lines + [f"PROBLEM {p}" for p in problems]))
    print("wan_mh extra chains:", "OK" if not problems else f"{len(problems)} problems")
    return 1 if problems else 0
