"""Harness file of the Stable Audio 3 family (`python -m graft_core_dev.check_family stable_audio3`).

Tiny files in the published layout: a distilled checkpoint (DiT under `model.model.`, the duration embedder and padding
embedding under `conditioner.conditioners.`, the SAME autoencoder under `pretransform.model.`), a base checkpoint, and a
T5Gemma encoder (one file, tokenizer beside it). Chains: text to audio, then audio to audio, inpaint and continuation on its
output (distilled, ping-pong); a base model with guidance and a negative prompt. Dry loads of the tiny files and of every
captured header (checkpoint network, SAME).

The differentials against diffusers' `StableAudio3DiTModel` and the reference SAME code were run once on tiny weights (the
network and the autoencoder match to float rounding); they are not part of this harness.
"""

from __future__ import annotations

from pathlib import Path

NAME = "stable_audio3"
PLUGIN = "python/plugins/graft-music"
MODEL_FOLDER = "music"
EXAMPLES: list[str] = []
SR = 44100
SECONDS = 2.0
FRAMES = 22  # ceil(2 s * 44100 / 4096)
WIDTH = 64  # text and duration vector width of the tiny files (768 in the release)

DIT = dict(io_channels=256, embed_dim=64, dim_heads=32, depth=2, differential=True, cond_dim=WIDTH, cond_embed_dim=64, global_dim=WIDTH,
           ff_mult=4.0, local_dim=257, memory_tokens=4, rot_dim=16, learned_time=False, padding=True)
SAME = dict(channels=64, c_mults=[1], strides=[16], io_channels=512, latent_dim=256, depth=1, dec_depth=1, dim_heads=32, chunk_size=32,
            window=None, midpoint_shift=True, ff_mult=3.0, differential=True, dyt=True, conv_mapping=True, sine_blocks=0,
            enc_mask_noise=0.0, dec_mask_noise=0.01)
T5 = dict(vocab_size=300, hidden_size=WIDTH, intermediate_size=128, num_hidden_layers=2, num_attention_heads=1, num_key_value_heads=1,
          head_dim=64, query_pre_attn_scalar=64)
WORDS = ["piano", "rain", "drum", "bass", "wind", "bell", "warm", "slow", "noise", "calm"]

SHAPES = {
    "text2audio": {"gen.audio": (1, 2, int(SECONDS * SR)), "gen.latent": (1, 256, FRAMES)},
    "edit": {"gen.audio": (1, 2, int(SECONDS * SR)), "a2a.audio": (1, 2, int(SECONDS * SR)), "inpaint.audio": (1, 2, int(SECONDS * SR)),
             "cont.audio": (1, 2, int(3.0 * SR)), "cont.latent": (1, 256, 33)},
    "base": {"gen.audio": (1, 2, int(SECONDS * SR))},
}
DIFFERENT = [("edit", "gen.audio", "edit", "a2a.audio"), ("edit", "gen.audio", "edit", "inpaint.audio"),
             ("text2audio", "gen.latent", "base", "gen.latent")]
DRY = ("small", "base")
SPARSE: dict = {}


def _plugin_src(repo: Path) -> None:
    import sys

    src = str(repo / PLUGIN / "src")
    if src not in sys.path:
        sys.path.insert(0, src)


def _jitter(module, seed: int, scale: float = 0.05):
    import torch

    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for n, p in module.named_parameters():
            if p.dim() > 1 or "gamma" not in n and "alpha" not in n and "running_std" not in n and "scaling" not in n:
                p.add_(torch.randn(p.shape, generator=gen) * scale)
    return module


def _same_state(seed: int) -> dict:
    import torch

    from graft_music.stable_audio3 import same

    net = _jitter(same.Same(SAME), seed)
    out = {}
    for k, v in net.state_dict().items():
        if k.endswith("mapping.weight"):  # the file stores weight-normalised convolutions as weight_g / weight_v
            out[k + "_v"] = v.clone()
            out[k + "_g"] = v.flatten(1).norm(dim=1).view(-1, 1, 1).clone()
        elif k.endswith("inv_freq"):
            continue
        else:
            out[k] = v.clone()
    del torch
    return {"pretransform.model." + k: v for k, v in out.items()}


def _checkpoint(seed: int) -> dict:
    import torch

    from graft_music.stable_audio3 import dit

    net = _jitter(dit.Network(DIT), seed)
    net.dit.transformer.rotary_pos_emb.inv_freq.copy_(1.0 / (10000 ** (torch.arange(0, DIT["rot_dim"], 2).float() / DIT["rot_dim"])))
    state = {}
    for k, v in net.state_dict().items():
        if k.startswith("dit."):
            state["model.model." + k[4:]] = v
        elif k.startswith("seconds."):
            state[dit.SECONDS + k[8:]] = v
        else:
            state[dit.PADDING] = v
    return {**state, **_same_state(seed + 1)}


def _t5gemma(folder: Path, seed: int) -> Path:
    import torch
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import T5GemmaConfig, T5GemmaEncoderModel

    from graft_core.text.encoders import t5gemma
    from graft_core_dev.tiny import writers

    folder.mkdir(parents=True, exist_ok=True)
    vocab = {"<pad>": 0, "<unk>": 1, **{w: i + 2 for i, w in enumerate(WORDS)}}
    tok = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.save(str(folder / "tokenizer.json"))
    enc = dict(t5gemma.RELEASE, **T5, layer_types=["sliding_attention", "full_attention"])
    cfg = T5GemmaConfig(encoder=enc, decoder=dict(enc), is_encoder_decoder=False)
    cfg._attn_implementation = "eager"
    cfg.encoder._attn_implementation = "eager"
    torch.manual_seed(seed)
    model = _jitter(T5GemmaEncoderModel(cfg), seed)
    return writers.write_safetensors(folder / "tiny_t5gemma.safetensors", {"model." + k: v for k, v in model.state_dict().items()},
                                     dtype=torch.float32)


def write(root: Path, seed: int, repo: Path) -> dict[str, Path]:
    import torch

    _plugin_src(repo)
    from graft_core_dev.tiny import writers

    return {
        "small": writers.write_safetensors(root / "tiny_sa3_small_music.safetensors", _checkpoint(seed), dtype=torch.float32),
        "base": writers.write_safetensors(root / "tiny_sa3_medium_base.safetensors", _checkpoint(seed + 10), dtype=torch.float32),
        "text_encoder": _t5gemma(root / "tiny-t5gemma", seed + 20),
    }


def _file(path: Path, kind: str) -> dict:
    return {"path": str(path), "name": path.name, "kind": kind, "arch": "stable_audio" if kind != "text_encoder" else None}


def chains(files: dict[str, Path]) -> dict[str, list[dict]]:
    def loaders(dit: str):
        return [
            {"id": "dit", "node": "LoadStableAudio3Model", "inputs": {"file": _file(files[dit], "diffusion_model"), "variant": "auto", "dtype": "fp32"}},
            {"id": "te", "node": "LoadStableAudio3TextEncoder", "inputs": {"file": _file(files["text_encoder"], "text_encoder")}},
            {"id": "vae", "node": "LoadStableAudio3VAE", "inputs": {"vae": _file(files[dit], "vae"), "dtype": "fp32"}},
        ]

    def gen(id_, mode="text2audio", **extra):
        inputs = {"model": {"$from": "dit.model"}, "clip": {"$from": "te.clip"}, "vae": {"$from": "vae.vae"}, "prompt": "warm piano rain",
                  "negative_prompt": "", "mode": mode, "duration": SECONDS, "init_noise_level": 0.8, "region_start": 0.0, "region_end": 0.0,
                  "seed": 1, "steps": 2, "cfg": 0.0, "logsnr_min": -6.2, "logsnr_max": 2.0, "batch": 1}
        inputs.update(extra)
        return {"id": id_, "node": "StableAudio3Generate", "inputs": inputs}

    src = {"$from": "gen.audio"}
    edit = [*loaders("small"), gen("gen"),
            gen("a2a", "audio2audio", audio=src, duration=0.0, init_noise_level=0.6, seed=2),
            gen("inpaint", "inpaint", audio=src, duration=0.0, region_start=0.5, region_end=1.5, seed=3),
            gen("cont", "continue", audio=src, duration=3.0, seed=4)]
    base = [*loaders("base"), gen("gen", steps=3, cfg=3.0, negative_prompt="noise bell")]
    return {"text2audio": [*loaders("small"), gen("gen")], "edit": edit, "base": base}


def dry(header: dict):
    from graft_core_dev.tiny.dry import DryReport, dry_load
    from graft_music.stable_audio3 import dit, same, vae

    shapes = {k: tuple(v.shape) for k, v in header.items()}
    reports = []
    p = vae.prefix_of(shapes)
    if p is not None:
        sub = same.canon({k[len(p):]: v for k, v in header.items() if k.startswith(p)})

        def convert(s):
            out = {}
            for k, v in s.items():
                if k.endswith(("inv_freq", ".weight_g")):
                    continue
                out[k[: -len("_v")] if k.endswith(".weight_v") else k] = v
            return out

        reports.append(dry_load(sub, lambda s: same.Same(same.config_from_shapes(s)), convert))
    if dit.is_network(shapes):
        q = dit.prefix_of(shapes)
        reports.append(dry_load(header, lambda s: dit.Network(dit.config_from_shapes(s, q)), lambda s: dit.map_state(s, q)))
    if not reports:
        return DryReport(error="not a Stable Audio 3 checkpoint or SAME autoencoder layout")
    return DryReport(missing=[m for r in reports for m in r.missing], unexpected=[m for r in reports for m in r.unexpected],
                     mismatched=[m for r in reports for m in r.mismatched], formats={}, error=next((r.error for r in reports if r.error), None))
