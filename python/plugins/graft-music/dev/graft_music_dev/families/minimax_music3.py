"""check_family harness of MiniMax Music 3: tiny text encoder, DiT and Flow-VAE files on the single-file names (the
text encoder carries a tiny byte-level tokenizer whose special tokens have the release's ids, the embedding tables keep
the release's text and code ranges so the prompt ids and the code offsets stay valid), int8 copies of the text
encoder and the DiT, and chains through load, generate, synthesize and decode: one window, two windows (the overlap
carry and the stitch), the int8 files, and a synthesize seed of its own.

The tiny head's audio_end row is zero so random weights never end a song early (fixed shapes). The differential against
diffusers is `minimax_music3_oracle.py` (oracle-t214).
"""

from __future__ import annotations

import json
from pathlib import Path

NAME = "minimax_music3"
PLUGIN = "python/plugins/graft-music"
EXAMPLES: list[str] = []  # the example also needs graft.media (Save audio clip), which check_family's validate run does not load
MODEL_FOLDER = "music"
DRY = ("text_encoder", "dit", "vae", "text_encoder_int8", "dit_int8")


def _latents(frames: int) -> int:
    from graft_music.minimax_music3 import protocol as p

    starts = p.chunk_starts(frames)
    total = 0
    for i, s in enumerate(starts):
        n = p.latent_length(min(s + p.CHUNK_FRAMES, frames) - s)
        total += n - (p.CROP_LEFT if i else 0) - (p.CROP_RIGHT if i < len(starts) - 1 else 0)
    return total


FRAMES = {"song": 50, "long": 250, "int8": 25, "reseed": 50}
SHAPES = {name: {"synth.latent": (1, 128, _latents(n)), "decode.audio": (1, 2, 512 * _latents(n))} for name, n in FRAMES.items()}
DIFFERENT = [("song", "synth.latent", "reseed", "synth.latent")]
EQUAL = [("song", "gen.frames", "reseed", "gen.frames")]

LM = {"hidden": 512, "layers": 2, "heads": 4, "kv_heads": 2, "head_dim": 128, "intermediate": 256, "depth_layers": 2,
      "depth_intermediate": 192, "code_vocab": 64}
DIT = {"condition": 64, "layers": 2, "heads": 2, "ff_inner": 96, "fourier": 32, "cond_hidden": 512}
VOC = {"cin": 32, "hidden": 64}


def _tokenizer() -> bytes:
    """A byte-level BPE tokenizer.json: the 256 byte symbols, a few merges and the release's added tokens."""
    from graft_music.minimax_music3.tokenizer import _byte_symbols

    sym = _byte_symbols()
    vocab = {s: i for i, s in enumerate(sym.values())}
    merges = []
    for a, b in (("e", sym[32]), ("t", "h"), ("th", "e"), ("i", "n"), (sym[32], "t")):
        if a + b not in vocab:
            vocab[a + b] = len(vocab)
            merges.append([a, b])
    added = [("<|endoftext|>", 151643), ("<|im_start|>", 151644), ("<|im_end|>", 151645), ("<|audio_cfg|>", 151654),
             ("<|audio_start|>", 151669), ("<|audio_end|>", 151670), ("<|caption_start|>", 151671), ("<|caption_end|>", 151672),
             ("<|lyrics_start|>", 151673), ("<|lyrics_end|>", 151674)]
    spec = {"model": {"type": "BPE", "vocab": vocab, "merges": merges},
            "added_tokens": [{"id": i, "content": c, "special": True, "normalized": False} for c, i in added],
            "normalizer": {"type": "NFC"}}
    return json.dumps(spec).encode()


def _seeded(module, seed: int) -> dict:
    import torch

    gen = torch.Generator().manual_seed(seed)
    out = {}
    for k, v in module.state_dict().items():
        leaf = k.rsplit(".", 1)[-1]
        if leaf in ("alpha", "weight_g"):
            out[k] = 0.5 + torch.rand(v.shape, generator=gen)
        elif leaf == "gamma" or (leaf == "weight" and "norm" in k):
            out[k] = 1.0 + 0.1 * torch.randn(v.shape, generator=gen)
        else:
            out[k] = 0.05 * torch.randn(v.shape, generator=gen)
    return out


def write(root: Path, seed: int, repo: Path) -> dict[str, Path]:
    import torch

    from graft_core_dev.tiny import writers
    from graft_music.minimax_music3 import dit as mdit
    from graft_music.minimax_music3 import lm as mlm
    from graft_music.minimax_music3 import vocoder as mvoc

    lm = mlm.MusicLM(mlm.Config(**LM))
    lstate = _seeded(lm, seed)
    lstate["model.lm_head_pruned.weight"][0].zero_()  # audio_end never wins: fixed song lengths
    tok = torch.frombuffer(bytearray(_tokenizer()), dtype=torch.uint8)
    te = writers.write_safetensors(root / "music3-te-tiny.safetensors", {**lstate, "tokenizer_json": tok}, dtype=torch.bfloat16)
    lin = [k[:-7] for k, v in lstate.items() if k.endswith(".weight") and v.ndim == 2 and (".self_attn." in k or ".mlp." in k)]
    te8 = writers.write_quantized(root / "music3-te-tiny-int8.safetensors", {**lstate, "tokenizer_json": tok}, "int8",
                                  layers=lin, convrot=64)
    net = mdit.MusicDiT(mdit.Config(**DIT))
    dstate = _seeded(net, seed + 1)
    dstate["diffusion_transformer.transformer.rotary_pos_emb.inv_freq"] = 1.0 / (10000.0 ** (torch.arange(0, 32, 2).float() / 32))
    dit = writers.write_safetensors(root / "music3-dit-tiny.safetensors", dstate, dtype=torch.float16)
    dlin = [k[:-7] for k in dstate if k.endswith(".weight") and (".self_attn." in k or ".ff.ff." in k) and dstate[k].ndim == 2]
    dit8 = writers.write_quantized(root / "music3-dit-tiny-int8.safetensors", dstate, "int8", layers=dlin, convrot=16,
                                   rest=torch.float16)
    voc = mvoc.FlowVAEDecoder(**VOC)
    vae = writers.write_safetensors(root / "music3-dav-tiny.safetensors", _seeded(voc, seed + 2), dtype=torch.float32)
    return {"text_encoder": te, "dit": dit, "vae": vae, "text_encoder_int8": te8, "dit_int8": dit8}


def _ref(path: Path, kind: str) -> dict:
    return {"path": str(path), "name": path.name, "kind": kind, "arch": "minimax_music3"}


def _chain(files: dict[str, Path], seconds: float, *, int8: bool = False, seed: int = -1, steps: int = 2) -> list[dict]:
    te, dt = ("text_encoder_int8", "dit_int8") if int8 else ("text_encoder", "dit")
    load = {"text_encoder": _ref(files[te], "text_encoder"), "dit": _ref(files[dt], "diffusion_model"), "vae": _ref(files["vae"], "vae"),
            "dtype": "fp32"}
    gen = {"text_encoder": {"$from": "load.text_encoder"}, "caption": "Genre: pop\nBPM: 100\nVocals: female",
           "lyrics": "[Verse]\nthe light in the rain\n[Chorus]\nthe end", "max_seconds": seconds, "seed": 7}
    return [{"id": "load", "node": "LoadMiniMaxMusic3", "inputs": load},
            {"id": "gen", "node": "MiniMaxMusic3Generate", "inputs": gen},
            {"id": "synth", "node": "MiniMaxMusic3Synthesize", "inputs": {"dit": {"$from": "load.dit"}, "frames": {"$from": "gen.frames"},
                                                                         "steps": steps, "seed": seed}},
            {"id": "decode", "node": "MiniMaxMusic3Decode", "inputs": {"vae": {"$from": "load.vae"}, "latent": {"$from": "synth.latent"}}}]


def chains(files: dict[str, Path]) -> dict[str, list[dict]]:
    return {"song": _chain(files, 2.0), "long": _chain(files, 10.0, steps=1), "int8": _chain(files, 1.0, int8=True),
            "reseed": _chain(files, 2.0, seed=5)}


def dry(header: dict):
    """A MiniMax Music 3 text encoder, DiT or Flow-VAE header, against the network built from its shapes."""
    from graft_core_dev.tiny.dry import dry_load

    from graft_music.minimax_music3 import dit as mdit
    from graft_music.minimax_music3 import lm as mlm
    from graft_music.minimax_music3 import vocoder as mvoc

    shapes = {k: tuple(getattr(v, "shape", v)) for k, v in header.items()}
    if mlm.layout(shapes) != "unknown":
        return dry_load(header, lambda s: mlm.MusicLM(mlm.Config.from_shapes(mlm.canonical_shapes(s))), mlm.canonical_shapes)
    if mdit.layout(shapes) == "single":
        def dconv(s):
            return {k: v for k, v in s.items() if k not in mdit.SKIP and not k.endswith(("weight_scale", "comfy_quant"))}

        return dry_load(header, lambda s: mdit.MusicDiT(mdit.Config.from_shapes(s)), dconv)

    def vbuild(s):
        cfg = mvoc.config(s)
        if cfg is None:
            raise ValueError("not a MiniMax Music 3 Flow-VAE header")
        return mvoc.FlowVAEDecoder(cfg["latent"], cfg["cin"], cfg["hidden"], tuple(cfg["strides"]))

    def vconv(s):
        import torch

        return {k: tuple(v.shape) for k, v in mvoc.convert({k: torch.empty(v, device="meta") for k, v in s.items()}).items()}

    return dry_load(header, vbuild, vconv)
