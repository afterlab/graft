"""Harness file of the ACE-Step 1.5 family (`python -m graft_core_dev.check_family ace_step`).

Tiny files in the published layouts: a turbo DiT (single file, the variant from its name, no silence latent: the VAE
makes one), a base DiT (in a folder with the upstream `config.json` marking it base and a `silence_latent.pt`), the
Oobleck VAE (diffusers layout, hop 1920, 64 channels), a Qwen3-Embedding text-encoder folder and a 5 Hz LM folder
(Qwen3 causal LM whose word-level tokenizer carries the 64,000 audio-code tokens). Chains: turbo text2music; repaint,
audio to codes, cover from the codes, caption, lyrics and the tempo tools on its output; base text2music with guidance
and extract; LM plan and codes into a codes-driven generation. Dry loads: the tiny files and every captured header
(ACE-Music turbo, Comfy-Org turbo / base / XL base, both VAE layouts, the text encoder and the 0.6B LM).

The tiny differential against the official code is `ace_step_oracle.py` beside this file.
"""

from __future__ import annotations

import json
from pathlib import Path

NAME = "ace_step"
PLUGIN = "python/plugins/graft-music"
MODEL_FOLDER = "diffusion_models"
# The example saves through graft-media (EncodeAudio, SaveAudio), which check_family does not put on the plugin path; it is
# validated with graft-media added: GRAFT_PLUGIN_DIRS=<music>:<core>:<media> GRAFT_MODEL_DIRS=<work>/models graft validate <it>.
EXAMPLES: list[str] = []
DRY = ("turbo", "base", "vae")
SR = 48000
SECONDS = 10.0
FRAMES = int(SECONDS * 25)

DIT = dict(hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
           text_hidden_dim=32, num_lyric_encoder_hidden_layers=1, num_timbre_encoder_hidden_layers=1, num_attention_pooler_hidden_layers=1,
           fsq_dim=64)
# The encoder's width is tied to twice the latent channels (it outputs mean and scale), so only the decoder is narrow.
VAE = dict(audio_channels=2, channel_multiples=[1, 1, 1, 1, 1], decoder_channels=4, decoder_input_channels=64,
           downsampling_ratios=[2, 4, 4, 6, 10], encoder_hidden_size=128, sampling_rate=SR)
QWEN = dict(hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1, head_dim=16,
            max_position_embeddings=4096, rope_theta=1000000, rms_norm_eps=1e-6, tie_word_embeddings=True, model_type="qwen3")
SPECIALS = ["<unk>", "<|endoftext|>", "<|im_start|>", "<|im_end|>", "<think>", "</think>"]
WORDS = ["#", "Instruction", "Caption", "Metas", "Lyric", "Languages", "bpm", "duration", "keyscale", "timesignature", "language",
         "caption", "seconds", "pop", "rock", "piano", "Verse", "Chorus", "la", "en", "A", "minor", "major", "-", ":", "|", "N/A", "[", "]",
         "Generate", "audio", "semantic", "tokens", "based", "on", "the", "given", "conditions", "system", "user", "assistant", "4",
         "120", "30", "10", "NO", "USER", "INPUT", "vocals", "track", "Extract", "from"]

SHAPES = {
    "text2music": {"gen.audio": (1, 2, int(SECONDS * SR)), "gen.latent": (1, 64, FRAMES)},
    "edit": {"repaint.audio": (1, 2, int(SECONDS * SR)), "cover.latent": (1, 64, FRAMES), "stretch.audio": (1, 2, int(SECONDS * SR / 1.25))},
    "base": {"gen.audio": (1, 2, int(SECONDS * SR)), "extract.audio": (1, 2, int(SECONDS * SR))},
    "lm": {"gen.latent": (1, 64, FRAMES)},
}
DIFFERENT = [("edit", "gen.audio", "edit", "repaint.audio"), ("text2music", "gen.latent", "base", "gen.latent")]


def _plugin_src(repo: Path) -> None:
    import sys

    src = str(repo / PLUGIN / "src")
    if src not in sys.path:
        sys.path.insert(0, src)


def _jitter(module, seed: int, scale: float = 0.05):
    import torch

    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for _, p in module.named_parameters():
            p.add_(torch.randn(p.shape, generator=gen) * scale)
    return module


TE_VOCAB, CODE0, LM_VOCAB = 151669, 151669, 217204  # the published vocabularies (the header rules check them)


def _tokenizer(path: Path, codes: int = 0) -> list[str]:
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers

    vocab = SPECIALS + WORDS
    vocab += [f"w{i}" for i in range(CODE0 - len(vocab))]
    vocab += [f"<|audio_code_{i}|>" for i in range(codes)]
    if codes:
        vocab += [f"<|pad_{i}|>" for i in range(LM_VOCAB - len(vocab))]
    tok = Tokenizer(models.WordLevel({w: i for i, w in enumerate(vocab)}, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.decoder = decoders.WordPiece(prefix="##", cleanup=False)
    tok.add_special_tokens([w for w in vocab if w.startswith("<|") or w in SPECIALS])
    path.parent.mkdir(parents=True, exist_ok=True)
    tok.save(str(path))
    return vocab


def _qwen_folder(folder: Path, seed: int, *, lm: bool) -> Path:
    import torch
    from transformers import Qwen3Config, Qwen3ForCausalLM, Qwen3Model

    from graft_core_dev.tiny import writers

    vocab = _tokenizer(folder / "tokenizer.json", codes=65535 if lm else 0)
    cfg = Qwen3Config(vocab_size=len(vocab), layer_types=["full_attention"] * QWEN["num_hidden_layers"], **QWEN)
    torch.manual_seed(seed)
    model = _jitter((Qwen3ForCausalLM if lm else Qwen3Model)(cfg), seed)
    state = {k: v for k, v in model.state_dict().items() if k != "lm_head.weight"}
    (folder / "config.json").write_text(json.dumps({**QWEN, "vocab_size": len(vocab), "architectures": ["Qwen3Model"]}), encoding="utf-8")
    writers.write_safetensors(folder / "model.safetensors", state, dtype=torch.float32)
    return folder


def write(root: Path, seed: int, repo: Path) -> dict[str, Path]:
    import torch
    from diffusers import AutoencoderOobleck

    _plugin_src(repo)
    from graft_core_dev.tiny import writers
    from graft_music.ace_step.model import AceConfig, AceStep

    torch.manual_seed(seed)
    turbo = _jitter(AceStep(AceConfig(**DIT)), seed)
    base = _jitter(AceStep(AceConfig(**DIT)), seed + 1)
    vae = _jitter(AutoencoderOobleck(**VAE), seed + 2, 0.01)
    files = {
        "turbo": writers.write_safetensors(root / "tiny_acestep_v15_turbo.safetensors", turbo.state_dict(), dtype=torch.bfloat16),
        "base": writers.write_safetensors(root / "tiny-acestep-v15-base" / "tiny_acestep_v15_base.safetensors", base.state_dict(),
                                          dtype=torch.bfloat16),
        "vae": writers.write_safetensors(root / "tiny_ace_step_vae.safetensors", vae.state_dict(), dtype=torch.float32),
        "text_encoder": _qwen_folder(root / "tiny-qwen3-embedding", seed + 3, lm=False),
        "lm": _qwen_folder(root / "tiny-acestep-5Hz-lm", seed + 4, lm=True),
    }
    (files["base"].parent / "config.json").write_text(json.dumps({"model_type": "acestep", "is_turbo": False}), encoding="utf-8")
    torch.save((torch.randn(1, 64, 900, generator=torch.Generator().manual_seed(seed)) * 0.2), files["base"].parent / "silence_latent.pt")
    return files


def _file(path: Path, kind: str) -> dict:
    return {"path": str(path), "name": path.name, "kind": kind, "arch": "ace_step"}


CAPTION = "Genre: pop\nBPM: 120\nKey: A minor\nTime signature: 4/4\nMood: bright\nLanguage: English\nDuration: 10 s"
LYRICS = "[Verse]\nla la la\n\n[Chorus]\nla la"


def chains(files: dict[str, Path]) -> dict[str, list[dict]]:
    def loaders(dit: str):
        return [
            {"id": "dit", "node": "LoadAceStep", "inputs": {"model": _file(files[dit], "diffusion_model"), "variant": "auto", "dtype": "fp32"}},
            {"id": "te", "node": "LoadAceStepTextEncoder", "inputs": {"encoder": {**_file(files["text_encoder"], "text_encoder"),
                                                                                 "folder": True}, "dtype": "fp32"}},
            {"id": "vae", "node": "LoadAceStepVAE", "inputs": {"vae": _file(files["vae"], "vae"), "dtype": "fp32"}},
        ]

    def gen(id_, task="text2music", **extra):
        inputs = {"model": {"$from": "dit.model"}, "clip": {"$from": "te.clip"}, "vae": {"$from": "vae.vae"}, "task": task,
                  "caption": "pop, piano", "lyrics": LYRICS, "bpm": 120, "keyscale": "A minor", "time_signature": "4", "language": "en",
                  "duration": SECONDS, "seed": 1, "steps": 2, "shift": 3.0, "guidance": 3.0}
        inputs.update(extra)
        return {"id": id_, "node": "AceStepGenerate", "inputs": inputs}

    t2m = [*loaders("turbo"), gen("gen")]
    edit = [*loaders("turbo"), gen("gen"),
            gen("repaint", "repaint", src_audio={"$from": "gen.audio"}, repaint_start=2.0, repaint_end=6.0, seed=2),
            {"id": "codes", "node": "AceStepAudioToCodes", "inputs": {"model": {"$from": "dit.model"}, "vae": {"$from": "vae.vae"},
                                                                     "audio": {"$from": "gen.audio"}}},
            gen("cover", "text2music", codes={"$from": "codes.codes"}, cover_strength=0.5, seed=3),
            {"id": "caption", "node": "MusicCaption", "inputs": {"caption": CAPTION, "target": "ace_step"}},
            {"id": "lyrics", "node": "FormatLyrics", "inputs": {"lyrics": LYRICS, "target": "yue2"}},
            {"id": "bpm", "node": "DetectBPM", "inputs": {"audio": {"$from": "gen.audio"}, "min_bpm": 60.0, "max_bpm": 200.0}},
            {"id": "stretch", "node": "TimeStretch", "inputs": {"audio": {"$from": "gen.audio"}, "speed": 1.25, "source_bpm": 0.0,
                                                               "target_bpm": 0.0}},
            {"id": "join", "node": "BeatConcat", "inputs": {"a": {"$from": "gen.audio"}, "b": {"$from": "repaint.audio"}, "bpm": 120.0,
                                                           "first_beat": 0.0, "align": "bar", "beats_per_bar": 4, "crossfade_beats": 1.0}}]
    base = [*loaders("base"), gen("gen", guidance=3.0),
            gen("extract", "extract", src_audio={"$from": "gen.audio"}, track="vocals", seed=4)]
    lm = [*loaders("turbo"),
          {"id": "lm", "node": "LoadAceStepLM", "inputs": {"lm": {**_file(files["lm"], "llm"), "folder": True}, "dtype": "fp32"}},
          {"id": "plan", "node": "AceStepPlan", "inputs": {"lm": {"$from": "lm.lm"}, "caption": "pop", "lyrics": LYRICS, "bpm": 120,
                                                          "keyscale": "", "time_signature": "4", "language": "en", "duration": SECONDS,
                                                          "write_codes": True, "rewrite_caption": False, "seed": 5}},
          gen("gen", codes={"$from": "plan.codes"}, caption={"$from": "plan.caption"})]
    return {"text2music": t2m, "edit": edit, "base": base, "lm": lm}


def dry(header: dict):
    import torch

    from graft_core_dev.tiny.dry import DryReport, dry_load
    from graft_music.ace_step import loader, model, text, vae

    shapes = {k: tuple(v.shape) for k, v in header.items()}
    if "decoder.proj_in.1.weight" in shapes:
        return dry_load(header, lambda s: model.AceStep(loader.config_from_shapes(s)))
    strip = {k.removeprefix("vae.").removeprefix("first_stage_model."): v for k, v in header.items()}
    if vae.detect({k: tuple(v.shape) for k, v in strip.items()}):
        return dry_load(strip, lambda s: vae.build(vae.config(vae.remap_shapes(s))), vae.remap_shapes)
    embed = next((s for k, s in shapes.items() if k.endswith("embed_tokens.weight")), None)
    if embed is not None:
        from transformers import Qwen3ForCausalLM, Qwen3Model

        lm = embed[0] > 200000
        missing = Path("/nonexistent")

        def build(s):
            cfg = text._qwen3_config(missing, s, "acestep_5hz_lm_0.6b.json" if lm else "qwen3_embedding_0.6b.json")
            return Qwen3ForCausalLM(cfg) if lm else Qwen3Model(cfg)

        def convert(s):
            if lm:
                return {**s, "lm_head.weight": s["model.embed_tokens.weight"]} if "lm_head.weight" not in s else s
            return {k.removeprefix("model."): v for k, v in s.items()}

        return dry_load(header, build, convert)
    del torch
    return DryReport(error="not an ACE-Step 1.5 DiT, VAE, text encoder or 5 Hz LM layout")
