"""Harness file of the ACE Music V1 Flash family (`python -m graft_core_dev.check_family ace_flash`).

Tiny files in the published layouts: a language-model folder (Qwen3.5 text tower under `model.language_model.`, 24 layers,
the published 280,845-row vocabulary, loop weights, a byte-level tokenizer with the 32,768 music tokens), the same
model as an int4 pack-quantized folder (compressed-tensors layout), a DiT folder (flow transformer with refiner rows,
caption and lyrics towers, silence latents, tokenizer) and the audio decoder in its channel-last stored layout.

The tiny language model's token table is built so the chains are short and deterministic in outline: every token row
carries a shared direction, `</think>` four times as much (the plan closes after each forced field), the two end tokens
negative (the music stage runs to its length). Chains: a streamed song (two windows: 0-256, then 0-300 continuing the
first), a song from a given score rendered whole, its re-render with another seed and sampler, the score check, and a
short song on the int4 folder at loop depth 1. Dry loads: the tiny files and every captured header (lm, lm-int8,
lm-int4, lm-fp8, lm-mxfp8, the loop weights, the DiT, the decoder).
"""

from __future__ import annotations

import json
from pathlib import Path

NAME = "ace_flash"
PLUGIN = "python/plugins/graft-music"
MODEL_FOLDER = "diffusion_models"
EXAMPLES: list[str] = []
DRY = ("decoder",)  # the language model and the DiT are folders: their tiny files are proven by the chains
SR = 48000
VOCAB = 280845
H = 32

LM_TEXT = dict(hidden_size=H, intermediate_size=64, num_hidden_layers=24, num_attention_heads=2, num_key_value_heads=1, head_dim=16,
               linear_num_key_heads=2, linear_num_value_heads=2, linear_key_head_dim=8, linear_value_head_dim=8,
               linear_conv_kernel_dim=4, full_attention_interval=4, rms_norm_eps=1e-6, vocab_size=VOCAB, tie_word_embeddings=True,
               attn_output_gate=True, hidden_act="silu", max_position_embeddings=32768, model_type="qwen3_5_text",
               rope_parameters={"rope_type": "default", "rope_theta": 10000000, "partial_rotary_factor": 0.25,
                                "mrope_section": [1, 1, 0], "mrope_interleaved": True})
# The DiT's refiner reads its 16 rows with every layer's query: heads x head width must equal the width.
DIT_TOWER = dict(hidden_size=H, intermediate_size=64, num_hidden_layers=24, num_attention_heads=2, num_key_value_heads=1, head_dim=16,
                 linear_num_key_heads=4, linear_num_value_heads=4, linear_key_head_dim=8, linear_value_head_dim=8,
                 linear_conv_kernel_dim=4, max_position_embeddings=32768, rms_norm_eps=1e-6,
                 rope_parameters={"type": "default", "rope_theta": 10000000.0, "partial_rotary_factor": 0.25})
TEXT_TOWER = dict(LM_TEXT, hidden_size=16, intermediate_size=32, head_dim=8, linear_key_head_dim=8, linear_value_head_dim=8,
                  vocab_size=512)
SPECIALS = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<think>", "</think>"]
SECONDS = 12
SCORE = 'X:1\nM:4/4\nL:1/8\nQ:1/4=120\nK:C\n"C" CDEF GABc | "G" BAGF EDC2 | "Am" A4 E4 | "F" F2 A2 c4 |'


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


def _tokenizer(path: Path, music: bool) -> dict[str, int]:
    """Byte-level BPE without merges (an exact round trip of any text), the specials, then the music tokens."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from tokenizers.pre_tokenizers import ByteLevel

    alphabet = ByteLevel.alphabet()
    vocab = {c: i for i, c in enumerate(sorted(alphabet))}
    tok = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
    tok.decoder = decoders.ByteLevel()
    tok.add_special_tokens(SPECIALS + ([f"<|{i:05d}|>" for i in range(32768)] if music else []))
    path.parent.mkdir(parents=True, exist_ok=True)
    tok.save(str(path))
    return {t: tok.token_to_id(t) for t in SPECIALS}


def _lm_folder(folder: Path, seed: int) -> tuple[Path, dict]:
    import torch
    from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

    from graft_core_dev.tiny import writers

    ids = _tokenizer(folder / "tokenizer.json", music=True)
    cfg = Qwen3_5TextConfig(**LM_TEXT)
    torch.manual_seed(seed)
    model = _jitter(Qwen3_5ForCausalLM(cfg), seed, 0.02)
    gen = torch.Generator().manual_seed(seed + 100)
    u = torch.randn(H, generator=gen)
    u = u / u.norm()
    amount = torch.ones(VOCAB)
    amount[ids["</think>"]] = 4.0
    amount[ids["<|endoftext|>"]] = -2.0
    amount[ids["<|im_end|>"]] = -2.0
    with torch.no_grad():
        model.model.embed_tokens.weight.copy_(amount[:, None] * u[None] * 3.0 + 0.1 * torch.randn(VOCAB, H, generator=gen))
        for name, p in model.named_parameters():
            if name.endswith(("o_proj.weight", "out_proj.weight", "down_proj.weight")):
                p.mul_(0.1)
    state = {"model.language_model." + k.removeprefix("model."): v for k, v in model.state_dict().items() if k != "lm_head.weight"}
    (folder / "config.json").write_text(json.dumps({"architectures": ["Qwen3_5ForConditionalGeneration"], "model_type": "qwen3_5",
                                                    "text_config": {**LM_TEXT, "layer_types": cfg.layer_types}}), encoding="utf-8")
    writers.write_safetensors(folder / "model.safetensors", state, dtype=torch.bfloat16)
    loop = {"projection.weight": torch.eye(H), "log_a": torch.full((H,), 3.0), "dt_bias": torch.zeros(H)}
    writers.write_safetensors(folder / "loop" / "weights.safetensors", loop, dtype=torch.bfloat16)
    (folder / "loop" / "config.json").write_text(json.dumps({"layout": [8, 8, 8], "depth": 2, "injection": "orthoinj",
                                                             "ortho_eps": 1e-6}), encoding="utf-8")
    return folder, state


def _int4_folder(folder: Path, src: Path, state: dict) -> Path:
    """The tiny model as compressed-tensors pack-quantized int4 (asymmetric, group 32, int8 zero points)."""
    import shutil

    import torch

    from graft_core_dev.tiny import writers
    from graft_core.components.quant.compressed import pack_int32

    out = {}
    for k, v in state.items():
        lin = k.endswith(".weight") and ".layers." in k and v.ndim == 2 and k.rsplit(".", 2)[-2] in (
            "q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj",
            "gate_proj", "up_proj", "down_proj")
        if not lin:
            out[k] = v
            continue
        w = v.float()
        n, kk = w.shape
        gs = 32 if kk % 32 == 0 else 16  # the release's group is 32; the tiny value heads are 16 wide
        g = w.reshape(n, kk // gs, gs)
        lo, hi = g.amin(-1).clamp(max=0), g.amax(-1).clamp(min=0)
        scale = ((hi - lo) / 15).clamp(min=1e-8)
        zero = torch.round(-8 - lo / scale).clamp(-8, 7)
        q = torch.clamp(torch.round(g / scale[..., None] + zero[..., None]), -8, 7).to(torch.int8).reshape(n, kk)
        base = k.removesuffix(".weight")
        out[base + ".weight_packed"] = pack_int32(q, 4)
        out[base + ".weight_scale"] = scale.to(torch.bfloat16)
        out[base + ".weight_zero_point"] = pack_int32(zero.to(torch.int8), 4, dim=0)
        out[base + ".weight_shape"] = torch.tensor([n, kk])
    folder.mkdir(parents=True, exist_ok=True)
    writers.write_safetensors(folder / "model.safetensors", out)
    cfg = json.loads((src / "config.json").read_text(encoding="utf-8"))
    cfg["quantization_config"] = {"quant_method": "compressed-tensors", "format": "pack-quantized", "config_groups": {"group_0": {
        "format": "pack-quantized", "targets": ["Linear"], "weights": {"num_bits": 4, "group_size": 32, "strategy": "group",
                                                                          "symmetric": False, "type": "int"}}}}
    (folder / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    shutil.copytree(src / "loop", folder / "loop", dirs_exist_ok=True)
    shutil.copy2(src / "tokenizer.json", folder / "tokenizer.json")
    return folder


def _dit_folder(folder: Path, seed: int) -> Path:
    import torch

    from graft_core_dev.tiny import writers
    from graft_music.ace_flash.dit import FlashDiT

    _tokenizer(folder / "tokenizer" / "tokenizer.json", music=False)
    cfg = {"patch_size": 1, "tower": DIT_TOWER, "text_tower": TEXT_TOWER, "sampler": {"shift": 1.0}}
    torch.manual_seed(seed)
    net = _jitter(FlashDiT(cfg, 512, music_vocab=32768, music_width=8, time_rows=4096, silence_frames=900), seed)
    with torch.no_grad():
        net.silence_latents.copy_(torch.randn(1, 900, 128, generator=torch.Generator().manual_seed(seed)) * 0.2)
        for layer in net.model.transformer.layers[18:]:
            layer.refiner_key.normal_(0, 0.5)
            layer.refiner_value.normal_(0, 0.5)
            layer.refiner_scale.fill_(0.3)
    state = {}
    for k, v in net.state_dict().items():
        for enc in ("prompt_encoder", "lyrics_encoder"):
            if k == f"{enc}.tower.norm.weight":
                k = f"{enc}.norm.weight"
            elif k.startswith(f"{enc}.tower."):
                k = f"{enc}.transformer." + k[len(enc) + 7:]
        if k == "model.transformer.norm.weight":
            k = "model.final_norm.weight"
        state[k] = v.float() if k.endswith(("refiner_scale", "silence_latents")) else v.to(torch.bfloat16)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    writers.write_safetensors(folder / "weights.safetensors", state)
    return folder


def _decoder_file(folder: Path, seed: int) -> Path:
    import torch
    from torch import nn

    from graft_core_dev.tiny import writers
    from graft_music.ace_flash.decoder import SpecDecoder

    torch.manual_seed(seed)
    net = SpecDecoder(c0=4)
    with torch.no_grad():
        for m in net.modules():
            if isinstance(m, (nn.Conv1d, nn.Conv2d, nn.ConvTranspose2d)):
                m.weight.mul_(0.5)
    state = net.state_dict()
    for name, m in net.named_modules():
        if isinstance(m, (nn.Conv1d, nn.Conv2d, nn.ConvTranspose2d)):
            w = state[name + ".weight"]
            if isinstance(m, nn.ConvTranspose2d):
                w = w.permute(1, 2, 3, 0)
            elif w.shape[2:] in ((1,), (1, 1)):
                w = w.reshape(w.shape[0], w.shape[1])
            else:
                w = w.permute(0, 2, 3, 1)
            state[name + ".weight"] = w.contiguous()
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "config.json").write_text(json.dumps({"width": 4, "latent_channels": 128, "fft_size": 4096, "hop_size": 480}),
                                        encoding="utf-8")
    return writers.write_safetensors(folder / "weights.safetensors", state, dtype=torch.float32)


def write(root: Path, seed: int, repo: Path) -> dict[str, Path]:
    _plugin_src(repo)
    lm, state = _lm_folder(root / "tiny-ace-flash" / "lm", seed)
    return {"lm": lm, "lm_int4": _int4_folder(root / "tiny-ace-flash" / "lm-int4", lm, state),
            "dit": _dit_folder(root / "tiny-ace-flash" / "dit", seed + 1),
            "decoder": _decoder_file(root / "tiny-ace-flash" / "decoder", seed + 2)}


def _ref(path: Path, kind: str, folder: bool) -> dict:
    return {"path": str(path), "name": path.name, "kind": kind, "arch": "ace_flash", **({"folder": True} if folder else {})}


def chains(files: dict[str, Path]) -> dict[str, list[dict]]:
    def loaders(lm: str = "lm", depth: str = "2") -> list[dict]:
        return [
            {"id": "lm", "node": "LoadAceFlashLM", "inputs": {"lm": _ref(files[lm], "llm", True), "loop_depth": depth, "dtype": "fp32"}},
            {"id": "dit", "node": "LoadAceFlashModel", "inputs": {"folder": _ref(files["dit"], "diffusion_model", True), "dtype": "fp32"}},
            {"id": "dec", "node": "LoadAceFlashDecoder", "inputs": {"decoder": _ref(files["decoder"], "vae", False), "dtype": "fp32"}},
        ]

    def gen(id_: str, **extra) -> dict:
        inputs = {"lm": {"$from": "lm.lm"}, "model": {"$from": "dit.model"}, "decoder": {"$from": "dec.decoder"},
                  "caption": "bright synth pop, female voice", "lyrics": "[Verse]\nla la la\n[Chorus]\noh oh", "write_score": False,
                  "bpm": 120, "keyscale": "A minor", "time_signature": "4", "duration": float(SECONDS), "seed": 1, "steps": 2}
        inputs.update(extra)
        return {"id": id_, "node": "AceFlashGenerate", "inputs": inputs}

    song = [*loaders(), gen("gen")]
    score = [*loaders(), gen("gen", score=SCORE, write_score=True, bpm=0, keyscale="", time_signature="auto", duration=6.0, seed=2,
                             steps=1, sampler="euler", streaming=False),
             {"id": "render", "node": "AceFlashRender", "inputs": {"model": {"$from": "dit.model"}, "decoder": {"$from": "dec.decoder"},
                                                                   "song": {"$from": "gen.song"}, "seed": 3, "steps": 1,
                                                                   "sampler": "ab3"}},
             {"id": "check", "node": "AceFlashCheckScore", "inputs": {"score": SCORE + "\n| C2"}}]
    int4 = [*loaders("lm_int4", "1"), gen("gen", duration=4.0, seed=4, redo="12")]
    return {"song": song, "score": score, "int4": int4}


SHAPES = {
    "song": {"gen.audio": (1, 2, SECONDS * SR), "gen.latent": (1, 128, SECONDS * 25)},
    "score": {"gen.audio": (1, 2, 6 * SR), "render.audio": (1, 2, 6 * SR)},
    "int4": {"gen.audio": (1, 2, 4 * SR)},
}
DIFFERENT = [("score", "gen.audio", "score", "render.audio"), ("song", "gen.audio", "int4", "gen.audio")]


# ---------------------------------------------------------------------------------------------- dry loads


def _lm_dry(shapes: dict[str, tuple[int, ...]]):
    import torch

    from graft_core_dev.tiny.dry import DryReport
    from graft_music.ace_flash import lm as L

    model, _ = L.build(L.read_config(Path("/nonexistent")), 2, epsilon=1e-6)
    layout = model.loop_layout
    canonical = {p: layout.index(p) for p in layout}
    keep = set(canonical.values())
    want = {}
    for k, t in model.state_dict().items():
        parts = k.split(".")
        if k == "lm_head.weight" or (len(parts) > 2 and parts[1] == "layers" and int(parts[2]) not in keep):
            continue
        want[k] = tuple(t.shape)
    named: dict[str, tuple[int, ...]] = {}
    for k, s in shapes.items():
        key = L.map_key(k, canonical)
        if key is None:
            continue
        base, _, leaf = key.rpartition(".")
        if leaf == "weight_packed":
            groups = shapes[k.rsplit(".", 1)[0] + ".weight_scale"][1]
            named[base + ".weight"] = (s[0], groups * 32)
        elif leaf in ("weight_scale", "weight_shape", "weight_zero_point", "input_scale"):
            continue
        else:
            named[key] = s
    report = DryReport()
    report.missing = sorted(set(want) - set(named))
    report.unexpected = sorted(set(named) - set(want))
    report.mismatched = sorted(f"{k}: file {named[k]}, network {want[k]}" for k in set(want) & set(named) if named[k] != want[k])
    del torch
    return report


def dry(header: dict):
    import torch

    from graft_core_dev.tiny.dry import DryReport, dry_load
    from graft_music.ace_flash import decoder as D, loader

    shapes = {k: tuple(v.shape) for k, v in header.items()}
    if "model.language_model.embed_tokens.weight" in shapes:
        if shapes["model.language_model.embed_tokens.weight"][1] != 2048:
            return DryReport()  # the tiny folder: proven by its chains
        return _lm_dry(shapes)
    if set(shapes) == {"projection.weight", "log_a", "dt_bias"}:
        w = shapes["projection.weight"]
        ok = w[0] == w[1] == shapes["log_a"][0] == shapes["dt_bias"][0]
        return DryReport() if ok else DryReport(error=f"loop weights of mismatched widths {shapes}")
    if "model.embeddings.ace_music_token_embed.weight" in shapes:
        cfg = json.loads((loader.CONFIGS / "dit.json").read_text(encoding="utf-8"))
        if shapes["model.proj_in.weight"][0] != cfg["tower"]["hidden_size"]:
            cfg = None
        if cfg is None:
            return DryReport()  # the tiny folder: its own config, proven by the chains
        return dry_load(header, lambda s: loader.build_dit(cfg, s), lambda s: {loader.dit_key(k): v for k, v in s.items()})
    if "bottleneck_block.conv1.weight" in shapes:
        width = shapes["output_conv.weight"][3]
        with torch.device("meta"):
            want = D.stored_shapes(D.SpecDecoder(c0=width))
        report = DryReport()
        report.missing = sorted(set(want) - set(shapes))
        report.unexpected = sorted(set(shapes) - set(want))
        report.mismatched = sorted(f"{k}: file {shapes[k]}, network {want[k]}" for k in set(want) & set(shapes) if shapes[k] != want[k])
        return report
    return DryReport(error="not an ACE Music V1 Flash language model, loop, DiT or decoder layout")
