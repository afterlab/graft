"""Loading the three ACE Music V1 Flash parts: the language-model folder (any precision, the loop weights and the
tokenizer), the DiT folder (its config, weights and text tokenizer) and the audio decoder file."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import graft as g
import torch

LM_LOADER = "graft_music.ace_flash_lm"
DIT_LOADER = "graft_music.ace_flash_dit"
DECODER_LOADER = "graft_music.ace_flash_decoder"
VAE_ID = "ace_flash_decoder"
CONFIGS = Path(__file__).parent / "configs"
DTYPES = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}


def _weights(folder: Path, name: str) -> list[Path]:
    files = [folder / name] if (folder / name).is_file() else sorted(folder.glob("*.safetensors"))
    if not files:
        raise g.ModelLoadError(f"{folder.name}: no {name}")
    return files


def _read(files: list[Path]) -> dict[str, torch.Tensor]:
    from safetensors import safe_open

    out: dict[str, torch.Tensor] = {}
    for f in files:
        with safe_open(str(f), framework="pt", device="cpu") as fh:
            for k in fh.keys():
                out[k] = fh.get_tensor(k)
    return out


def tokenizer(path: Path):
    from tokenizers import Tokenizer

    if not path.is_file():
        raise g.ModelLoadError(f"missing tokenizer file {path.parent.name}/{path.name}")
    return Tokenizer.from_file(str(path))


def config(folder: Path, name: str) -> dict[str, Any]:
    path = folder / "config.json"
    return json.loads((path if path.is_file() else CONFIGS / name).read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------------------------- language model


def lm_state(raw: dict[str, Any], cfg: dict[str, Any], layout: tuple[int, ...]) -> dict[str, Any]:
    from graft_core.components.quant.compressed import compressed_tensors_state
    from graft_music.ace_flash import lm as L, quant

    canonical = {p: layout.index(p) for p in layout}
    state = {}
    for k, v in raw.items():
        key = L.map_key(k, canonical)
        if key is not None:
            state[key] = v
    scheme = quant.scheme(cfg)
    return state if scheme is None else compressed_tensors_state(state, scheme)


@g.model_loader(LM_LOADER)
def load_lm(descriptor: dict[str, Any]):
    from graft_music.ace_flash import lm as L, quant

    folder = Path(descriptor["path"])
    dtype = DTYPES.get(str(descriptor.get("dtype")), torch.bfloat16)
    depth = int(descriptor.get("depth", 2))
    cfg = L.read_config(folder)
    model, tcfg = L.build(cfg, depth, epsilon=L.loop_epsilon(folder))
    state = lm_state(_read(_weights(folder, "model.safetensors")), cfg, model.loop_layout)
    loop_file = folder / "loop" / "weights.safetensors"
    if not loop_file.is_file():
        raise g.ModelLoadError(f"{folder.name}: missing loop/weights.safetensors (the loop injection)")
    try:
        net = L.finish(model, tcfg, state, _read([loop_file]), dtype=dtype)
    except ValueError as err:
        raise g.ModelLoadError(f"{descriptor.get('name', folder.name)}: {err}") from err
    return L.FlashLM(net, tcfg, tokenizer(folder / "tokenizer.json"), depth, quant.precision(cfg))


# ---------------------------------------------------------------------------------------------- DiT


def dit_key(name: str) -> str:
    for enc in ("prompt_encoder", "lyrics_encoder"):
        if name.startswith(enc + ".transformer."):
            return enc + ".tower." + name[len(enc) + len(".transformer."):]
        if name == enc + ".norm.weight":
            return enc + ".tower.norm.weight"
    if name == "model.final_norm.weight":
        return "model.transformer.norm.weight"
    return name


def dit_shapes(shapes: dict[str, tuple[int, ...]]) -> dict[str, int]:
    return {"vocab": shapes["prompt_encoder.embed_tokens.weight"][0],
            "music_vocab": shapes["model.embeddings.ace_music_token_embed.weight"][0],
            "music_width": shapes["model.embeddings.ace_music_token_embed.weight"][1],
            "time_rows": shapes["model.embeddings.time_embed.weight"][0],
            "silence_frames": shapes["silence_latents"][1]}


def build_dit(cfg: dict[str, Any], shapes: dict[str, tuple[int, ...]]):
    from graft_music.ace_flash.dit import FlashDiT

    return FlashDiT(cfg, **dit_shapes(shapes))


KEEP_FP32 = re.compile(r"(silence_latents|refiner_scale)$")


@g.model_loader(DIT_LOADER)
def load_dit(descriptor: dict[str, Any]):
    from graft_music.ace_flash.dit import Tower

    folder = Path(descriptor["path"])
    dtype = DTYPES.get(str(descriptor.get("dtype")), torch.bfloat16)
    cfg = config(folder, "dit.json")
    if int(cfg.get("patch_size", 1)) != 1:
        raise g.ModelLoadError(f"{folder.name}: ACE Music Flash needs a patch-size-one DiT")
    raw = _read(_weights(folder, "weights.safetensors"))
    state = {dit_key(k): (v.to(dtype) if v.is_floating_point() and not KEEP_FP32.search(k) else v) for k, v in raw.items()}
    with torch.device("meta"):
        net = build_dit(cfg, {k: tuple(v.shape) for k, v in raw.items()})
    try:
        net.load_state_dict(state, strict=True, assign=True)
    except RuntimeError as err:
        raise g.ModelLoadError(f"{descriptor.get('name', folder.name)}: not an ACE Music Flash DiT layout ({err})") from err
    for mod in net.modules():
        if isinstance(mod, Tower):
            mod.rotary = type(mod.rotary)(mod.rotary.config)
    net.tokenizer = tokenizer(folder / "tokenizer" / "tokenizer.json")
    return net.eval().requires_grad_(False)


# ---------------------------------------------------------------------------------------------- decoder


@g.model_loader(DECODER_LOADER)
def load_decoder(descriptor: dict[str, Any]):
    from graft_music.ace_flash import decoder as D

    path = Path(descriptor["path"])
    dtype = DTYPES.get(str(descriptor.get("dtype")), torch.float32)
    cfg = config(path.parent, "decoder.json") if (path.parent / "config.json").is_file() else json.loads(
        (CONFIGS / "decoder.json").read_text(encoding="utf-8"))
    if "width" not in cfg:
        cfg = json.loads((CONFIGS / "decoder.json").read_text(encoding="utf-8"))
    with torch.device("meta"):
        net = D.SpecDecoder(c0=int(cfg.get("width", D.WIDTH)), d=int(cfg.get("latent_channels", D.LATENT)))
    state = D.convert_state(_read([path]), net)
    try:
        net.load_state_dict(state, strict=True, assign=True)
    except RuntimeError as err:
        raise g.ModelLoadError(f"{descriptor.get('name', path.name)}: not the ACE Music Flash audio decoder ({err})") from err
    return D.AudioDecoder(net.to(dtype).eval().requires_grad_(False))
