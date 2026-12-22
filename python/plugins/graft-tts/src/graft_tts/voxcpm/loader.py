"""Load a VoxCPM2 folder: config.json, model.safetensors (the language-model side), the AudioVAE (audiovae.safetensors, or audiovae.pth
read as plain tensors only) and the Llama tokenizer (tokenizer.json) with upstream's splitting of multi-character Chinese tokens."""

from __future__ import annotations

import pickle
from pathlib import Path

import torch
from safetensors.torch import load_file
from torch import nn

from .config import ModelConfig, VoxCPMError
from .net import VoxCPM2
from .vae import AudioVAE, fold_weight_norm

FILES = ["config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json"]
VAE_FILES = ["audiovae.safetensors", "audiovae.pth"]
CJK_FIRST, CJK_LAST, WORD_START = "\u4e00", "\u9fff", "\u2581"


def check_folder(folder: Path) -> ModelConfig:
    folder = Path(folder)
    missing = [f for f in FILES if not (folder / f).is_file()]
    if not any((folder / f).is_file() for f in VAE_FILES):
        missing.append(" or ".join(VAE_FILES))
    if missing:
        raise VoxCPMError("this is not a complete VoxCPM2 folder, missing: " + ", ".join(missing))
    return ModelConfig.load(folder)


def read_pth(path: Path) -> dict[str, torch.Tensor]:
    """A .pth state dict as plain tensors: torch.load with weights_only (no code from the file runs); anything else is refused."""
    try:
        data = torch.load(str(path), map_location="cpu", weights_only=True)
    except (pickle.UnpicklingError, RuntimeError, EOFError, ValueError) as exc:
        raise VoxCPMError(f"{path.name} is not a file of plain tensors, so Graft does not read it ({str(exc).splitlines()[0][:160]})") from None
    if isinstance(data, dict) and isinstance(data.get("state_dict"), dict):
        data = data["state_dict"]
    if not isinstance(data, dict) or not data or not all(isinstance(k, str) and isinstance(v, torch.Tensor) for k, v in data.items()):
        raise VoxCPMError(f"{path.name} does not hold a state dict of tensors")
    return data


def read_vae_state(folder: Path) -> dict[str, torch.Tensor]:
    st = folder / "audiovae.safetensors"
    state = load_file(str(st)) if st.is_file() else read_pth(folder / "audiovae.pth")
    return fold_weight_norm(state)


def _assign(module: nn.Module, state: dict, what: str) -> None:
    result = module.load_state_dict(state, strict=False, assign=True)
    if result.missing_keys or result.unexpected_keys:
        raise VoxCPMError(f"{what}: {len(result.missing_keys)} missing and {len(result.unexpected_keys)} unexpected tensors "
                          f"(first: {(result.missing_keys + result.unexpected_keys)[:3]})")


class Tokenizer:
    """upstream mask_multichar_chinese_tokens: the Llama tokenizer's pieces, a piece of two or more CJK characters split into one id
    per character; no BOS (the model is fed the pieces only)."""

    def __init__(self, base):
        self.base = base
        self.multichar = {t for t in base.get_vocab() if len(t) >= 2 and all(CJK_FIRST <= c <= CJK_LAST for c in t)}

    def pieces(self, text: str) -> list[str]:
        out: list[str] = []
        for piece in self.base.tokenize(text):
            clean = piece.replace(WORD_START, "")
            if clean in self.multichar:
                out.extend(clean)
            else:
                out.append(piece)
        return out

    def __call__(self, text: str) -> list[int]:
        return list(self.base.convert_tokens_to_ids(self.pieces(text)))


def load_tokenizer(folder: Path) -> Tokenizer:
    from transformers import LlamaTokenizerFast

    # the folder's tokenizer_config.json names a tokenizer class in a Python file of the repository; that file is not run
    return Tokenizer(LlamaTokenizerFast(tokenizer_file=str(Path(folder) / "tokenizer.json")))


class Bundle(nn.Module):
    """The networks of one VoxCPM2 folder: `model` in the compute dtype, `audio_vae` in float32; the tokenizer and config as attributes."""

    def __init__(self, cfg: ModelConfig, model: VoxCPM2, vae: AudioVAE, tokenizer, dtype: torch.dtype):
        super().__init__()
        self.cfg, self.tokenizer, self.dtype = cfg, tokenizer, dtype
        self.model, self.audio_vae = model, vae


def build(cfg: ModelConfig, tokenizer=None, *, dtype: torch.dtype = torch.float32, meta: bool = True) -> Bundle:
    """The empty networks (on the meta device unless meta is False, then with random weights in `dtype`, the VAE in float32)."""
    with torch.device("meta" if meta else "cpu"):
        model, vae = VoxCPM2(cfg), AudioVAE(cfg.vae)
    return Bundle(cfg, model if meta else model.to(dtype), vae, tokenizer, dtype)


def load_bundle(folder: Path, dtype: torch.dtype) -> Bundle:
    folder = Path(folder)
    cfg = check_folder(folder)
    bundle = build(cfg, load_tokenizer(folder), dtype=dtype)
    state = load_file(str(folder / "model.safetensors"))
    _assign(bundle.model, {k: v.to(dtype) for k, v in state.items()}, "model.safetensors")
    del state
    _assign(bundle.audio_vae, {k: v.float() if v.is_floating_point() else v for k, v in read_vae_state(folder).items()}, "AudioVAE")
    return bundle.eval().requires_grad_(False)
