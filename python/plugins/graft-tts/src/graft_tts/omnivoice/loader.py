"""Load an OmniVoice folder: config.json, model.safetensors (the Qwen3 stack and the audio embeddings and heads), tokenizer.json (Qwen's text
tokenizer with OmniVoice's control tokens) and audio_tokenizer/ (the Higgs audio tokenizer)."""

from __future__ import annotations

from pathlib import Path

import torch
from safetensors.torch import load_file
from tokenizers import Tokenizer
from torch import nn

from .codec import HiggsCodec, build_codec, load_codec
from .config import ModelConfig, OmniVoiceError
from .net import OmniVoice

FILES = ["config.json", "model.safetensors", "tokenizer.json", "audio_tokenizer/config.json", "audio_tokenizer/model.safetensors"]
CONTROL_TOKENS = ["<|denoise|>", "<|lang_start|>", "<|lang_end|>", "<|instruct_start|>", "<|instruct_end|>", "<|text_start|>", "<|text_end|>"]


def check_folder(folder: Path) -> ModelConfig:
    folder = Path(folder)
    missing = [f for f in FILES if not (folder / f).is_file()]
    if missing:
        raise OmniVoiceError("this is not a complete OmniVoice folder, missing: " + ", ".join(missing))
    return ModelConfig.load(folder)


class TextTokenizer:
    """Text to ids as the model's transformers tokenizer does (no special tokens added; the control tokens are recognised in the text)."""

    def __init__(self, tokenizer: Tokenizer):
        self.tokenizer = tokenizer

    def __call__(self, text: str) -> list[int]:
        return self.tokenizer.encode(text, add_special_tokens=False).ids


def load_tokenizer(folder: Path) -> TextTokenizer:
    tok = Tokenizer.from_file(str(Path(folder) / "tokenizer.json"))
    missing = [t for t in CONTROL_TOKENS if tok.token_to_id(t) is None]
    if missing:
        raise OmniVoiceError("tokenizer.json of this folder lacks OmniVoice's control tokens: " + ", ".join(missing))
    return TextTokenizer(tok)


class Bundle(nn.Module):
    """The networks of one OmniVoice folder: `net` in the compute dtype, `codec` (the audio tokenizer) in float32."""

    def __init__(self, cfg: ModelConfig, net: OmniVoice, codec: HiggsCodec, tokenizer, dtype: torch.dtype):
        super().__init__()
        self.cfg, self.tokenizer, self.dtype = cfg, tokenizer, dtype
        self.net, self.codec = net, codec


def build(cfg: ModelConfig, codec_cfg, tokenizer=None, *, dtype: torch.dtype = torch.float32, meta: bool = True) -> Bundle:
    """The empty networks (on the meta device unless meta is False, then with random weights in `dtype`, the codec in float32)."""
    with torch.device("meta" if meta else "cpu"):
        net = OmniVoice(cfg)
    return Bundle(cfg, net if meta else net.to(dtype), build_codec(codec_cfg, meta=meta), tokenizer, dtype)


def load_bundle(folder: Path, dtype: torch.dtype) -> Bundle:
    folder = Path(folder)
    cfg = check_folder(folder)
    codec = load_codec(folder / "audio_tokenizer")
    with torch.device("meta"):
        net = OmniVoice(cfg)
    state = {k: v.to(dtype) for k, v in load_file(str(folder / "model.safetensors")).items() if k != "codebook_layer_offsets"}
    result = net.load_state_dict(state, strict=False, assign=True)
    if result.missing_keys or result.unexpected_keys:
        raise OmniVoiceError(f"model.safetensors: {len(result.missing_keys)} missing and {len(result.unexpected_keys)} unexpected tensors "
                             f"(first: {(result.missing_keys + result.unexpected_keys)[:3]})")
    del state
    bundle = Bundle(cfg, net, codec, load_tokenizer(folder), dtype)
    return bundle.eval().requires_grad_(False)
