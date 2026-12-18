"""Load a Qwen3-TTS model folder: the talker (and, for Base, the speaker encoder) from model.safetensors, the speech tokenizer from
speech_tokenizer/model.safetensors (decoder by hand, encoder as transformers' Mimi), the Qwen2 BPE tokenizer."""

from __future__ import annotations

import logging
from pathlib import Path

import torch
from safetensors.torch import load_file
from torch import nn

from .config import CodecConfig, ModelConfig
from .net import SpeakerEncoder, SpeechDecoder, Talker

log = logging.getLogger(__name__)

FILES = ["config.json", "model.safetensors", "vocab.json", "merges.txt", "tokenizer_config.json",
         "speech_tokenizer/config.json", "speech_tokenizer/model.safetensors"]
KINDS = {"base": "Base", "custom_voice": "CustomVoice", "voice_design": "VoiceDesign"}


class Qwen3TTSError(ValueError):
    """A problem the user can fix (missing file, unsupported folder, bad input)."""


def check_folder(folder: Path) -> ModelConfig:
    missing = [f for f in FILES if not (folder / f).is_file()]
    if missing:
        raise Qwen3TTSError("this is not a complete Qwen3-TTS folder, missing: " + ", ".join(missing))
    cfg = ModelConfig.load(folder)
    if cfg.raw.get("tokenizer_type") != "qwen3_tts_tokenizer_12hz":
        raise Qwen3TTSError("only the 12 Hz Qwen3-TTS models are supported (tokenizer_type qwen3_tts_tokenizer_12hz)")
    return cfg


def mimi_key(key: str) -> str | None:
    """A speech-tokenizer checkpoint key ("encoder.<mimi key>") to the key in transformers' MimiModel, None for the decoder side."""
    if not key.startswith("encoder."):
        return None
    k = key[len("encoder."):]
    if k.startswith("encoder."):
        return "encoder.encoder_seanet." + k[len("encoder."):]
    if k.startswith(("encoder_transformer.", "downsample.")):
        return "encoder." + k
    return k  # quantizer.*


def build_mimi(cc: CodecConfig) -> nn.Module:
    from transformers import MimiConfig, MimiModel

    cfg = {k: v for k, v in cc.encoder.items() if k not in ("dtype", "transformers_version", "_frame_rate")}
    mimi = MimiModel(MimiConfig(**cfg))
    del mimi.decoder  # only the encoder half is used
    return mimi.eval()


class Bundle(nn.Module):
    """The networks of one Qwen3-TTS folder; the text tokenizer and configs are plain attributes."""

    def __init__(self, cfg: ModelConfig, codec: CodecConfig, talker: Talker, speaker: SpeakerEncoder | None, decoder: SpeechDecoder,
                 mimi: nn.Module, tokenizer):
        super().__init__()
        self.cfg, self.codec, self.tokenizer = cfg, codec, tokenizer
        self.talker, self.speaker_encoder, self.decoder, self.mimi = talker, speaker, decoder, mimi

    @property
    def device(self) -> torch.device:
        return self.talker.codec_head.weight.device

    @property
    def dtype(self) -> torch.dtype:
        return self.talker.codec_head.weight.dtype


def load_tokenizer(folder: Path):
    from transformers import Qwen2Tokenizer

    # the folder's tokenizer_config.json asks for Qwen2Tokenizer; going through AutoTokenizer would look up the unknown model_type
    return Qwen2Tokenizer.from_pretrained(str(folder), local_files_only=True)


def _assign(module: nn.Module, state: dict, what: str) -> None:
    result = module.load_state_dict(state, strict=False, assign=True)
    if result.missing_keys or result.unexpected_keys:
        raise Qwen3TTSError(f"{what}: {len(result.missing_keys)} missing and {len(result.unexpected_keys)} unexpected tensors "
                            f"(first: {(result.missing_keys + result.unexpected_keys)[:3]})")


def build(cfg: ModelConfig, codec: CodecConfig, tokenizer=None, *, meta: bool = True) -> Bundle:
    """The empty networks (on the meta device unless meta is False)."""
    ctx = torch.device("meta") if meta else torch.device("cpu")
    with ctx:
        talker = Talker(cfg)
        speaker = SpeakerEncoder(cfg.speaker_encoder) if cfg.speaker_encoder is not None else None
        decoder = SpeechDecoder(codec)
    return Bundle(cfg, codec, talker, speaker, decoder, build_mimi(codec), tokenizer)


def load_bundle(folder: Path) -> Bundle:
    folder = Path(folder)
    cfg = check_folder(folder)
    codec = CodecConfig.load(folder)
    bundle = build(cfg, codec, load_tokenizer(folder))
    state = load_file(str(folder / "model.safetensors"))
    _assign(bundle.talker, {k[len("talker."):]: v for k, v in state.items() if k.startswith("talker.")}, "talker")
    if bundle.speaker_encoder is not None:
        _assign(bundle.speaker_encoder, {k[len("speaker_encoder."):]: v.float() for k, v in state.items() if k.startswith("speaker_encoder.")},
                "speaker encoder")
    del state
    tk = load_file(str(folder / "speech_tokenizer" / "model.safetensors"))
    _assign(bundle.decoder, {k[len("decoder."):]: v for k, v in tk.items() if k.startswith("decoder.")}, "speech decoder")
    mimi_state = {mimi_key(k): v for k, v in tk.items() if mimi_key(k) is not None}
    bundle.mimi.load_state_dict(mimi_state, strict=True)
    return bundle.eval().requires_grad_(False)
