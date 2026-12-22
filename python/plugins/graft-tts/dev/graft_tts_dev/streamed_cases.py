"""The speech networks on tiny or cut-down random weights, for `graft_core_dev.streamed`: each runs as its node runs it."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from unittest import mock

import torch
from graft_core_dev.streamed import network

from graft_tts.chatterbox import pipeline as chatterbox
from graft_tts.cohere import pipeline as cohere_pipeline
from graft_tts.chatterbox.models.s3gen import S3Gen
from graft_tts.chatterbox.models.t3 import T3, llama_configs
from graft_tts.chatterbox.models.voice_encoder import VoiceEncoder
from graft_tts.kokoro.model import KModel
from graft_tts.qwen3tts import pipeline as qwen3
from graft_tts.voxcpm import loader as voxcpm_loader, pipeline as voxcpm
from graft_tts.voxcpm.config import ModelConfig as VoxCPMConfig
from graft_tts.omnivoice import loader as omnivoice_loader, pipeline as omnivoice
from graft_tts.omnivoice.config import ModelConfig as OmniVoiceConfig
from graft_tts_dev import chatterbox_check, cohere_tiny, kokoro_check, omnivoice_tiny, qwen3tts_check, voxcpm_tiny


def _tokens(text: str, **_kw: Any) -> Any:
    return SimpleNamespace(input_ids=torch.tensor([[ord(c) for c in text]]))


def _qwen3(kind: str) -> Any:
    def call(bundle: Any) -> torch.Tensor:
        voice = None if kind != "base" else qwen3.make_voice(bundle, qwen3tts_check.tone(2.0), "A line.", False)
        return qwen3.speak(bundle, "Hello.", language="english", speaker="ryan" if kind == "custom_voice" else "", instruct="", voice=voice,
                           non_streaming=kind != "base", s=qwen3.Sampling(max_new_tokens=3, sub_top_k=8, top_k=20), seed=7)

    return network(lambda: qwen3tts_check.tiny_bundle(kind, _tokens), call)


def _chatterbox(variant: str) -> Any:
    """Two layers of the language model; the voice encoder and the speech decoder have their real size."""
    def load() -> torch.nn.Module:
        short = {name: {**cfg, **{k: 2 for k in ("num_hidden_layers", "n_layer") if k in cfg}} for name, cfg in llama_configs.LLAMA_CONFIGS.items()}
        with mock.patch.dict(llama_configs.LLAMA_CONFIGS, short):
            t3 = T3(chatterbox.t3_config(variant))
        bundle = chatterbox.Bundle(variant, VoiceEncoder(), t3, S3Gen(meanflow=variant == "turbo"), chatterbox_check.StubTokenizer(variant == "turbo"))
        return bundle.eval().requires_grad_(False)

    def call(bundle: Any) -> torch.Tensor:
        voice = chatterbox.prepare_conditionals(bundle, chatterbox_check.speechlike(6.0, chatterbox.SAMPLE_RATE), exaggeration=0.5)
        with mock.patch.object(chatterbox, "MAX_SPEECH_TOKENS", 3):
            return chatterbox.synthesize(bundle, voice, "Hello.", language=None, exaggeration=0.5, cfg_weight=0.5, temperature=0.8, top_p=1.0,
                                         min_p=0.05, top_k=1000, repetition_penalty=1.2, seed=7)

    return network(load, call)


def _whisper() -> torch.nn.Module:
    from transformers import WhisperConfig, WhisperForConditionalGeneration

    cfg = WhisperConfig(vocab_size=64, d_model=32, encoder_layers=2, decoder_layers=2, encoder_attention_heads=2, decoder_attention_heads=2,
                        encoder_ffn_dim=64, decoder_ffn_dim=64, num_mel_bins=80, max_source_positions=50, max_target_positions=32,
                        decoder_start_token_id=1, bos_token_id=1, eos_token_id=2, pad_token_id=0, suppress_tokens=None, begin_suppress_tokens=None)
    return WhisperForConditionalGeneration(cfg).eval()


def _hear(model: Any) -> torch.Tensor:
    sound = torch.randn(1, 80, 100, generator=torch.Generator().manual_seed(1))
    return model.generate(sound.to("cuda"), max_new_tokens=4, do_sample=False)


def _cohere() -> torch.nn.Module:
    return cohere_tiny.tiny_model(len(cohere_tiny.SPECIALS) + 27, 28, len(cohere_tiny.SPECIALS))


def _transcribe(model: Any) -> tuple[torch.Tensor, ...]:
    """What the node runs: decoding, then the alignment heads' logits."""
    inputs = {"input_features": torch.randn(1, 400, cohere_tiny.MELS, generator=torch.Generator().manual_seed(1)).to("cuda"),
              "attention_mask": torch.ones(1, 400, dtype=torch.long, device="cuda")}
    sequences = model.generate(**inputs, decoder_input_ids=torch.tensor([[len(cohere_tiny.SPECIALS)]], device="cuda"), max_new_tokens=4, do_sample=False)
    logits = cohere_pipeline.alignment_logits(model, inputs)
    return sequences, logits.word_timestamp_logits, logits.word_boundary_logits


def _voxcpm2() -> torch.nn.Module:
    torch.manual_seed(0)
    bundle = voxcpm_loader.build(VoxCPMConfig.read(voxcpm_tiny.config()), _VoxTokens(), meta=False)
    for name, p in bundle.named_parameters():
        if p.dim() >= 2:
            p.data.normal_(0, 0.3)
    return bundle.eval().requires_grad_(False)


class _VoxTokens:
    def __call__(self, text: str) -> list[int]:
        return [ord(c) % 90 + 3 for c in text]


def _speak_voxcpm2(bundle: Any) -> torch.Tensor:
    """Clone with the transcript (every part runs: the VAE's encoder and decoder, both language models, the DiT), streamed."""
    clip = torch.randn(400, generator=torch.Generator().manual_seed(1)) * 0.1
    with mock.patch.object(voxcpm, "MAX_PATCHES", 4):
        return voxcpm.speak(bundle, "Hello.", reference=clip, reference_text="A line.", steps=3, seed=7, on_audio=lambda piece: None)


class _OmniTokens:
    def __call__(self, text: str) -> list[int]:
        return [ord(c) % 90 + 3 for c in text]


def _omnivoice() -> torch.nn.Module:
    from transformers.models.higgs_audio_v2_tokenizer.configuration_higgs_audio_v2_tokenizer import HiggsAudioV2TokenizerConfig

    torch.manual_seed(0)
    bundle = omnivoice_loader.build(OmniVoiceConfig.read(omnivoice_tiny.config()), HiggsAudioV2TokenizerConfig.from_dict(omnivoice_tiny.codec_config()),
                                    _OmniTokens(), meta=False)
    for p in bundle.parameters():
        if p.dim() >= 2:
            p.data.normal_(0, 0.2)
    return bundle.eval().requires_grad_(False)


def _speak_omnivoice(bundle: Any) -> torch.Tensor:
    """Clone with the transcript (every part runs: the audio tokenizer's encoder and decoder, the language model and its heads)."""
    clip = torch.randn(24000, generator=torch.Generator().manual_seed(1)) * 0.1
    wave = omnivoice.speak(bundle, "Hello.", reference=clip, reference_text="A line.", steps=2, seed=7)
    return torch.from_numpy(wave)


CASES = {
    "kokoro": network(lambda: KModel(kokoro_check.TINY).eval(), lambda m: kokoro_check.run(m, "abc de.", torch.randn(1, 256, generator=torch.Generator().manual_seed(1)), 1)),
    "qwen3_tts.base": _qwen3("base"), "qwen3_tts.custom_voice": _qwen3("custom_voice"),
    "chatterbox.english": _chatterbox("english"), "chatterbox.turbo": _chatterbox("turbo"),
    "whisper": network(_whisper, _hear),
    "cohere": network(_cohere, _transcribe),
    "voxcpm2": network(_voxcpm2, _speak_voxcpm2),
    "omnivoice": network(_omnivoice, _speak_omnivoice),
}
