"""CPU checks for the Qwen3-TTS port.

    python -m graft_tts_dev.qwen3tts_check [--tokenizer-folder <folder with vocab.json, merges.txt, tokenizer_config.json>] [--real]

Always: sampling filters, key mapping. With a tokenizer folder: tiny random-weight models of all three types (Base in-context and
x-vector, CustomVoice, VoiceDesign) run end to end: the stack equals transformers' Qwen3 layers, cached steps equal a full forward,
same seed same samples, streamed chunks add up, cancel stops within a frame. With --real as well: the real checkpoint headers of the
five released models and the speech tokenizer are read by HTTP range (no weights) and compared with the networks, tensor by tensor."""

from __future__ import annotations

import argparse
import json
import struct
import urllib.request
from pathlib import Path

import torch

from graft_tts.qwen3tts import loader, net, pipeline
from graft_tts.qwen3tts.config import CodecConfig, ModelConfig


def check(ok: bool, what: str) -> None:
    print(("ok   " if ok else "FAIL ") + what)
    if not ok:
        raise SystemExit(1)


def logic() -> None:
    g = torch.Generator().manual_seed(0)
    logits = torch.tensor([[4.0, 3.0, 2.0, 1.0, 0.0]])
    seen = {int(pipeline.process_and_sample(logits, do_sample=True, temperature=1.0, top_k=2, top_p=1.0, generator=g)) for _ in range(60)}
    check(seen <= {0, 1} and len(seen) == 2, f"top_k 2 samples only the two best tokens ({sorted(seen)})")
    seen = {int(pipeline.process_and_sample(logits, do_sample=True, temperature=1.0, top_k=0, top_p=0.7, generator=g)) for _ in range(60)}
    check(seen <= {0, 1}, f"top_p 0.7 keeps the nucleus of tokens 0 and 1 ({sorted(seen)})")
    check(int(pipeline.process_and_sample(logits, do_sample=False, temperature=1.0, top_k=0, top_p=1.0, generator=None)) == 0, "greedy is argmax")
    keys = {
        "encoder.encoder.layers.0.conv.weight": "encoder.encoder_seanet.layers.0.conv.weight",
        "encoder.encoder_transformer.layers.0.mlp.fc1.weight": "encoder.encoder_transformer.layers.0.mlp.fc1.weight",
        "encoder.downsample.conv.weight": "encoder.downsample.conv.weight",
        "encoder.quantizer.semantic_residual_vector_quantizer.input_proj.weight": "quantizer.semantic_residual_vector_quantizer.input_proj.weight",
    }
    check(all(loader.mimi_key(k) == v for k, v in keys.items()) and loader.mimi_key("decoder.pre_conv.conv.weight") is None, "Mimi key mapping")


# ---------------------------------------------------------------- tiny models

def tiny_config(kind: str) -> dict:
    talker = {"hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 2, "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 16,
              "rms_norm_eps": 1e-6, "rope_theta": 1e6, "vocab_size": 3072, "text_vocab_size": 151936, "text_hidden_size": 32, "num_code_groups": 16,
              "codec_bos_id": 2149, "codec_eos_token_id": 2150, "codec_think_id": 2154, "codec_nothink_id": 2155, "codec_think_bos_id": 2156,
              "codec_think_eos_id": 2157, "codec_pad_id": 2148,
              "codec_language_id": {"english": 2050, "chinese": 2055, "beijing_dialect": 2074},
              "spk_id": {"ryan": 3061, "dylan": 2878} if kind == "custom_voice" else {},
              "spk_is_dialect": {"ryan": False, "dylan": "beijing_dialect"} if kind == "custom_voice" else {},
              "code_predictor_config": {"hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 1, "num_attention_heads": 2,
                                        "num_key_value_heads": 1, "head_dim": 16, "rms_norm_eps": 1e-6, "rope_theta": 1e6, "vocab_size": 2048}}
    d = {"tts_model_type": kind, "tts_model_size": "tiny", "tts_bos_token_id": 151672, "tts_eos_token_id": 151673, "tts_pad_token_id": 151671,
         "tokenizer_type": "qwen3_tts_tokenizer_12hz", "talker_config": talker}
    if kind == "base":
        d["speaker_encoder_config"] = {"enc_dim": 32, "sample_rate": 24000}
    return d


def tiny_codec() -> dict:
    return {"output_sample_rate": 24000, "encoder_valid_num_quantizers": 16,
            "decoder_config": {"num_quantizers": 16, "codebook_size": 2048, "codebook_dim": 16, "latent_dim": 32, "decoder_dim": 64, "hidden_size": 32,
                               "intermediate_size": 64, "num_hidden_layers": 1, "num_attention_heads": 2, "num_key_value_heads": 2, "head_dim": 16,
                               "rms_norm_eps": 1e-5, "rope_theta": 10000, "sliding_window": 6, "layer_scale_initial_scale": 0.01,
                               "upsample_rates": [8, 5, 4, 3], "upsampling_ratios": [2, 2], "num_semantic_quantizers": 1},
            "encoder_config": {"attention_bias": False, "attention_dropout": 0.0, "audio_channels": 1, "codebook_dim": 8, "codebook_size": 16,
                               "compress": 2, "dilation_growth_rate": 2, "head_dim": 16, "hidden_act": "gelu", "hidden_size": 32,
                               "intermediate_size": 64, "kernel_size": 7, "last_kernel_size": 3, "layer_scale_initial_scale": 0.01,
                               "max_position_embeddings": 8000, "norm_eps": 1e-5, "normalize": False, "num_attention_heads": 2, "num_filters": 4,
                               "num_hidden_layers": 1, "num_key_value_heads": 2, "num_quantizers": 16, "num_residual_layers": 1,
                               "num_semantic_quantizers": 1, "pad_mode": "constant", "residual_kernel_size": 3, "rope_theta": 10000.0,
                               "sampling_rate": 24000, "sliding_window": 250, "trim_right_ratio": 1.0, "upsample_groups": 32,
                               "upsampling_ratios": [8, 6, 5, 4], "use_cache": False, "use_causal_conv": True, "use_conv_shortcut": False,
                               "vector_quantization_hidden_dimension": 8}}


def tiny_bundle(kind: str, tokenizer) -> loader.Bundle:
    torch.manual_seed(1)
    b = loader.build(ModelConfig.read(tiny_config(kind)), CodecConfig.read(tiny_codec()), tokenizer, meta=False)
    for part in (b.talker, b.speaker_encoder, b.decoder, b.mimi):
        if part is None:
            continue
        for name, p in part.named_parameters():
            if p.dim() >= 2:
                p.data.normal_(0, 0.05)
            elif name.endswith("cluster_usage"):
                p.data.fill_(1.0)
    return b.eval().requires_grad_(False)


def tone(seconds: float, hz: float = 220.0) -> torch.Tensor:
    t = torch.arange(int(24000 * seconds)) / 24000
    return 0.3 * torch.sin(2 * torch.pi * hz * t) + 0.05 * torch.randn(t.shape, generator=torch.Generator().manual_seed(2))


def stack_equals_transformers() -> None:
    from transformers import Qwen3Config, Qwen3Model

    b = tiny_bundle("custom_voice", None)
    t = b.cfg.talker
    ref = Qwen3Model(Qwen3Config(vocab_size=8, hidden_size=t.hidden, intermediate_size=t.intermediate, num_hidden_layers=t.layers,
                                 num_attention_heads=t.heads, num_key_value_heads=t.kv_heads, head_dim=t.head_dim, rms_norm_eps=t.eps,
                                 rope_parameters={"rope_type": "default", "rope_theta": t.rope_theta}, max_position_embeddings=64,
                                 attention_bias=False, use_sliding_window=False, layer_types=["full_attention"] * t.layers)).eval()
    state = {k: v for k, v in b.talker.model.state_dict().items() if k.startswith(("layers.", "norm."))}
    missing = ref.load_state_dict(state, strict=False)
    check(not [k for k in missing.missing_keys if not k.startswith("embed_tokens")] and not missing.unexpected_keys, "layer names match transformers Qwen3")
    x = torch.randn(1, 9, t.hidden)
    with torch.no_grad():
        want = ref(inputs_embeds=x).last_hidden_state
        got = b.talker.model.run(x, None)
        check(torch.allclose(want, got, atol=1e-5), f"talker stack equals transformers Qwen3Model (max diff {(want - got).abs().max():.1e})")
        cache = net.KVCache(t.layers)
        steps = [b.talker.model.run(x[:, :5], cache)] + [b.talker.model.run(x[:, i : i + 1], cache) for i in range(5, 9)]
        cached = torch.cat(steps, dim=1)
        check(torch.allclose(cached, got, atol=1e-5), f"prefill + single-token steps equal one forward (max diff {(cached - got).abs().max():.1e})")


def end_to_end(folder: Path) -> None:
    tokenizer = loader.load_tokenizer(folder)
    s = pipeline.Sampling(max_new_tokens=14, sub_top_k=8, top_k=20)
    ref_wave = tone(4.0)
    for kind in ("base", "custom_voice", "voice_design"):
        b = tiny_bundle(kind, tokenizer)
        voice = None
        if kind == "base":
            voice = pipeline.make_voice(b, ref_wave, "A reference line.", x_vector_only=False)
            check(voice.ref_code.shape == (50, 16) and torch.isfinite(voice.spk_embedding.float()).all(), f"{kind}: reference voice, codes {tuple(voice.ref_code.shape)}")
            xv = pipeline.make_voice(b, ref_wave, "", x_vector_only=True)
            check(xv.ref_code is None, "base: x-vector only skips the codes and the transcript")
        kw = dict(language="english", speaker="ryan" if kind == "custom_voice" else "", instruct="calm and slow" if kind != "base" else "", voice=voice,
                  non_streaming=kind != "base", s=s, seed=7)
        wav = pipeline.speak(b, "Hello there, this is a test.", **kw)
        check(wav.dim() == 1 and bool(torch.isfinite(wav).all()) and wav.shape[0] > 0, f"{kind}: {wav.shape[0]} samples, finite")
        again = pipeline.speak(b, "Hello there, this is a test.", **kw)
        check(torch.equal(wav, again), f"{kind}: same seed, same samples")
        other = pipeline.speak(b, "Hello there, this is a test.", **{**kw, "seed": 8})
        check(not torch.equal(wav, other), f"{kind}: another seed differs")
        chunks: list[torch.Tensor] = []
        streamed = pipeline.speak(b, "Hello there, this is a test.", **kw, on_audio=chunks.append)
        total = sum(c.shape[0] for c in chunks)
        check(len(chunks) >= 1 and torch.equal(streamed, wav) and total == 14 * 1920, f"{kind}: {len(chunks)} streamed chunks add up to {total} samples, final unchanged")
        if kind == "base":
            kw2 = {**kw, "voice": xv, "non_streaming": False}
            check(pipeline.speak(b, "Short.", **kw2).shape[0] > 0, "base: x-vector only speaks")
            kw3 = {**kw, "non_streaming": True}
            check(pipeline.speak(b, "Short.", **kw3).shape[0] > 0, "base: in-context with text first speaks")
    # stop token, language, speaker and cancel
    b = tiny_bundle("custom_voice", tokenizer)
    count = {"n": 0}
    real = pipeline.process_and_sample

    def fake(logits, **k):
        if logits.shape[-1] == b.cfg.talker.vocab:
            count["n"] += 1
            if count["n"] == 6:
                return torch.tensor([[b.cfg.codec_eos]])
        return real(logits, **k)

    pipeline.process_and_sample = fake
    try:
        wav = pipeline.speak(b, "Stop early.", language="auto", speaker="dylan", instruct="", voice=None, non_streaming=True,
                             s=pipeline.Sampling(max_new_tokens=40), seed=1)
    finally:
        pipeline.process_and_sample = real
    check(wav.shape[0] == 5 * 1920, f"stop token ends the speech after 5 frames ({wav.shape[0] // 1920})")
    calls = {"n": 0}

    def cancel() -> None:
        calls["n"] += 1
        if calls["n"] > 3:
            raise KeyboardInterrupt

    try:
        pipeline.speak(b, "Cancel me.", language="english", speaker="ryan", instruct="", voice=None, non_streaming=True, s=s, seed=1, cancel=cancel)
        check(False, "cancel raised")
    except KeyboardInterrupt:
        check(calls["n"] == 4, "cancel stops within one frame")
    for bad, kw in (("unknown speaker", dict(speaker="nobody")), ("unsupported language", dict(language="klingon"))):
        try:
            pipeline.speak(b, "Hi there.", **{"language": "english", "speaker": "ryan", "instruct": "", "voice": None, "non_streaming": True, "s": s,
                                              "seed": 1, **kw})
            check(False, bad)
        except loader.Qwen3TTSError as exc:
            check(True, f"{bad}: {exc}")


# ---------------------------------------------------------------- real headers


def header(url: str) -> dict:
    def rng(a: int, z: int) -> bytes:
        return urllib.request.urlopen(urllib.request.Request(url, headers={"Range": f"bytes={a}-{z}"})).read()

    (n,) = struct.unpack("<Q", rng(0, 7))
    h = json.loads(rng(8, 8 + n - 1))
    h.pop("__metadata__", None)
    return h


def real_headers() -> None:
    base = "https://huggingface.co/Qwen/Qwen3-TTS-12Hz-"
    codec_cfg = None
    for name in ("0.6B-Base", "0.6B-CustomVoice", "1.7B-Base", "1.7B-CustomVoice", "1.7B-VoiceDesign"):
        cfg = ModelConfig.read(json.loads(urllib.request.urlopen(f"{base}{name}/resolve/main/config.json").read()))
        if codec_cfg is None:
            codec_cfg = CodecConfig.read(json.loads(urllib.request.urlopen(f"{base}{name}/resolve/main/speech_tokenizer/config.json").read()))
        b = loader.build(cfg, codec_cfg)
        want = {f"talker.{k}": v for k, v in b.talker.state_dict().items()}
        if b.speaker_encoder is not None:
            want.update({f"speaker_encoder.{k}": v for k, v in b.speaker_encoder.state_dict().items()})
        got = header(f"{base}{name}/resolve/main/model.safetensors")
        bad = [k for k in want if k not in got or list(want[k].shape) != got[k]["shape"]] + [k for k in got if k not in want]
        check(not bad, f"{name}: {len(want)} tensors, none missing, unexpected or with another shape {bad[:3]}")
    got = header(f"{base}0.6B-Base/resolve/main/speech_tokenizer/model.safetensors")
    b = loader.build(cfg, codec_cfg)
    want = {f"decoder.{k}": v for k, v in b.decoder.state_dict().items()}
    mimi = {k: v for k, v in b.mimi.state_dict().items()}
    mapped = {loader.mimi_key(k): v for k, v in got.items() if loader.mimi_key(k)}
    bad = [k for k in want if k not in got or list(want[k].shape) != got[k]["shape"]] + [k for k in got if k.startswith("decoder.") and k not in want]
    check(not bad, f"speech tokenizer decoder: {len(want)} tensors match {bad[:3]}")
    bad = [k for k in mimi if k not in mapped or list(mimi[k].shape) != mapped[k]["shape"]] + [k for k in mapped if k not in mimi]
    check(not bad, f"speech tokenizer encoder (Mimi): {len(mimi)} tensors match {bad[:3]}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer-folder", type=Path)
    ap.add_argument("--real", action="store_true")
    a = ap.parse_args()
    logic()
    stack_equals_transformers()
    if a.tokenizer_folder:
        end_to_end(a.tokenizer_folder)
    if a.real:
        real_headers()
    print("all ok")


if __name__ == "__main__":
    main()
