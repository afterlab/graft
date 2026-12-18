"""CPU checks for the Chatterbox port.

    python -m graft_tts_dev.chatterbox_check [--perth DIR] [--headers DIR] [--folder DIR] [--skip-models]

Always: the Kaldi filterbank, loudness and trim helpers, text rules.
--perth: Perth's real weights from the perth-implicit model folder (watermark on and off, detector scores).
Unless --skip-models: the three variants built with random weights (real layer layout) and run end to end on a synthetic reference
(reference conditioning, T3 sampling of a few tokens, S3Gen decode, determinism per seed).
--headers: a folder of safetensors header JSON files named `<file>.json` (ve.safetensors.json, t3_cfg.safetensors.json ...), the
dry load: every key and shape of the networks against the file, zero missing and zero unexpected.
--folder: the same against the safetensors files of a real model folder (the header is read, the weights are not)."""

from __future__ import annotations

import argparse
import json
import struct
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from graft_tts.chatterbox import audio as cba
from graft_tts.chatterbox import pipeline as p
from graft_tts.chatterbox.models.s3gen import S3Gen
from graft_tts.chatterbox.models.t3 import T3
from graft_tts.chatterbox.models.voice_encoder import VoiceEncoder
from graft_tts.chatterbox.perth import PerthWatermarker


def check(ok: bool, what: str) -> None:
    print(("ok   " if ok else "FAIL ") + what, flush=True)
    if not ok:
        raise SystemExit(1)


def speechlike(seconds: float, sr: int, seed: int = 0) -> np.ndarray:
    """A harmonic voice-like signal (150 Hz pitch with vibrato, formant envelope, syllable gating) plus a little noise."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * sr)) / sr
    f0 = 150 * (1 + 0.05 * np.sin(2 * np.pi * 5 * t))
    phase = 2 * np.pi * np.cumsum(f0) / sr
    sig = sum(np.sin(k * phase) * np.exp(-((k * 150 - 700) / 500) ** 2) / k ** 0.5 + 0.5 * np.sin(k * phase) * np.exp(-((k * 150 - 2200) / 700) ** 2) / k ** 0.5
              for k in range(1, 30))
    gate = 0.5 * (1 + np.sin(2 * np.pi * 3.5 * t)) ** 0.5
    return (0.3 * sig * gate / max(1e-6, np.abs(sig).max()) + 0.003 * rng.standard_normal(len(t))).astype(np.float32)


def perth_checks(folder: Path) -> None:
    w = PerthWatermarker(folder)
    sr = 24000
    x = speechlike(6.0, sr)
    y = w.apply(x, sr)
    check(y.shape[0] <= x.shape[0] and x.shape[0] - y.shape[0] < 1000 and bool(np.isfinite(y).all()), f"perth: watermarked length {y.shape[0]} of {x.shape[0]} samples, finite")
    sn = 10 * np.log10(float((x[: len(y)] ** 2).sum() / max(1e-12, ((y - x[: len(y)]) ** 2).sum())))
    s_on, s_off = w.detect(y, sr), w.detect(x, sr)
    print(f"     detector score: watermarked {s_on:.3f}, unmarked {s_off:.3f}, signal to watermark ratio {sn:.1f} dB")
    check(s_on > 0.5 > s_off, "perth: the detector reads the watermark on a marked clip and not on the unmarked one")


def dsp_checks() -> None:
    sr = 16000
    t = np.arange(sr * 2) / sr
    check(abs(cba.integrated_loudness(0.1 * np.sin(2 * np.pi * 997 * t), sr) - (-23.0)) < 0.35, "loudness: a 997 Hz sine of amplitude 0.1 (-20 dBFS peak, -23 dB RMS) reads -23 LUFS")
    lead = np.concatenate([np.zeros(sr), 0.3 * np.sin(2 * np.pi * 300 * t), np.zeros(sr)]).astype(np.float32)
    trimmed = cba.trim_silence(lead, 20)
    check(2 * sr <= len(trimmed) <= 2 * sr + 2560, f"trim (frame resolution 512 samples, 2048 frame window): {len(lead)} samples with one second of silence at both ends keep {len(trimmed)}")
    fb = cba.kaldi_fbank(torch.from_numpy(0.3 * np.sin(2 * np.pi * 440 * t).astype(np.float32)), 80)
    check(tuple(fb.shape) == (1 + (2 * sr - 400) // 160, 80) and bool(torch.isfinite(fb).all()), f"kaldi fbank: {tuple(fb.shape)}, finite")
    check(int(fb.mean(0).argmax()) < 40, "kaldi fbank: a 440 Hz tone sits in the lower half of the mel bands")
    # A wave on the GPU (the speaker encoder of embed_ref): the window and mel banks are made on its device; meta stands in for CUDA.
    on_meta = cba.kaldi_fbank(torch.zeros(2 * sr, device="meta"), 80)
    check(on_meta.device.type == "meta" and tuple(on_meta.shape) == tuple(fb.shape), "kaldi fbank: window and mel banks on the wave's device")
    mel = cba.mel_filters(16000, 400, 40, 0, 8000)
    check(tuple(mel.shape) == (40, 201) and float(mel.sum()) > 0, "mel filters: 40 x 201")
    a = p.punc_norm("hello ... world", "english")
    check(a == "Hello,  world.", f"text rule (upstream behaviour, double space kept): {a!r}")
    check(p.punc_norm("hi", "turbo") == "Hi." and p.punc_norm("你好", "multilingual").endswith("."), "text rules: full stop added")
    long = " ".join(["This is a sentence of moderate length."] * 30)
    pieces = p.split_text(long)
    check(len(pieces) > 1 and all(len(s) <= 340 for s in pieces) and " ".join(pieces) == long, f"text split: {len(pieces)} pieces at sentence ends")


def read_header(path: Path) -> dict:
    if path.suffix == ".json":
        h = json.loads(path.read_text())
    else:
        with path.open("rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            h = json.loads(f.read(n))
    h.pop("__metadata__", None)
    return {k: tuple(v["shape"]) for k, v in h.items()}


def dry_load(label: str, model: torch.nn.Module, header: dict, ignore: tuple = ()) -> None:
    sd = {k: tuple(v.shape) for k, v in model.state_dict().items()}
    missing = [k for k in sd if k not in header and k not in ignore]
    unexpected = [k for k in header if k not in sd]
    bad = [k for k in sd if k in header and sd[k] != header[k]]
    check(not missing and not unexpected and not bad, f"dry load {label}: {len(header)} tensors, {len(missing)} missing, {len(unexpected)} unexpected, {len(bad)} shape mismatches")


def dry_loads(find) -> None:
    dry_load("voice encoder", VoiceEncoder(), find("ve.safetensors"))
    dry_load("english T3", T3(p.t3_config("english")), find("t3_cfg.safetensors"))
    dry_load("multilingual V3 T3", T3(p.t3_config("multilingual")), find("t3_mtl23ls_v3.safetensors"))
    dry_load("turbo T3", T3(p.t3_config("turbo")), find("t3_turbo_v1.safetensors"))
    dry_load("S3Gen", S3Gen(), find("s3gen.safetensors"), ignore=("tokenizer.window",))  # rebuilt, not stored
    dry_load("S3Gen meanflow", S3Gen(meanflow=True), find("s3gen_meanflow.safetensors"))


class StubTokenizer:
    """Stands in for the real tokenizers (they come with the weights): random ids from the text's hash."""

    def __init__(self, turbo: bool = False):
        self.turbo = turbo

    def _ids(self, text: str, n_vocab: int) -> torch.Tensor:
        g = torch.Generator().manual_seed(sum(map(ord, text)))
        return torch.randint(1, n_vocab, (1, 14), generator=g)

    def text_to_tokens(self, text, language_id=None):
        return self._ids(text, 600)

    def __call__(self, text, **_):
        return SimpleNamespace(input_ids=self._ids(text, 50000))


def variant_run(variant: str) -> None:
    torch.manual_seed(0)
    s3 = S3Gen(meanflow=variant == "turbo").eval()
    b = p.Bundle(variant, VoiceEncoder().eval(), T3(p.t3_config(variant)).eval(), s3, StubTokenizer(variant == "turbo"))
    wav = speechlike(7.0, p.SAMPLE_RATE)
    t = time.time()
    c = p.prepare_conditionals(b, wav, exaggeration=0.5)
    check(c.t3.speaker_emb.shape == (1, 256) and c.t3.cond_prompt_speech_tokens.shape[1] == min(b.t3.hp.speech_cond_prompt_len, 175),  # 7 s of reference = 175 tokens
          f"{variant}: reference conditioning ({time.time() - t:.1f} s): speaker {tuple(c.t3.speaker_emb.shape)}, "
          f"{c.t3.cond_prompt_speech_tokens.shape[1]} prompt tokens, prompt mels {tuple(c.gen['prompt_feat'].shape)}")
    check(abs(float(torch.linalg.norm(c.t3.speaker_emb)) - 1.0) < 1e-3, f"{variant}: speaker embedding is unit length")
    # cap T3 at a few tokens so the random model's run stays short
    import graft_tts.chatterbox.pipeline as pl
    pl.MAX_SPEECH_TOKENS = 5
    args = dict(language="fr" if variant == "multilingual" else None, exaggeration=0.5, cfg_weight=0.5, temperature=0.8, top_p=1.0, min_p=0.05,
                top_k=1000, repetition_penalty=1.2)
    t = time.time()
    a = pl.synthesize(b, c, "Hello there.", seed=7, **args)
    check(a.dim() == 1 and a.numel() > 0 and bool(torch.isfinite(a).all()), f"{variant}: {a.numel()} finite samples ({time.time() - t:.1f} s)")
    a2 = pl.synthesize(b, c, "Hello there.", seed=7, **args)
    check(torch.equal(a, a2), f"{variant}: same seed, same samples")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--perth")
    ap.add_argument("--headers")
    ap.add_argument("--folder")
    ap.add_argument("--skip-models", action="store_true")
    a = ap.parse_args()
    dsp_checks()
    if a.perth:
        perth_checks(Path(a.perth))
    if a.headers:
        hd = Path(a.headers)
        dry_loads(lambda n: read_header(next(hd.glob(f"*{n}.json"))))
    if a.folder:
        fd = Path(a.folder)
        dry_loads(lambda n: read_header(fd / n))
    if not a.skip_models:
        for v in ("english", "turbo", "multilingual"):
            variant_run(v)
    print("all ok")


if __name__ == "__main__":
    main()
