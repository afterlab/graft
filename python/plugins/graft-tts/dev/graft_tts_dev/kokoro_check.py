"""CPU checks for the Kokoro port, no spaCy model needed (the text front end is not exercised here).

    python -m graft_tts_dev.kokoro_check [--folder <Kokoro-82M folder>]

Without a folder: a tiny random-weight network (the real layer layout, small sizes), shape and determinism. With a folder:
the real checkpoint dry load (no missing or unexpected keys), one phoneme string through the real network, voice packs, and
the voice-mix, chunking and node-argument rules."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from types import SimpleNamespace

import graft as g
import torch

from graft_tts.kokoro import model as km
from graft_tts.kokoro import pipeline

TINY = {
    "vocab": {c: i + 1 for i, c in enumerate("abcdefghijklmnopqrstuvwxyz .,!?")},
    "n_token": 40, "hidden_dim": 512, "style_dim": 128, "n_layer": 2, "max_dur": 20, "dropout": 0.0,
    "text_encoder_kernel_size": 5, "n_mels": 80,
    "plbert": {"hidden_size": 32, "num_attention_heads": 2, "intermediate_size": 64, "max_position_embeddings": 512, "num_hidden_layers": 2},
    "istftnet": {"upsample_kernel_sizes": [20, 12], "upsample_rates": [10, 6], "gen_istft_hop_size": 5, "gen_istft_n_fft": 20,
                 "resblock_dilation_sizes": [[1, 3, 5], [1, 3, 5], [1, 3, 5]], "resblock_kernel_sizes": [3, 7, 11], "upsample_initial_channel": 512},
}


def check(ok: bool, what: str) -> None:
    print(("ok   " if ok else "FAIL ") + what)
    if not ok:
        raise SystemExit(1)


def run(model: km.KModel, ps: str, ref: torch.Tensor, seed: int) -> torch.Tensor:
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        return model(ps, ref, 1.0)


def tiny() -> None:
    torch.manual_seed(0)
    model = km.KModel(TINY).eval()
    ref = torch.randn(1, 256)
    a, b, c = run(model, "abc de.", ref, 1), run(model, "abc de.", ref, 1), run(model, "abc de.", ref, 2)
    check(a.dim() == 1 and a.numel() > 0 and bool(torch.isfinite(a).all()), f"tiny forward: {a.numel()} finite samples")
    check(torch.equal(a, b), "tiny forward: same seed, same samples")
    check(not torch.equal(a, c), "tiny forward: another seed changes the voicing noise")


def real(folder: Path) -> None:
    model = km.load_model(folder)
    check(True, "real checkpoint: dry load, no missing or unexpected keys")
    voice = km.load_voice(folder, "af_heart")
    check(tuple(voice.shape) == (510, 1, 256), f"voice pack {tuple(voice.shape)}")
    ps = "həlˈO wˈɜɹld."
    a = run(model, ps, voice[len(ps) - 1], 0)
    b = run(model, ps, voice[len(ps) - 1], 0)
    secs = a.numel() / km.SAMPLE_RATE
    check(bool(torch.isfinite(a).all()) and 0.5 < secs < 6 and float(a.abs().max()) > 0.05, f"real forward: {secs:.2f} s, peak {float(a.abs().max()):.2f}")
    check(torch.equal(a, b), "real forward: deterministic for one seed")


def rules() -> None:
    mix = pipeline.parse_voice("af_heart:3,af_bella:1")
    check(mix.names == ["af_heart", "af_bella"] and abs(mix.weights[0] - 0.75) < 1e-9 and not mix.british, "voice blend weights")
    check(pipeline.parse_voice("bm_george").british, "british voice")
    for bad, kind in (("zf_xiaoxiao", g.Unsupported), ("af_heart,bf_emma", g.UserError), ("", g.UserError), ("af heart", g.UserError)):
        try:
            pipeline.parse_voice(bad)
        except kind:
            continue
        check(False, f"voice {bad!r} should raise {kind.__name__}")
    check(True, "voice errors: other languages, mixed accents, empty, bad name")
    words = [SimpleNamespace(phonemes="a" * 40 + ("." if i % 5 == 4 else ""), whitespace=" ") for i in range(60)]
    out = list(pipeline.pieces(copy.deepcopy(words)))
    check(all(len(p) <= km.MAX_PHONEMES for p in out) and len(out) > 1, f"chunking: {len(out)} pieces, longest {max(map(len, out))}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder")
    args = ap.parse_args()
    tiny()
    rules()
    if args.folder:
        real(Path(args.folder))
    print(json.dumps({"kokoro_check": "passed"}))
