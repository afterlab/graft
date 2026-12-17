"""CPU checks for the Whisper node's own code.

    python -m graft_tts_dev.whisper_check [--folder <Whisper folder>] [--real]

Always: resampling, block cutting, word grouping and the pipeline-output cleaning. With a folder: a tiny random-weight Whisper
(real tokenizer and feature extractor) runs through the pipeline path in both timestamp modes, and a cancel stops it between
blocks. With --real as well: the real checkpoint loads on CPU with no missing or unexpected keys."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from graft_tts.whisper import pipeline as wp


def check(ok: bool, what: str) -> None:
    print(("ok   " if ok else "FAIL ") + what)
    if not ok:
        raise SystemExit(1)


def logic() -> None:
    t = torch.arange(44100 * 2) / 44100
    stereo = torch.stack([torch.sin(2 * torch.pi * 440 * t), torch.sin(2 * torch.pi * 440 * t)])
    mono = wp.to_mono_16k(stereo.unsqueeze(0), 44100)
    check(mono.shape == (32000,) and mono.dtype == np.float32, f"44.1 kHz stereo -> {mono.shape} mono float32")
    check(abs(float(np.abs(mono).max()) - 1.0) < 0.05, "resampled tone keeps its level")
    same = wp.to_mono_16k(torch.ones(1, 1, 1600) * 0.5, 16000)
    check(same.shape == (1600,) and np.allclose(same, 0.5), "16 kHz mono passes unchanged")
    loud = np.ones(wp.RATE * 1500, dtype=np.float32)
    loud[int(115.2 * wp.RATE):int(115.3 * wp.RATE)] = 0.0
    edges = wp.block_edges(loud)
    check(edges[0] == 0 and edges[-1] == len(loud) and all(b > a for a, b in zip(edges, edges[1:])), f"block edges {len(edges) - 1} blocks, increasing")
    check(abs(edges[1] / wp.RATE - 115.25) < 0.1, "first cut lands in the quiet gap")
    check(len(wp.block_edges(np.zeros(wp.RATE * 60, dtype=np.float32))) == 2, "a minute of audio is one block")
    check(len(wp.block_edges(np.ones(wp.RATE * 300, dtype=np.float32))) == 4, "five minutes are three blocks (the progress bar moves)")
    chunks = [{"text": " Hello", "timestamp": (0.0, 0.4)}, {"text": " world.", "timestamp": (0.5, None)},
              {"text": " Next", "timestamp": (2.5, 2.9)}, {"text": " one", "timestamp": (3.0, 3.3)}, {"text": " ", "timestamp": (3.4, 3.5)}]
    words = wp.clean_words(chunks, 10.0, 5.0)
    check([w["text"] for w in words] == ["Hello", "world.", "Next", "one"] and abs(words[1]["end"] - 12.5) < 1e-9, "word cleaning: offset, blank dropped, open end")
    cues = wp.group_words(words)
    check([c["text"] for c in cues] == ["Hello world.", "Next one"] and cues[1]["words"][0]["start"] == 12.5, "word grouping at a sentence end")
    check(len(wp.group_words(words, max_chars=8)) == 3, "word grouping at max_chars")
    gappy = [{"start": 0.0, "end": 0.4, "text": "a"}, {"start": 0.5, "end": 0.9, "text": "b"}, {"start": 3.0, "end": 3.4, "text": "c"}]
    check([c["text"] for c in wp.group_words(gappy, max_gap=1.0)] == ["a b", "c"], "word grouping at a pause")
    segs = wp.clean_segments([{"text": " One.", "timestamp": (0.0, 1.0)}, {"text": " Two.", "timestamp": (1.5, None)}], 5.0, 4.0)
    check([(c["start"], c["end"]) for c in segs] == [(5.0, 6.0), (6.5, 9.0)], "segment cleaning: offset and open end")
    past = wp.clean_segments([{"text": " One.", "timestamp": (0.0, 1.0)}, {"text": " Two.", "timestamp": (2.0, 4.3)}], 5.0, 4.0)
    check([(c["start"], c["end"]) for c in past] == [(5.0, 6.0), (7.0, 9.0)], "segment cleaning: no end past the block")
    pieces = wp.block_edges(np.ones(wp.RATE * 300, dtype=np.float32), wp.WINDOW_SECONDS)
    check(all(b - a <= 30 * wp.RATE for a, b in zip(pieces, pieces[1:])), f"segment windows: {len(pieces) - 1} pieces of at most 30 s")


def tiny(folder: Path) -> None:
    from transformers import GenerationConfig, WhisperConfig, WhisperForConditionalGeneration

    big = WhisperConfig.from_pretrained(str(folder))
    cfg = WhisperConfig(vocab_size=big.vocab_size, d_model=32, encoder_layers=1, decoder_layers=1, encoder_attention_heads=2,
                        decoder_attention_heads=2, encoder_ffn_dim=64, decoder_ffn_dim=64, num_mel_bins=big.num_mel_bins,
                        max_source_positions=1500, max_target_positions=448, decoder_start_token_id=big.decoder_start_token_id,
                        bos_token_id=big.bos_token_id, eos_token_id=big.eos_token_id, pad_token_id=big.pad_token_id)
    torch.manual_seed(0)
    model = WhisperForConditionalGeneration(cfg).eval()
    model.generation_config = GenerationConfig.from_pretrained(str(folder))
    model.generation_config.alignment_heads = [[0, 0], [0, 1]]
    model.generation_config.max_length = 40
    wave = (np.random.default_rng(0).standard_normal(wp.RATE * 3) * 0.1).astype(np.float32)
    for mode in ("segment", "word"):
        cues = wp.transcribe(model, folder, wave, device=torch.device("cpu"), dtype=torch.float32, language="en", task="transcribe", timestamps=mode,
                             max_chars=84, beams=1, batch_size=2, progress=lambda i, n: None, cancel=lambda: None)
        check(isinstance(cues, list) and all(c["end"] >= c["start"] >= 0 for c in cues), f"tiny model, {mode} timestamps: {len(cues)} cues, times in order")

    class Stop(Exception):
        pass

    def cancel() -> None:
        raise Stop

    try:
        wp.transcribe(model, folder, wave, device=torch.device("cpu"), dtype=torch.float32, language="auto", task="transcribe", timestamps="segment",
                      max_chars=84, beams=1, batch_size=1, progress=lambda i, n: None, cancel=cancel)
        check(False, "cancel stops before the first block")
    except Stop:
        check(True, "cancel stops before the first block")


def real(folder: Path) -> None:
    from transformers import WhisperForConditionalGeneration

    model, info = WhisperForConditionalGeneration.from_pretrained(str(folder), dtype=torch.float32, local_files_only=True, output_loading_info=True)
    check(not info["missing_keys"] and not info["unexpected_keys"], f"real checkpoint: dry load, no missing or unexpected keys ({sum(p.numel() for p in model.parameters()) / 1e6:.0f} M parameters)")
    check(bool(getattr(model.generation_config, "alignment_heads", None)), "real checkpoint: alignment heads present for word timestamps")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", type=Path)
    ap.add_argument("--real", action="store_true")
    args = ap.parse_args()
    logic()
    if args.folder:
        tiny(args.folder)
        if args.real:
            real(args.folder)


if __name__ == "__main__":
    main()
