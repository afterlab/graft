"""The video edit nodes on clips that live on different devices: a clip fresh from a VAE is on the card, one loaded from a
file is in RAM, and Concat videos gets both. Every edit must give what it gives with everything in RAM.

    python -m graft_media_dev.edit_devices          (needs a card; without one it says so and passes)
"""

from __future__ import annotations

import sys

import graft as g
import torch

from graft_media.edit import ops
from graft_media.text import render


def clip(device: str, frames: int, size: tuple[int, int], seed: int, rate: int | None = 32000) -> g.VideoValue:
    gen = torch.Generator().manual_seed(seed)
    x = torch.rand(frames, *size, 3, generator=gen)
    audio = None if rate is None else g.AudioValue(waveform=torch.rand(1, 2, frames * rate // 24, generator=gen).to(device) - 0.5, sample_rate=rate)
    return g.VideoValue(frames=x.to(device), fps=24.0, audio=audio)


def edits(a: str, b: str) -> dict[str, g.VideoValue]:
    """Each edit with its first clip on `a` and its second on `b`."""
    one, two, small = clip(a, 12, (32, 48), 1), clip(b, 10, (32, 48), 2, 44100), clip(b, 6, (20, 24), 3, None)
    mask = torch.rand(6, 20, 24, generator=torch.Generator().manual_seed(4)).to(a)
    title = dict(rgb=torch.ones(8, 16, 3), alpha=torch.full((8, 16), 0.5), x=4, y=4, first=2, last=9, gain=1.0)
    return {
        "concat": ops.concat([one, two, small], 0, "contain"),
        "concat, dissolve": ops.concat([one, two, small], 4, "cover"),
        "trim": ops.trim(one, 2, 9, "frames"),
        "slow motion": ops.change_speed(one, 0.4, True, "follow"),
        "fast": ops.change_speed(one, 2.0, False, "follow"),
        "crop and pad": ops.crop_pad(one, (2, 2, 2, 2), (4, 0, 4, 0), "#204060"),
        "reverse": ops.reverse(one),
        "overlay": ops.overlay(one, small.frames, mask, x=5, y=3, scale=1.5, opacity=0.7, start=2, loop=True, mode="screen"),
        "title": render.composite(one, [title]),
    }


def problems(card: str) -> list[str]:
    want, found = edits("cpu", "cpu"), []
    for a, b in ((card, "cpu"), ("cpu", card), (card, card)):
        for name in want:
            try:
                got = edits(a, b)[name]
            except RuntimeError as exc:
                found.append(f"{name}, clips on {a} and {b}: {exc}")
                break
            same = torch.allclose(got.frames.cpu(), want[name].frames, atol=1e-4)
            if want[name].audio is not None:
                same &= torch.allclose(got.audio.waveform.cpu(), want[name].audio.waveform, atol=1e-4)
            if not same:
                found.append(f"{name}, clips on {a} and {b}: another result than in RAM")
    return found


if __name__ == "__main__":
    if not torch.cuda.is_available():
        print("skipped: no card")
        sys.exit(0)
    bad = problems("cuda")
    for line in bad:
        print("FAIL", line)
    print("ok" if not bad else f"{len(bad)} problem(s)")
    sys.exit(1 if bad else 0)
