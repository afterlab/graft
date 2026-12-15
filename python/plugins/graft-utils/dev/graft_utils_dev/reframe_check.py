"""CPU check of the crop path of the Reframe nodes when the subject is missing for some frames or for the whole clip (a face detector
on a clip without a face): the window stays centred or glides, never jumps, never leaves the frame, and nothing fails.

    python -m graft_utils_dev.reframe_check
"""

from __future__ import annotations

import json
import sys

import graft as g
import torch

from graft_utils.reframe import nodes

F, H, W, FPS = 48, 90, 160, 24.0
SETTINGS = {"zoom": 1.0, "max_speed": 0.0, "follow": "centroid", "threshold": 0.5, "height": 0}


class _Ctx:
    def check_cancelled(self) -> None:
        pass

    def progress(self, *_args) -> None:
        pass


def _masks(where) -> torch.Tensor:
    """One mask per frame: a block 20 wide centred on where(i) (pixels), or nothing."""
    out = torch.zeros(F, H, W)
    for i in range(F):
        x = where(i)
        if x is not None:
            out[i, 30:80, max(int(x) - 10, 0) : int(x) + 10] = 1.0
    return out


def windows(subject: torch.Tensor | None, aspect: str, smoothing: float, device: str = "cpu") -> tuple[torch.Tensor, dict]:
    """Through Reframe (video), as a graph runs it: (windows [F, 4], the JSON)."""
    frames = torch.linspace(0, 1, W).expand(F, H, W)[..., None].expand(F, H, W, 3).to(device)
    fn = getattr(nodes.reframe_video, "__wrapped__", nodes.reframe_video)
    got = fn(_Ctx(), video=g.VideoValue(frames=frames, fps=FPS), aspect=aspect, subject=None if subject is None else g.MaskValue(subject),
             smoothing=smoothing, **SETTINGS)
    info = json.loads(got["windows"])
    shape = tuple(got["video"].frames.shape)
    assert shape == (F, info["size"][1], info["size"][0], 3), shape
    assert bool(torch.isfinite(got["video"].frames).all())
    return torch.tensor(info["windows"]), info


def problems() -> list[str]:
    cases = {
        "no mask": (None, F),
        "nothing found in any frame": (torch.zeros(F, H, W), F),
        "nothing found, one empty mask": (torch.zeros(1, H, W), F),
        "nothing found, no masks at all": (torch.zeros(0, H, W), F),
        "found late": (_masks(lambda i: 130 if i >= 30 else None), 30),
        "lost for good": (_masks(lambda i: 30 if i < 10 else None), F - 10),
        "lost and back elsewhere": (_masks(lambda i: 30 if i < 10 else 130 if i >= 34 else None), 24),
        "found in one frame only": (_masks(lambda i: 130 if i == 20 else None), F - 1),
    }
    found = []
    for name, (subject, missing) in cases.items():
        for aspect in ("9:16", "1:1", "16:9"):
            for smoothing in (0.0, 0.6):
                label = f"{name}, {aspect}, smoothing {smoothing}"
                try:
                    win, info = windows(subject, aspect, smoothing)
                except Exception as exc:  # noqa: BLE001
                    found.append(f"{label}: {type(exc).__name__}: {exc}")
                    continue
                x, w = win[:, 0], float(win[0, 2])
                if float(x.min()) < -0.01 or float((x + win[:, 2]).max()) > W + 0.01:
                    found.append(f"{label}: the window leaves the frame")
                step = float((x[1:] - x[:-1]).abs().max())
                if step > 5.0:  # 100 pixels in the 24 frames without the subject: about 4 per frame
                    found.append(f"{label}: jumps {step:.1f} pixels from one frame to the next")
                if info["frames_without_subject"] != missing:
                    found.append(f"{label}: {info['frames_without_subject']} frames without a subject, expected {missing}")
                if missing == F and float((x + w / 2 - W / 2).abs().max()) > 0.51:
                    found.append(f"{label}: not centred")
    if torch.cuda.is_available():  # a clip fresh from a VAE, its masks from a detector: both on the card
        subject = cases["lost and back elsewhere"][0]
        if not torch.equal(windows(subject.cuda(), "9:16", 0.6, "cuda")[0], windows(subject, "9:16", 0.6)[0]):
            found.append("a clip on the card gets another window")
    end, _ = windows(cases["lost and back elsewhere"][0], "9:16", 0.0)
    if abs(float(end[-1, 0] + end[-1, 2] / 2) - 130) > 3 or abs(float(end[0, 0] + end[0, 2] / 2) - 30) > 3:
        found.append("the window does not follow the subject where it is seen")
    return found


if __name__ == "__main__":
    bad = problems()
    for line in bad:
        print("FAIL", line)
    print("ok" if not bad else f"{len(bad)} problem(s)")
    sys.exit(1 if bad else 0)
