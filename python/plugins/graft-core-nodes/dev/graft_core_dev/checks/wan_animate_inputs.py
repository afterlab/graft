"""How Wan Animate takes its pictures: no bars for a shape that nearly fits the size, bars for one that does not; and the
video keeps the driving clip's frame rate from the conditioning to the decoded clip."""

from __future__ import annotations


def run(family, ctx) -> list[str]:
    if family.NAME != "wan_animate":
        return []
    from unittest import mock

    import graft as g
    import torch

    from graft_core.families.wan.animate import nodes as N

    problems = []
    for (h, w), bars in (((720, 1280), False), ((480, 832), False), ((1280, 720), True), ((1024, 1024), True)):
        out = N.letterbox(torch.ones(1, h, w, 3), 832, 480)
        if tuple(out.shape) != (1, 480, 832, 3):
            problems.append(f"letterbox: {w}x{h} gives {tuple(out.shape)}")
        if bool((out < 0.5).any()) != bars:
            problems.append(f"letterbox: {w}x{h} at 832x480 {'has no' if bars else 'has'} bars")
    clip = torch.arange(81.0)[:, None, None, None].expand(81, 2, 2, 3)
    if N._resample(clip, 16.0, N.driving_rate(16.0, 30.0)).shape[0] != 81 or N.driving_rate(16.0, 30.0) != 16.0:
        problems.append("a 16 fps driving clip is raised to 30 fps: its frames repeat")
    if N.driving_rate(60.0, 30.0) != 30.0 or N.driving_rate(24.0, 0.0) != 24.0:
        problems.append("the driving clip's rate: 60 fps at 30 gives 30, fps 0 keeps the clip's own")
    latent = g.LatentValue(samples=torch.zeros(1, 16, 2, 2, 2), arch="wan21", fps=16.0)
    positive = g.ConditioningValue(arch="wan21.animate", entries=[g.CondEntry(cross_attn=torch.zeros(1, 1, 1), extras={N.KEY: {"drop": 0}})])
    with mock.patch.object(N, "decode", lambda *_: torch.zeros(5, 16, 16, 3)):
        video = N.wan_animate_decode(None, vae=None, latent=latent, positive=positive, max_frames=0)["video"]
    if float(video.fps) != 16.0:
        problems.append(f"a 16 fps driving clip decodes to a {float(video.fps):g} fps video")
    return problems
