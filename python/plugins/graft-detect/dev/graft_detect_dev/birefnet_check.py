"""CPU check of the BiRefNet network with tiny random weights: the shifted-window attention (5-dim windows x batch tensors
and the shift mask, through the shared attention call site) against a plain softmax reference, and a whole forward with two
blocks per stage, so every stage runs a shifted block.

    python -m graft_detect_dev.birefnet_check
"""

from __future__ import annotations

import sys

import torch
from graft_detect.birefnet_model import BiRefNet, Config, SwinStage, WindowAttention, _windows


def _reference(attn: WindowAttention, x: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
    b, n, c = x.shape
    h = attn.heads
    q, k, v = attn.qkv(x).reshape(b, n, 3, h, c // h).permute(2, 0, 3, 1, 4)
    bias = attn.relative_position_bias_table[attn.relative_position_index.view(-1)].view(n, n, h).permute(2, 0, 1)
    logits = (q * (c // h) ** -0.5) @ k.transpose(-2, -1) + bias[None]
    if mask is not None:
        nw = mask.shape[0]
        logits = (logits.view(b // nw, nw, h, n, n) + mask[None, :, None]).view(b, h, n, n)
    out = logits.softmax(-1) @ v
    return attn.proj(out.transpose(1, 2).reshape(b, n, c))


def problems() -> list[str]:
    torch.manual_seed(0)
    found = []
    stage = SwinStage(16, 2, 2, 7, down=False)
    for p in stage.parameters():
        torch.nn.init.normal_(p, std=0.2)
    x = torch.randn(2, 14, 21, 16)
    mask = stage.shift_mask(14, 21, x)
    windows = _windows(torch.roll(x, (-3, -3), (1, 2)), 7)
    attn = stage.blocks[1].attn
    for name, m in (("shifted", mask), ("plain", None)):
        got, want = attn(windows, m), _reference(attn, windows, m)
        if not torch.allclose(got, want, atol=1e-5):
            found.append(f"{name} window attention differs from the reference by {float((got - want).abs().max()):.3g}")
    net = BiRefNet(Config(embed=8, depths=(2, 2, 2, 2), heads=(1, 1, 2, 2), window=7)).eval()
    with torch.no_grad():
        out = net(torch.randn(1, 3, 64, 64))
    if out.shape != (1, 1, 64, 64) or not torch.isfinite(out).all():
        found.append(f"tiny forward gave {tuple(out.shape)}, finite={bool(torch.isfinite(out).all())}")
    return found


if __name__ == "__main__":
    bad = problems()
    for line in bad:
        print("FAIL", line)
    print("ok" if not bad else f"{len(bad)} problem(s)")
    sys.exit(1 if bad else 0)
