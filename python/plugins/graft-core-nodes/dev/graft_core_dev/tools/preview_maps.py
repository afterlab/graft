"""The preview maps `fit_preview` fits and compares, all scored through the worker's own preview code.

- least squares: the per-pixel linear map (`factors` + `bias`), model-space latent -> decode average-pooled to latent size.
- conv map (`layers`): 3x3 convolution to 16 channels, SiLU, 1x1 to RGB, run at latent resolution. A per-pixel map of four
  SDXL channels cannot reach saturated colours: a decoded pixel depends on its neighbours, and least squares over textured
  areas pulls flat colours towards grey-brown. The 3x3 neighbourhood and one non-linearity fix that at 643 numbers.
  Trained on L1 with Adam on random 64x64 crops, seeded, on the CPU (seconds).
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from graft_worker import preview as wpreview
from torch import nn

HIDDEN = 16
STEPS = 3000


def pooled(images: list[torch.Tensor]) -> torch.Tensor:
    return torch.stack([F.avg_pool2d(img[None], 8)[0] for img in images]).float()


def fit_linear(latents: list[torch.Tensor], images: list[torch.Tensor]) -> dict:
    x = torch.cat([lat.reshape(lat.shape[0], -1).T for lat in latents]).double()
    y = pooled(images).permute(0, 2, 3, 1).reshape(-1, 3).double()
    sol = torch.linalg.lstsq(torch.cat([x, torch.ones(len(x), 1, dtype=torch.float64)], dim=1), y).solution
    return {"factors": [[round(float(v), 6) for v in row] for row in sol[:-1]], "bias": [round(float(v), 6) for v in sol[-1]]}


def fit_conv(latents: list[torch.Tensor], images: list[torch.Tensor], seed: int = 0) -> list[dict]:
    lat, tgt = torch.stack(latents).float(), pooled(images)
    gen = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    c = lat.shape[1]
    net = nn.Sequential(nn.Conv2d(c, HIDDEN, 3, padding=1, padding_mode="replicate"), nn.SiLU(), nn.Conv2d(HIDDEN, 3, 1))
    opt = torch.optim.Adam(net.parameters(), lr=3e-3)
    crop = min(64, lat.shape[-1], lat.shape[-2])
    with torch.inference_mode(False), torch.enable_grad():
        for step in range(STEPS):
            idx = torch.randint(0, len(lat), (4,), generator=gen)
            y0 = int(torch.randint(0, lat.shape[-2] - crop + 1, (1,), generator=gen))
            x0 = int(torch.randint(0, lat.shape[-1] - crop + 1, (1,), generator=gen))
            win = (slice(None), slice(None), slice(y0, y0 + crop), slice(x0, x0 + crop))
            loss = (net(lat[idx][win]) - tgt[idx][win]).abs().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            if step in (STEPS * 6 // 10, STEPS * 5 // 6):
                for g in opt.param_groups:
                    g["lr"] *= 0.3
    out = []
    for conv, act in ((net[0], "silu"), (net[2], None)):
        k = conv.weight.detach().permute(2, 3, 1, 0)  # [out, in, ky, kx] -> [ky][kx][in][out]
        layer = {"kernel": np.round(k.numpy().astype(np.float64), 6).tolist(), "bias": [round(float(v), 6) for v in conv.bias.detach()]}
        if act:
            layer["act"] = act
        out.append(layer)
    return out


def render_map(latent: torch.Tensor, entry: dict) -> np.ndarray:
    """One model-space latent [C, h, w] -> RGB [h, w, 3] in 0..1 through the worker's preview code at latent size."""
    hwc = latent.permute(1, 2, 0).float().numpy()
    if entry.get("layers"):
        wpreview.register_layers("_fit", entry["layers"])
        rgb = wpreview._run_layers(hwc, wpreview._LAYERS.pop("_fit"))
    else:
        rgb = hwc @ np.asarray(entry["factors"], np.float32) + np.asarray(entry["bias"], np.float32)
    return np.clip(rgb, 0.0, 1.0)


def _hsv(t: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mx, mn = t.max(-1), t.min(-1)
    d = np.maximum(mx - mn, 1e-6)
    r, g, b = t[..., 0], t[..., 1], t[..., 2]
    h = np.where(mx == r, ((g - b) / d) % 6, np.where(mx == g, (b - r) / d + 2, (r - g) / d + 4)) * 60
    return np.where(mx - mn > 1e-6, h, 0.0), np.where(mx > 0, (mx - mn) / np.maximum(mx, 1e-6), 0.0), mx


def score(latents: list[torch.Tensor], images: list[torch.Tensor], entry: dict) -> dict:
    """Mean abs error 0..255 per render, and on the saturated reds of the decodes (hue within 20 degrees of red,
    saturation > 0.5, value > 0.3): their error, mean hue error (positive = towards orange) and saturation."""
    per, preds, tgts = [], [], []
    for lat, tgt in zip(latents, pooled(images)):
        p, t = render_map(lat, entry), tgt.permute(1, 2, 0).numpy()
        per.append(float(np.abs(p - t).mean() * 255))
        preds.append(p.reshape(-1, 3))
        tgts.append(t.reshape(-1, 3))
    p, t = np.concatenate(preds), np.concatenate(tgts)
    ht, st, vt = _hsv(t)
    red = ((ht < 20) | (ht > 340)) & (st > 0.5) & (vt > 0.3)
    if not red.any():
        red[:] = True  # no saturated reds in these renders: report over all pixels instead
    hp, sp, _ = _hsv(p[red])
    dh = (hp - ht[red] + 180) % 360 - 180
    return {"mae": float(np.mean(per)), "per": per, "red_px": int(red.sum()), "red_mae": float(np.abs(p[red] - t[red]).mean() * 255),
            "red_hue": float(dh.mean()), "red_sat": float(sp.mean()), "red_sat_decode": float(st[red].mean())}


def line(name: str, s: dict) -> str:
    return (f"mean abs error {s['mae']:.2f}/255 (per render {', '.join(f'{v:.1f}' for v in s['per'])}); saturated reds ({s['red_px']} px): "
            f"error {s['red_mae']:.1f}/255, hue {s['red_hue']:+.1f} deg, saturation {s['red_sat']:.2f} (decode {s['red_sat_decode']:.2f})")
