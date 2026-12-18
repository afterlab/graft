"""Score the open conventions (config.Conventions) on real Hunyuan3D 2.1 weights: run once per checkpoint, before trusting it.

    python -m graft_3d.hunyuan3d.probe <model file> [--device cuda] [--out DIR]

1. ShapeVAE: an analytic torus is sampled as surface points with normals, encoded and decoded at random points of the
   volume; the intersection over union with the true inside, per VAE convention (fused projections split per head or
   as blocks, Fourier feature order) and field sign, picks the VAE reading. The latent is a sample of the posterior, as
   the DiT was trained on samples: with the mean alone every reading of the DiT scores badly.
2. DiT: the torus latent is noised to flow times 0.25, 0.5, 0.75 and the DiT's velocity (negative = zero tokens) is
   compared with the true velocity; the relative error per DiT convention (one flip at a time from the defaults, then
   every improving flip together) picks the DiT reading. A right reading gives an error below `DIT_OK`.

Writes probe.json (every score and the chosen conventions) to --out and prints a table. CPU works but is slow (the DiT
has 3.3 B parameters); the GPU run takes well under a minute. `vae_ok` (best IoU >= 0.8) and `dit_ok` (final velocity
error < 0.9) say whether any reading fits at all; `defaults_hold` whether the defaults were the best ones.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch

from graft_3d.hunyuan3d import loaders
from graft_3d.hunyuan3d.config import BOX, Conventions


def torus_points(n: int, *, big: float = 0.5, small: float = 0.2, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """Area-uniform surface points [n, 3] and outward normals of a torus around the y axis."""
    g = torch.Generator().manual_seed(seed)
    u = torch.rand(4 * n, generator=g) * 2 * math.pi
    v = torch.rand(4 * n, generator=g) * 2 * math.pi
    keep = torch.rand(4 * n, generator=g) < (big + small * torch.cos(v)) / (big + small)
    u, v = u[keep][:n], v[keep][:n]
    ring = big + small * torch.cos(v)
    pts = torch.stack([ring * torch.cos(u), small * torch.sin(v), ring * torch.sin(u)], dim=-1)
    nrm = torch.stack([torch.cos(v) * torch.cos(u), torch.sin(v), torch.cos(v) * torch.sin(u)], dim=-1)
    return pts, nrm


def torus_inside(p: torch.Tensor, *, big: float = 0.5, small: float = 0.2) -> torch.Tensor:
    return ((p[..., 0] ** 2 + p[..., 2] ** 2).sqrt() - big) ** 2 + p[..., 1] ** 2 < small**2


def _load(descriptor: dict, device: str):
    loader = {"dit": loaders.load_dit, "vae": loaders.load_vae, "dino": loaders.load_dino}[descriptor["part"]]
    return loader(descriptor).to(device)


@torch.no_grad()
def probe_vae(vae, conv: Conventions, device: str, tokens: int) -> tuple[dict, torch.Tensor]:
    pts, nrm = torus_points(81920)
    feats = torch.cat([nrm, torch.zeros(nrm.shape[0], 1)], dim=-1)
    g = torch.Generator().manual_seed(1)
    q = (torch.rand(20000, 3, generator=g) * 2 - 1) * BOX
    near = pts[torch.randint(0, pts.shape[0], (20000,), generator=g)] + torch.randn(20000, 3, generator=g) * 0.03
    q = torch.cat([q, near])
    truth = torus_inside(q).to(device)
    scores, best, best_z = {}, None, None
    for per_head in (True, False):
        for coord_major in (True, False):
            conv.qkv_per_head, conv.fourier_coord_major = per_head, coord_major
            z = vae.encode(pts[None].to(device), feats[None].to(device), tokens, generator=torch.Generator().manual_seed(3))
            field = vae.query(vae.tokens(z), q[None].to(device))[0].float()
            for sign in (1, -1):
                inside = sign * field > 0
                iou = float((inside & truth).sum() / (inside | truth).sum().clamp(min=1))
                key = f"qkv_per_head={per_head} fourier_coord_major={coord_major} inside={'positive' if sign > 0 else 'negative'}"
                scores[key] = round(iou, 4)
                if best is None or iou > best[0]:
                    best, best_z = (iou, per_head, coord_major, sign), z
    conv.qkv_per_head, conv.fourier_coord_major = best[1], best[2]
    return {"iou": scores, "best": {"iou": round(best[0], 4), "qkv_per_head": best[1], "fourier_coord_major": best[2],
                                    "inside": "positive" if best[3] > 0 else "negative"}}, best_z


@torch.no_grad()
def velocity_error(dit, z: torch.Tensor, context: torch.Tensor, noise_at_zero: bool) -> float:
    errs = []
    g = torch.Generator().manual_seed(2)
    for t in (0.25, 0.5, 0.75):
        n = torch.randn(2, *z.shape[1:], generator=g).to(z.device)
        x1 = z.expand(2, -1, -1)
        if noise_at_zero:
            xt, target = t * x1 + (1 - t) * n, x1 - n
        else:
            xt, target = (1 - t) * x1 + t * n, n - x1
        v = dit(xt, torch.full((2,), t, device=z.device), context.expand(2, -1, -1)).float()
        errs.append(float(((v - target) ** 2).mean() / (target**2).mean()))
    return sum(errs) / len(errs)


FLIPS = ("dit_fused_heads", "skip_first", "norm2_cross", "sin_first", "moe_renorm", "noise_at_zero")
DIT_OK = 0.9  # velocity error of a right reading: about 0.8 (the sampled latent is mostly posterior noise)


def _set(dit, conv: Conventions, name: str, value) -> None:
    setattr(conv, name, value)
    if name == "moe_renorm":
        for block in dit.blocks:
            if hasattr(block, "moe"):
                block.moe.renorm = value


@torch.no_grad()
def probe_dit(dit, conv: Conventions, z: torch.Tensor, ctx_len: int, ctx_dim: int) -> dict:
    context = torch.zeros(1, ctx_len, ctx_dim, device=z.device)
    base = velocity_error(dit, z, context, conv.noise_at_zero)
    scores = {"defaults": round(base, 4)}
    better = []
    for name in (*FLIPS, "time_scale"):
        old = getattr(conv, name)
        new = 1000.0 if name == "time_scale" else (not old)
        _set(dit, conv, name, new)
        err = velocity_error(dit, z, context, conv.noise_at_zero)
        scores[f"{name}={new}"] = round(err, 4)
        if err < base * 0.9:
            better.append((name, new))
        _set(dit, conv, name, old)
    for name, new in better:
        _set(dit, conv, name, new)
    final = velocity_error(dit, z, context, conv.noise_at_zero) if better else base
    return {"error": scores, "flipped": [f"{n}={v}" for n, v in better], "final_error": round(final, 4)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="graft_3d.hunyuan3d.probe", description=__doc__.split("\n\n")[0])
    ap.add_argument("file", type=Path)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--dtype", default="auto")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)
    t0 = time.time()
    parts = loaders.describe(args.file, dtype=args.dtype)
    conv = Conventions()
    vae = _load(parts["vae"], args.device)
    vae.cfg.conv = conv
    for m in vae.modules():
        if hasattr(m, "conv"):
            m.conv = conv
    vae_report, z = probe_vae(vae, conv, args.device, int(parts["dit"]["config"]["num_latents"]))
    del vae
    dit = _load(parts["dit"], args.device)
    for m in dit.modules():
        if hasattr(m, "conv"):
            m.conv = conv
    z_dit = z * float(parts["vae"]["config"]["scale_factor"])
    dino = parts["dino"]["config"]
    tokens = (dino["image_size"] // dino["patch_size"]) ** 2 + 1
    dit_report = probe_dit(dit, conv, z_dit, tokens, int(parts["dit"]["config"]["context"]))
    report = {"file": args.file.name, "device": args.device, "seconds": round(time.time() - t0, 1), "vae": vae_report, "dit": dit_report,
              "vae_ok": vae_report["best"]["iou"] >= 0.8, "dit_ok": dit_report["final_error"] < DIT_OK,
              "chosen": conv.to_json(), "defaults": Conventions().to_json(), "defaults_hold": conv == Conventions()}
    text = json.dumps(report, indent=2)
    print(text)
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "probe.json").write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
