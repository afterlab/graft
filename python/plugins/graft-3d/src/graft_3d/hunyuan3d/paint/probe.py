"""Score the paint conventions on real weights: velocity error of the multi-view UNet on a textured mesh it should reproduce.

    python -m graft_3d.hunyuan3d.paint.probe PAINT_FOLDER DINO_FOLDER [--mesh MESH.obj --texture TEX.png --front=-z] --device cuda --out DIR

The mesh (an OBJ with UVs and its texture; without one a UV sphere with a procedural texture) is rendered from the paint views;
its albedo views on mid grey are the clean target, its front albedo render on white is the image prompt. For each convention (one changed
at a time from the defaults in config.Conventions) the albedo branch's velocity error at a few noise levels is measured with
fixed noise; the lowest error wins. Writes probe.json (scores, the chosen conventions, defaults_hold, ok) and, for the
defaults, the predicted clean views at t = 500 next to the targets (probe-views.png).
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from graft_3d.bake import render_views
from graft_3d.hunyuan3d.paint import loaders
from graft_3d.hunyuan3d.paint.config import Conventions, scheduler_config
from graft_3d.hunyuan3d.paint.pipeline import Conditions, decode, dino_features, encode, geometry, model_fn, reference_image, voxels
from graft_3d.hunyuan3d.paint.sampler import alphas_cumprod, noised, v_to_x0_eps, velocity
from graft_3d.hunyuan3d.paint.views import DEFAULT_VIEWS, cameras, normalisation, parse_views, render

TIMESTEPS = (250, 500, 750)


def read_obj(path: Path) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Positions, faces, UVs and UV faces of an OBJ (polygons fanned)."""
    v, vt, f, ft = [], [], [], []
    for line in Path(path).read_text(errors="replace").splitlines():
        p = line.split()
        if not p:
            continue
        if p[0] == "v":
            v.append([float(x) for x in p[1:4]])
        elif p[0] == "vt":
            vt.append([float(x) for x in p[1:3]])
        elif p[0] == "f":
            ids = [c.split("/") for c in p[1:]]
            vi = [int(c[0]) - 1 for c in ids]
            ti = [int(c[1]) - 1 if len(c) > 1 and c[1] else 0 for c in ids]
            for k in range(1, len(ids) - 1):
                f.append([vi[0], vi[k], vi[k + 1]])
                ft.append([ti[0], ti[k], ti[k + 1]])
    return torch.tensor(v), torch.tensor(f), torch.tensor(vt or [[0.0, 0.0]]), torch.tensor(ft)


def sphere(size: int = 512):
    from graft_3d.bake.selfcheck import uv_sphere

    verts, faces = uv_sphere(48, 96)
    u = torch.atan2(verts[:, 0], verts[:, 2]) / (2 * math.pi) + 0.5
    vv = torch.acos(verts[:, 1].clamp(-1, 1)) / math.pi
    uvs = torch.stack([u, 1 - vv], 1)
    yy, xx = torch.meshgrid(torch.linspace(0, 1, size), torch.linspace(0, 1, size), indexing="ij")
    tex = torch.stack([0.5 + 0.4 * torch.sin(xx * 12), 0.4 + 0.3 * ((xx * 8).floor() + (yy * 8).floor()) % 2, 0.3 + 0.5 * yy], -1)
    return verts, faces, uvs, faces.clone(), tex.clamp(0, 1)


def _png(path: Path, img: torch.Tensor) -> None:
    from PIL import Image

    Image.fromarray((img.clamp(0, 1) * 255 + 0.5).byte().cpu().numpy()).save(path)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("paint")
    ap.add_argument("dino")
    ap.add_argument("--mesh")
    ap.add_argument("--texture")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--dtype", default="auto")
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--front", default="+z", help="the mesh axis its face looks along (the image prompt is the front view)")
    ap.add_argument("--out", type=Path, default=Path("paint-probe"))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    dev = torch.device(a.device)
    t0 = time.perf_counter()
    parts = loaders.describe(Path(a.paint), dtype=a.dtype)
    net = loaders.load_paint(parts["paint"]).to(dev)
    vae = loaders.load_vae(parts["vae"]).to(dev)
    dino = loaders.load_dino(loaders.describe_dino(Path(a.dino), dtype=a.dtype)).to(dev)
    sched = scheduler_config(Path(a.paint))
    load_s = time.perf_counter() - t0

    if a.mesh:
        from PIL import Image

        verts, faces, uvs, uv_faces = read_obj(Path(a.mesh))
        tex = torch.from_numpy(np.asarray(Image.open(a.texture).convert("RGB"), dtype=np.float32) / 255)
    else:
        verts, faces, uvs, uv_faces, tex = sphere()
    pairs = parse_views(DEFAULT_VIEWS)
    ac = alphas_cumprod(sched)
    gen = torch.Generator().manual_seed(0)
    side = a.size // 8
    noise = torch.randn(2 * len(pairs), 4, side, side, generator=gen)

    cache: dict = {}
    nulls: list[float] = []

    def score(conv: Conventions, keep: bool = False) -> float:
        key = (conv.ortho_half, conv.normal_space, conv.frame, conv.background)
        if key not in cache:
            views = render(verts, faces, pairs, a.front, a.size, conv, device=dev)
            center, scale = normalisation(verts.float())
            v = ((verts.float() - center) * scale).to(dev)
            rv = render_views(v, faces.to(dev), cameras(pairs, a.front, conv.ortho_half), a.size, uvs=uvs.to(dev), uv_faces=uv_faces.to(dev),
                              texture=tex.to(dev))
            albedo = torch.where(rv.mask.unsqueeze(-1), rv.color, torch.full_like(rv.color, 0.5)).cpu()
            ref = reference_image(albedo[0], rv.mask[0].float().cpu(), a.size)
            cache[key] = (views, albedo, ref)
        views, albedo, ref = cache[key]
        with torch.no_grad():
            geo = geometry(vae, views, conv)
            x_alb = encode(vae, albedo)
            mr = torch.where(views.mask.unsqueeze(-1), torch.tensor([0.0, 0.7, 0.0]), torch.full_like(albedo, 0.5))  # no metal, rough 0.7
            x0 = torch.cat([x_alb, encode(vae, mr)])
            conds = Conditions(net, encode(vae, ref[None]), dino_features(dino, ref, conv), conv)
            vox = {k: v.to(dev) for k, v in voxels(views, side, conv).items()}
            call = model_fn(net, geo.to(dev), conds, vox)
            m = torch.nn.functional.interpolate(views.mask.float().unsqueeze(1), size=(side, side), mode="area").to(dev)
            errs = []
            n = len(pairs)
            for t in TIMESTEPS:
                at = float(ac[t])
                xt = noised(x0.to(dev), noise.to(dev), at)
                v = call(xt, t, True).float()
                target = velocity(x0.to(dev), noise.to(dev), at)
                e = ((v[:n] - target[:n]) ** 2 * m).sum() / (m.sum() * 4)
                errs.append(float(e))
                nulls.append(float((target[:n] ** 2 * m).sum() / (m.sum() * 4)))
                if keep and t == 500:
                    pred, _ = v_to_x0_eps(xt, v, at)
                    img = decode(vae, pred[:n])
                    _png(a.out / "probe-views.png", torch.cat([torch.cat(list(albedo), 1), torch.cat(list(img), 1)], 0))
                    _png(a.out / "probe-mr.png", torch.cat(list(decode(vae, pred[n:])), 1))
        return float(np.mean(errs))

    base = Conventions()
    default = score(base, keep=True)
    null = float(np.mean(nulls))
    variants: dict[str, dict[str, float]] = {}
    chosen: dict[str, object] = {}
    for k, options in Conventions.CHOICES.items():
        variants[k] = {str(getattr(base, k)): default}
        best, best_v = default, getattr(base, k)
        for o in options:
            if o == getattr(base, k) or k == "ortho_half":  # errors at another zoom do not compare
                continue
            s = score(base.but(**{k: o}))
            variants[k][str(o)] = s
            if s < best * 0.95:  # one mesh and one noise: smaller gains are chance
                best, best_v = s, o
        chosen[k] = best_v
    final = base.but(**chosen)
    final_score = score(final)
    report = {"default_error": default, "chosen_error": final_score, "zero_prediction_error": null, "variants": variants, "chosen": final.to_json(),
              "defaults_hold": final == base, "ok": final_score < 0.5 * null,
              "timesteps": TIMESTEPS, "views": pairs, "load_seconds": round(load_s, 1), "seconds": round(time.perf_counter() - t0, 1)}
    if dev.type == "cuda":
        report["peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    (a.out / "probe.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
