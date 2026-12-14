"""Tiny-weights differential check of the Pixal3D port against the official code on the CPU (dev-only).

    python -m graft_3d.pixal3d.oracle <Pixal3D checkout> <NAF checkout>

TencentARC/Pixal3D (MIT) and valeoai/NAF (Apache-2.0) are only read from the given checkouts, never vendored. Run in an
offline oracle venv (torch, transformers, safetensors, einops) with the worktree's `graft-sdk`, `graft-core-nodes` and
`graft-3d` sources on the path (added here from this file's location). The official modules are imported without the
package's `__init__`; dense attention runs on the official `sdpa` backend, sparse attention on a small reference softmax,
NATTEN's `na2d` on a brute-force neighbourhood attention written here from NATTEN's documented window rule. Compared:
the sparse-structure flow, the shape flow and the texture flow (with its concatenated shape latent) in projection mode,
loaded through Graft's loader from the official modules' random weights; NAF (whole map and the point sampler); the
camera distance rule; the whole single-view and the four-view conditioner (DINOv3 + NAF + projection, every grid cell).
Prints the largest absolute difference relative to the reference's scale per item; exit 1 when any exceeds 1e-4.
"""

from __future__ import annotations

import os
import re
import sys
import tempfile
import types
from pathlib import Path

TOL = 1e-4
_ROOT = Path(__file__).resolve().parents[6]


def _paths() -> None:
    for p in ("python/graft-sdk/src", "python/plugins/graft-core-nodes/src", "python/plugins/graft-3d/src"):
        if str(_ROOT / p) not in sys.path:
            sys.path.insert(0, str(_ROOT / p))


def _na2d_reference():
    """NATTEN's `na2d(q, k, v, kernel_size, dilation)` (`[B, H, W, heads, D]`): each query attends over the kernel window of
    its dilation group (indices with the same residue), the window shifted inward at the group's borders."""
    import torch

    def window(i: int, length: int, k: int, d: int) -> list[int]:
        r, m = i % d, i // d
        n = len(range(r, length, d))
        start = min(max(m - k // 2, 0), n - k)
        return [(start + t) * d + r for t in range(k)]

    def na2d(q, k, v, kernel_size, dilation=(1, 1), **_):
        b, h, w, n, dh = q.shape
        out = torch.empty_like(q[..., :1].expand(*q.shape[:-1], v.shape[-1])).clone()
        for i in range(h):
            rows = window(i, h, kernel_size[0], dilation[0])
            for j in range(w):
                cols = window(j, w, kernel_size[1], dilation[1])
                kk = k[:, rows][:, :, cols].reshape(b, -1, n, dh)
                vv = v[:, rows][:, :, cols].reshape(b, -1, n, v.shape[-1])
                a = (torch.einsum("bnd,bknd->bnk", q[:, i, j], kk) * dh**-0.5).softmax(-1)
                out[:, i, j] = torch.einsum("bnk,bknd->bnd", a, vv)
        return out

    return na2d


def _official(src: Path, naf_src: Path):
    os.environ.setdefault("ATTN_BACKEND", "sdpa")
    os.environ.setdefault("SPARSE_ATTN_BACKEND", "xformers")
    os.environ.setdefault("SPARSE_CONV_BACKEND", "none")
    pkg = types.ModuleType("pixal3d")
    pkg.__path__ = [str(src / "pixal3d")]
    sys.modules["pixal3d"] = pkg
    import torch

    import pixal3d.modules.sparse.attention.modules as sam
    from pixal3d.modules.sparse import VarLenTensor

    def reference(*args):
        if len(args) == 1:
            q, k, v = args[0].feats.unbind(dim=1)
            ql = kl = [s.stop - s.start for s in args[0].layout]
            like = args[0]
        else:
            like = args[0]
            ql = [s.stop - s.start for s in like.layout]
            q = like.feats
            if len(args) == 2:
                kv = args[1]
                if isinstance(kv, VarLenTensor):
                    k, v = kv.feats.unbind(dim=1)
                    kl = [s.stop - s.start for s in kv.layout]
                else:
                    n, length = kv.shape[:2]
                    k, v = kv.reshape(n * length, *kv.shape[2:]).unbind(dim=1)
                    kl = [length] * n
            else:
                k, v = args[1], args[2]
                n, length = k.shape[:2]
                k, v = k.reshape(n * length, *k.shape[2:]), v.reshape(n * length, *v.shape[2:])
                kl = [length] * n
        outs, qs, ks = [], 0, 0
        for a, b in zip(ql, kl):
            qi, ki, vi = q[qs : qs + a].float(), k[ks : ks + b].float(), v[ks : ks + b].float()
            w = torch.einsum("qhd,khd->hqk", qi, ki) / qi.shape[-1] ** 0.5
            outs.append(torch.einsum("hqk,khd->qhd", w.softmax(-1), vi).to(q.dtype))
            qs, ks = qs + a, ks + b
        return like.replace(torch.cat(outs))

    sam.sparse_scaled_dot_product_attention = reference
    from pixal3d.models.sparse_structure_flow import SparseStructureFlowModel
    from pixal3d.models.structured_latent_flow import SLatFlowModel
    from pixal3d.modules.sparse import SparseTensor

    # The conditioner and projection code, executed from the mixin's source (its module imports training-only packages).
    text = (src / "pixal3d/trainers/flow_matching/mixins/image_conditioned_proj.py").read_text(encoding="utf-8")
    body = text[text.index("def project_points_to_image_batch"): text.index("class DinoV3VaeProjFeatureExtractor")]
    import numpy as np
    import torch.nn as nn
    import torch.nn.functional as F
    from PIL import Image, ImageDraw
    from transformers import DINOv3ViTModel

    class _Normalize:
        def __init__(self, mean, std):
            self.mean, self.std = torch.tensor(mean).view(1, 3, 1, 1), torch.tensor(std).view(1, 3, 1, 1)

        def __call__(self, x):
            return (x - self.mean.to(x)) / self.std.to(x)

    transforms = types.SimpleNamespace(Compose=lambda fs: fs[0], Normalize=_Normalize)
    import typing

    ns = {**{k: getattr(typing, k) for k in typing.__all__}, "torch": torch, "nn": nn, "F": F, "np": np, "Image": Image,
          "ImageDraw": ImageDraw, "os": os, "transforms": transforms, "DINOv3ViTModel": DINOv3ViTModel}
    exec(compile(body, "image_conditioned_proj.py", "exec"), ns)
    inf = (src / "inference.py").read_text(encoding="utf-8")
    fov_src = inf[inf.index("def compute_f_pixels"): inf.index("def get_camera_params_wild_moge")]
    exec(compile(fov_src, "inference.py", "exec"), ns)

    natten = types.ModuleType("natten")
    natten.na2d = _na2d_reference()
    sys.modules["natten"] = natten
    sys.path.insert(0, str(naf_src))
    from src.model.naf import NAF as OfficialNAF

    return SparseStructureFlowModel, SLatFlowModel, SparseTensor, ns, OfficialNAF


def _randomize(module, seed: int) -> None:
    import torch

    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in sorted(module.named_parameters()):
            p.copy_(torch.randn(p.shape, generator=gen) * (0.3 if p.ndim == 1 else 0.08) + (1.0 if name.endswith(("gamma", "weight")) and p.ndim == 1 else 0.0))


def _rel(a, b) -> float:
    return float((a.float() - b.float()).abs().max() / b.float().abs().max().clamp_min(1e-12))


def main(argv: list[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(prog="pixal3d.oracle")
    ap.add_argument("pixal3d_src", type=Path)
    ap.add_argument("naf_src", type=Path)
    args = ap.parse_args(argv)
    _paths()
    import torch
    from safetensors.torch import save_file

    from graft_3d.pixal3d import camera, encoder, loaders
    from graft_3d.pixal3d.flow import ProjContext
    from graft_3d.pixal3d.naf import NAF

    SSFlow, SLat, SparseTensor, ns, OfficialNAF = _official(args.pixal3d_src.resolve(), args.naf_src.resolve())
    work = Path(tempfile.mkdtemp(prefix="pixal3d-oracle-"))
    torch.manual_seed(0)
    results: list[tuple[str, float]] = []
    common = dict(model_channels=64, cond_channels=32, num_blocks=2, num_heads=4, mlp_ratio=2.0, pe_mode="rope", share_mod=True,
                  qk_rms_norm=True, qk_rms_norm_cross=True, dtype="float32", image_attn_mode="proj")

    def ours(module, name: str):
        path = work / name
        save_file({k: v.detach().contiguous() for k, v in module.state_dict().items()}, str(path))
        return loaders.load_pixal3d(loaders.describe(path, dtype="fp32"))

    glob = torch.randn(1, 5, 32)
    # Sparse-structure flow (dense tokens), projected width = the global width as in the release.
    ss = SSFlow(resolution=4, in_channels=8, out_channels=8, **common).eval()
    _randomize(ss, 1)
    path = work / "ss_flow_img_dit_tiny_64_bf16.safetensors"
    save_file({k: v.detach().contiguous() for k, v in ss.state_dict().items()}, str(path))
    path.with_suffix(".json").write_text('{"args": {"resolution": 4}}', encoding="utf-8")
    mine = loaders.load_pixal3d(loaders.describe(path, dtype="fp32"))
    x, t, proj = torch.randn(1, 8, 4, 4, 4), torch.tensor([700.0]), torch.randn(1, 64, 32)
    with torch.no_grad():
        results.append(("sparse-structure flow (proj)", _rel(mine(x, t, ProjContext(glob, proj)), ss(x, t, {"global": glob, "proj": proj}))))

    coords = torch.unique(torch.cat([torch.zeros(60, 1, dtype=torch.int32), torch.randint(0, 8, (60, 3), dtype=torch.int32)], dim=1), dim=0)
    n = coords.shape[0]
    for name, cin, cout, concat in (("shape", 32, 32, 0), ("texture", 64, 32, 32)):
        off = SLat(resolution=32, in_channels=cin, out_channels=cout, proj_in_channels=48, **common).eval()
        _randomize(off, 2 if concat else 3)
        mine = ours(off, f"slat_flow_tiny_{name}_{'1024' if concat else '512'}.safetensors")
        feats, pfeats = torch.randn(n, cin - concat), torch.randn(n, 48)
        extra = torch.randn(n, concat) if concat else None
        with torch.no_grad():
            ref = off(SparseTensor(feats=feats, coords=coords), t, {"global": glob, "proj": SparseTensor(feats=pfeats, coords=coords)},
                      concat_cond=SparseTensor(feats=extra, coords=coords) if concat else None).feats
            got = mine(feats, coords, t, ProjContext(glob, pfeats), extra)
        results.append((f"{name} flow (proj, sparse)", _rel(got, ref)))

    # NAF: whole map and point sampling.
    off_naf = OfficialNAF().eval()
    _randomize(off_naf, 4)
    my_naf = NAF().eval()
    my_naf.load_state_dict(off_naf.state_dict())
    image, feats = torch.rand(1, 3, 160, 160), torch.randn(1, 64, 10, 10)
    with torch.no_grad():
        ref = off_naf(image, feats, (20, 20))
        results.append(("NAF upsampled map", _rel(my_naf.upsample(image, feats, (20, 20)), ref)))
        xy = torch.rand(200, 2) * 2.2 - 1.1
        sampled = torch.nn.functional.grid_sample(ref, xy.view(1, -1, 1, 2), mode="bilinear", align_corners=False, padding_mode="border")[0, :, :, 0].T
        results.append(("NAF point sampler", _rel(my_naf.sample(image, feats, (20, 20), xy), sampled)))

    # Camera distance from the field of view.
    for fov in (0.2, 0.8575560450553894, 1.2):
        ref = ns["distance_from_fov"](fov, torch.tensor([-1.0, 0.0, 0.0]), torch.tensor([0, 511]), 1.0, 512)["distance_from_x"]
        results.append((f"distance for fov {fov:.3f}", abs(camera.distance_for_fov(fov) - ref) / abs(ref)))

    # The whole conditioner: tiny DINOv3 + NAF, single view and four posed views, every cell of an 8^3 grid.
    from transformers import DINOv3ViTConfig, DINOv3ViTModel

    dcfg = DINOv3ViTConfig(hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=1, patch_size=16, num_register_tokens=4,
                           rope_theta=100.0, pos_embed_rescale=2.0, key_bias=False)
    torch.manual_seed(5)
    DINOv3ViTModel(dcfg).save_pretrained(work / "dino")
    folder = work / "dino"
    enc_state = {k.replace("model.layer.", "layer."): v for k, v in DINOv3ViTModel.from_pretrained(folder).state_dict().items() if "inv_freq" not in k}
    enc_state |= {f"naf.{k}": v for k, v in off_naf.state_dict().items()}
    save_file({k: v.contiguous() for k, v in enc_state.items()}, str(work / "enc.safetensors"))
    enc = encoder.load_encoder(encoder.describe(work / "enc.safetensors"))

    def official_extractor(cls, **kw):
        ext = cls(model_name=str(folder), image_size=160, grid_resolution=8, use_naf_upsample=True, naf_target_size=320, **kw).eval()
        ext.naf_model = off_naf

        def extract_features(self, image):  # the official read-out, with transformers 5's module names
            image = image.to(self.model.embeddings.patch_embeddings.weight.dtype)
            hidden = self.model.embeddings(image, bool_masked_pos=None)
            rope = self.model.rope_embeddings if hasattr(self.model, "rope_embeddings") else self.model.rotary_emb
            layers = self.model.layer if hasattr(self.model, "layer") else self.model.model.layer
            pos = rope(image)
            for layer in layers:
                hidden = layer(hidden, position_embeddings=pos)
            return torch.nn.functional.layer_norm(hidden, hidden.shape[-1:])

        ext.extract_features = types.MethodType(extract_features, ext)
        return ext

    fov, dist = 0.6, camera.distance_for_fov(0.6)
    img = torch.rand(1, 3, 160, 160)
    with torch.no_grad():
        ref_g, ref_p = official_extractor(ns["DinoV3ProjFeatureExtractor"])(img, camera_angle_x=torch.tensor([fov]), distance=torch.tensor([dist]),
                                                                           mesh_scale=torch.tensor([1.0]))
        got_g, got_p = encoder.condition(enc, img, camera.front(dist)[None], torch.tensor([fov]), 1.0, grid=8, coords=None, upsample=320)
    results.append(("conditioner, single view: global", _rel(got_g, ref_g)))
    results.append(("conditioner, single view: projected", _rel(got_p, ref_p[0])))
    azimuths = (0.0, 90.0, 180.0, 270.0)
    c2w = torch.stack([camera.orbit(a, 0.0, 3.1192) for a in azimuths])
    imgs = torch.rand(4, 3, 160, 160)
    with torch.no_grad():
        ref_g, ref_p = official_extractor(ns["DinoV3ProjMultiViewFeatureExtractor"], multiview_fusion="average")(
            imgs[None], camera_angle_x=torch.full((1, 4), 0.35), distance=torch.full((1, 4), 3.1192), mesh_scale=torch.tensor([1.0]),
            transform_matrix=c2w[None])
        got_g, got_p = encoder.condition(enc, imgs, camera.relative(c2w), torch.full((4,), 0.35), 1.0, grid=8, coords=None, upsample=320)
    results.append(("conditioner, four views: global", _rel(got_g, ref_g)))
    results.append(("conditioner, four views: projected", _rel(got_p, ref_p[0])))
    results.append(("orbit pose of azimuth 90 vs the release's example", float((c2w[1, :2, 2:] - torch.tensor([[1.0, 3.1192049980163574], [0.0, 0.0]])).abs().max())))

    worst = 0.0
    for name, err in results:
        print(f"{'ok  ' if err <= TOL else 'FAIL'} {name}: {err:.2e}")
        worst = max(worst, err)
    print(f"work folder {work}")
    return 0 if worst <= TOL else 1


if __name__ == "__main__":
    sys.exit(main())
