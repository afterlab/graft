"""Tiny-weights differential check of the TRELLIS.2 port against the official code (microsoft/TRELLIS.2, MIT), on the CPU.

    python -m graft_3d_dev.oracle_trellis2 <TRELLIS.2 checkout> [--out DIR]

Run in an offline oracle venv (torch, transformers, safetensors, accelerate) with the worktree's `graft-sdk`,
`graft-core-nodes` and `graft-3d` sources on the path. The official modules are imported without the package's
`__init__` (renderers and CUDA extensions are not needed); its dense attention runs on its own `sdpa` backend and its
sparse attention, which only has flash-attention / xformers backends, on a small reference softmax written here. For the
sparse-structure flow, the shape and texture flows (texture with its concatenated shape latent), the sparse-structure
decoder and both samplers (dense and sparse, CFG + interval + rescale), the official module is built with random weights,
saved as safetensors, loaded by Graft's loader (config from shapes) and run on the same inputs. The SC-VAE shape and
texture decoders run on a reference sparse-convolution backend written here (a dense `Conv3d` read back at the occupied
cells, the check FlexGEMM's own tests use), and the flexible-dual-grid mesh extraction of o-voxel on a small Python hash
map standing in for its CUDA one; cells, subdivisions and faces must match exactly. Prints the largest absolute
difference relative to the output's scale per item; exit 1 when any exceeds 1e-4.
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
import types
from pathlib import Path

TOL = 1e-4


def _official(src: Path):
    os.environ.setdefault("ATTN_BACKEND", "sdpa")
    os.environ.setdefault("SPARSE_ATTN_BACKEND", "xformers")
    os.environ.setdefault("SPARSE_CONV_BACKEND", "none")
    pkg = types.ModuleType("trellis2")
    pkg.__path__ = [str(src / "trellis2")]
    sys.modules["trellis2"] = pkg
    if "easydict" not in sys.modules:
        try:
            import easydict  # noqa: F401
        except ImportError:
            ed = types.ModuleType("easydict")

            class EasyDict(dict):
                __getattr__ = dict.__getitem__

                def __setattr__(self, k, v):
                    self[k] = v

            ed.EasyDict = EasyDict
            sys.modules["easydict"] = ed
    import torch

    import trellis2.modules.sparse.attention.modules as sam
    from trellis2.modules.sparse import VarLenTensor

    def reference(*args):
        """Softmax attention per batch element of a VarLenTensor (the official varlen kernels' result)."""
        if len(args) == 1:
            qkv = args[0]
            q, k, v = qkv.feats.unbind(dim=1)
            ql = kl = [s.stop - s.start for s in qkv.layout]
            like = qkv
        else:
            q = args[0]
            like = q
            ql = [s.stop - s.start for s in q.layout]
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
                if isinstance(k, VarLenTensor):
                    kl = [s.stop - s.start for s in k.layout]
                    k, v = k.feats, v.feats
                else:
                    n, length = k.shape[:2]
                    k, v = k.reshape(n * length, *k.shape[2:]), v.reshape(n * length, *v.shape[2:])
                    kl = [length] * n
            q = q.feats
        outs, qs, ks = [], 0, 0
        for a, b in zip(ql, kl):
            qi, ki, vi = q[qs : qs + a].float(), k[ks : ks + b].float(), v[ks : ks + b].float()
            w = torch.einsum("qhd,khd->hqk", qi, ki) / qi.shape[-1] ** 0.5
            outs.append(torch.einsum("hqk,khd->qhd", w.softmax(-1), vi).to(q.dtype))
            qs, ks = qs + a, ks + b
        return like.replace(torch.cat(outs))

    sam.sparse_scaled_dot_product_attention = reference
    from trellis2.models.sparse_structure_flow import SparseStructureFlowModel
    from trellis2.models.sparse_structure_vae import SparseStructureDecoder
    from trellis2.models.structured_latent_flow import SLatFlowModel
    from trellis2.modules.sparse import SparseTensor
    from trellis2.pipelines.samplers import FlowEulerGuidanceIntervalSampler

    return SparseStructureFlowModel, SLatFlowModel, SparseStructureDecoder, SparseTensor, FlowEulerGuidanceIntervalSampler


def _official_sc_vaes(src: Path):
    """The official SC-VAE decoders and o-voxel's mesh extraction, with stand-ins for the CUDA-only pieces."""
    import torch
    import torch.nn as nn

    from trellis2.modules.sparse import config

    config.CONV = "none"
    conv = types.ModuleType("trellis2.modules.sparse.conv.conv_none")

    def init(self, in_channels, out_channels, kernel_size, stride=1, dilation=1, padding=None, bias=True, indice_key=None):
        assert stride == 1 and padding is None and dilation == 1
        self.weight = nn.Parameter(torch.empty(out_channels, kernel_size, kernel_size, kernel_size, in_channels))
        self.bias = nn.Parameter(torch.empty(out_channels))

    def forward(self, x):
        c = x.coords.long()
        size = int(c[:, 1:].max()) + 1
        dense = torch.zeros(int(c[:, 0].max()) + 1, x.feats.shape[1], size, size, size, dtype=x.feats.dtype)
        dense[c[:, 0], :, c[:, 1], c[:, 2], c[:, 3]] = x.feats
        out = torch.nn.functional.conv3d(dense, self.weight.permute(0, 4, 1, 2, 3), self.bias, padding=self.weight.shape[1] // 2)
        return x.replace(out[c[:, 0], :, c[:, 1], c[:, 2], c[:, 3]])

    conv.sparse_conv3d_init, conv.sparse_conv3d_forward = init, forward
    sys.modules[conv.__name__] = conv

    class StubMesh:
        def __init__(self, vertices, faces):
            self.vertices, self.faces = vertices, faces

    rep = types.ModuleType("trellis2.representations.mesh")
    rep.Mesh = rep.MeshWithVoxel = StubMesh
    sys.modules[rep.__name__] = rep

    ov = types.ModuleType("o_voxel")
    ov.__path__ = [str(src / "o-voxel" / "o_voxel")]
    tables: dict[int, dict] = {}
    cext = types.ModuleType("o_voxel._C")

    def insert(keys, vals, coords, w, h, d):
        tables[keys.data_ptr()] = {tuple(r): i for i, r in enumerate(coords.tolist())}

    def find(keys, vals, coords, w, h, d):
        t = tables[keys.data_ptr()]
        return torch.tensor([t.get(tuple(r), 0xFFFFFFFF) for r in coords.tolist()], dtype=torch.int64)

    cext.hashmap_insert_3d_idx_as_val_cuda, cext.hashmap_lookup_3d_cuda = insert, find
    conv_pkg = types.ModuleType("o_voxel.convert")
    conv_pkg.__path__ = [str(src / "o-voxel" / "o_voxel" / "convert")]
    sys.modules.update({"o_voxel": ov, "o_voxel._C": cext, "o_voxel.convert": conv_pkg})
    from o_voxel.convert.flexible_dual_grid import flexible_dual_grid_to_mesh

    conv_pkg.flexible_dual_grid_to_mesh = flexible_dual_grid_to_mesh
    from trellis2.models.sc_vaes.fdg_vae import FlexiDualGridVaeDecoder
    from trellis2.models.sc_vaes.sparse_unet_vae import SparseUnetVaeDecoder

    return FlexiDualGridVaeDecoder, SparseUnetVaeDecoder


def _sc_vaes(src: Path, work: Path, SparseTensor, results: list) -> None:
    import torch

    from graft_3d.trellis2.ovoxel import OVoxel, dual_grid_mesh
    from graft_3d.trellis2.sc_vae import shape_fields
    from graft_3d.trellis2.sparse import Sparse

    Fdg, Unet = _official_sc_vaes(src)
    levels = dict(model_channels=[64, 32, 16, 16, 8], latent_channels=32, num_blocks=[1, 2, 1, 1, 0], block_type=["SparseConvNeXtBlock3d"] * 5,
                  up_block_type=["SparseResBlockC2S3d"] * 4, block_args=[{}] * 5, use_fp16=False)
    grid, n = 6, 40
    cells = torch.randperm(grid**3, generator=torch.Generator().manual_seed(5))[:n]
    coords = torch.stack([cells // grid**2, cells // grid % grid, cells % grid], dim=1).int()
    full = torch.cat([torch.zeros(n, 1, dtype=torch.int32), coords], dim=1)
    feats = torch.randn(n, 32, generator=torch.Generator().manual_seed(6))
    res = grid * 16

    shape = Fdg(resolution=res, **levels).eval()
    _randomize(shape, 7)
    tex = Unet(out_channels=6, pred_subdiv=False, **levels).eval()
    _randomize(tex, 8)
    mine_s, mine_t = _ours(_save(shape, work / "shape_dec.safetensors")), _ours(_save(tex, work / "tex_dec.safetensors"))
    with torch.no_grad():
        ref_h, ref_subs = Unet.forward(shape, SparseTensor(feats=feats, coords=full), return_subs=True)
        got_h, got_subs = mine_s(Sparse(feats, coords))
        same = torch.equal(ref_h.coords[:, 1:].int(), got_h.coords.int()) and all(
            torch.equal(r.feats > 0, g) for r, g in zip(ref_subs, got_subs))
        results.append((f"shape decoder cells and subdivisions ({len(got_h)} cells at {res}^3)", 0.0 if same else float("inf")))
        results.append(("shape decoder forward (7 outputs per cell)", _rel(got_h.feats, ref_h.feats) if same else float("inf")))
        meshes, _ = shape(SparseTensor(feats=feats, coords=full), return_subs=True)
        dual, crossed, split = shape_fields(got_h.feats, 0.5)
        ov = OVoxel(got_h.coords, res, dual, crossed, split)
        verts, faces = dual_grid_mesh(ov)
        exact = torch.equal(faces.long(), meshes[0].faces.long())
        results.append((f"dual-grid mesh faces ({faces.shape[0]} faces)", 0.0 if exact else float("inf")))
        results.append(("dual-grid mesh vertices", _rel(verts, meshes[0].vertices)))
        up_ref = shape.upsample(SparseTensor(feats=feats, coords=full), upsample_times=4)
        results.append(("1024-cascade cell growth (decoder upsample)", 0.0 if torch.equal(up_ref[:, 1:].int(), mine_s.upsample_coords(Sparse(feats, coords)).int())
                        else float("inf")))
        guide = [SparseTensor(feats=s.feats, coords=s.coords) for s in ref_subs]
        ref_t = tex(SparseTensor(feats=feats, coords=full), guide_subs=guide)
        got_t, _ = mine_t(Sparse(feats, coords), got_subs)
        results.append(("texture decoder forward on the shape's subdivisions (6 outputs per cell)",
                        _rel(got_t.feats, ref_t.feats) if torch.equal(ref_t.coords[:, 1:].int(), got_t.coords.int()) else float("inf")))


def _randomize(module, seed: int) -> None:
    import torch

    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in sorted(module.named_parameters()):
            p.copy_(torch.randn(p.shape, generator=gen) * (0.3 if p.ndim == 1 else 0.08) + (1.0 if name.endswith(("gamma", "norm2.weight")) else 0.0))


def _save(module, path: Path) -> Path:
    from safetensors.torch import save_file

    save_file({k: v.detach().contiguous() for k, v in module.state_dict().items() if "rope_phases" not in k}, str(path))
    return path


def _ours(path: Path):
    from graft_3d.trellis2 import loaders

    return loaders.load_trellis2(loaders.describe(path, dtype="fp32"))


def _rel(a, b) -> float:
    return float((a.float() - b.float()).abs().max() / b.float().abs().max().clamp_min(1e-12))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="oracle_trellis2")
    ap.add_argument("trellis2_src", type=Path)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)
    import torch

    from graft_3d.trellis2 import sampler as ours_sampler

    SSFlow, SLat, Decoder, SparseTensor, Sampler = _official(args.trellis2_src.resolve())
    work = args.out or Path(tempfile.mkdtemp(prefix="trellis2-oracle-"))
    work.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    flow_args = dict(model_channels=64, cond_channels=32, num_blocks=2, num_heads=4, mlp_ratio=2.0, pe_mode="rope", share_mod=True,
                     qk_rms_norm=True, qk_rms_norm_cross=True, dtype="float32")
    results: list[tuple[str, float]] = []
    cond = torch.randn(1, 20, 32)

    ss = SSFlow(resolution=4, in_channels=8, out_channels=8, **flow_args).eval()
    _randomize(ss, 1)
    (work / "ss_flow.json").write_text('{"name": "SparseStructureFlowModel", "args": {"resolution": 4}}', encoding="utf-8")
    mine = _ours(_save(ss, work / "ss_flow.safetensors"))
    x = torch.randn(1, 8, 4, 4, 4)
    t = torch.tensor([640.0])
    with torch.no_grad():
        results.append(("sparse-structure flow forward", _rel(mine(x, t, cond), ss(x, t, cond))))
        params = dict(steps=4, guidance_strength=7.5, guidance_rescale=0.7, guidance_interval=[0.6, 1.0], rescale_t=5.0)
        ref = Sampler(sigma_min=1e-5).sample(ss, x, cond=cond, neg_cond=torch.zeros_like(cond), verbose=False, **params).samples
        got = ours_sampler.sample(lambda a, b, c: mine(a, b, c), x, cond, torch.zeros_like(cond), batch=1, steps=4, guidance=7.5,
                                  guidance_rescale=0.7, interval=(0.6, 1.0), rescale_t=5.0)
        results.append(("dense sampler (CFG 7.5, rescale 0.7, interval, warp 5)", _rel(got, ref)))

    n = 37
    coords = torch.cat([torch.zeros(n, 1, dtype=torch.int32), torch.randint(0, 32, (n, 3), dtype=torch.int32)], dim=1)
    for name, cin, cout, concat in (("shape flow", 32, 32, None), ("texture flow", 64, 32, torch.randn(n, 32))):
        off = SLat(resolution=32, in_channels=cin, out_channels=cout, **flow_args).eval()
        _randomize(off, 2 if concat is None else 3)
        mine = _ours(_save(off, work / f"{name.split()[0]}_flow.safetensors"))
        feats = torch.randn(n, cin - (0 if concat is None else concat.shape[1]))
        st = SparseTensor(feats=feats, coords=coords)
        cc = None if concat is None else SparseTensor(feats=concat, coords=coords)
        with torch.no_grad():
            ref = off(st, t, cond, concat_cond=cc).feats
            got = mine(feats, coords, t, cond, concat)
            results.append((f"{name} forward", _rel(got, ref)))
            if concat is None:
                ref_s = Sampler(sigma_min=1e-5).sample(off, st, cond=cond, neg_cond=torch.zeros_like(cond), verbose=False, steps=4,
                                                       guidance_strength=7.5, guidance_rescale=0.5, guidance_interval=[0.6, 1.0], rescale_t=3.0).samples.feats

                def std(z):
                    m = z.mean()
                    return ((z * z).mean() - m * m).sqrt()

                got_s = ours_sampler.sample(lambda a, b, c: mine(a, coords, b, c), feats, cond, torch.zeros_like(cond), batch=1, steps=4, guidance=7.5,
                                            guidance_rescale=0.5, interval=(0.6, 1.0), rescale_t=3.0, std=std)
                results.append(("sparse sampler (CFG 7.5, rescale 0.5, interval, warp 3)", _rel(got_s, ref_s)))

    dec = Decoder(out_channels=1, latent_channels=8, num_res_blocks=2, channels=[32, 16, 8], num_res_blocks_middle=2, use_fp16=False).eval()
    _randomize(dec, 4)
    mine = _ours(_save(dec, work / "ss_decoder.safetensors"))
    z = torch.randn(1, 8, 4, 4, 4)
    with torch.no_grad():
        results.append(("sparse-structure decoder forward", _rel(mine(z), dec(z))))

    _sc_vaes(args.trellis2_src.resolve(), work, SparseTensor, results)

    from transformers import DINOv3ViTConfig, DINOv3ViTModel

    from graft_3d.trellis2 import dino

    cfg = DINOv3ViTConfig(hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=2, patch_size=16, num_register_tokens=4)
    cfg._attn_implementation = "sdpa"
    enc = DINOv3ViTModel(cfg).eval()
    px = torch.randn(1, 3, 64, 48)
    with torch.no_grad():
        hidden = enc(px, output_hidden_states=True).hidden_states[-1]
        results.append(("DINOv3 features vs the transformers forward (last hidden state, layer-normed)",
                        _rel(dino.features(enc, px), torch.nn.functional.layer_norm(hidden, hidden.shape[-1:]))))

    worst = 0.0
    for what, err in results:
        worst = max(worst, err)
        print(f"{'ok  ' if err <= TOL else 'FAIL'} {what}: max |diff| / max |ref| = {err:.3e}")
    print(f"oracle_trellis2: {'passed' if worst <= TOL else 'FAILED'} (tolerance {TOL:g}; work folder {work})")
    return 0 if worst <= TOL else 1


if __name__ == "__main__":
    sys.exit(main())
