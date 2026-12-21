"""Direct3D-V3 on tiny random weights of our own: the sparse DiT against the release's network (its code with flash-attn's calls
written out, dev/graft_3d_dev/oracle_direct3d.py), the stage files the loader takes or refuses, the four-layer DINOv3 read-out
and the picture preparation, the voxelisation against the CUDA kernel's rule, the sparse marching cubes against dense
marching cubes, and the hole filling on a cube and a thin sheet.

Run in a worker environment: `python -m unittest discover -s python/graft-worker/tests`."""

from __future__ import annotations

import sys
import tempfile
import unittest
from itertools import product
from pathlib import Path

PLUGINS = Path(__file__).parents[2] / "plugins"
sys.path[:0] = [str(PLUGINS / "graft-core-nodes" / "src"), str(PLUGINS / "graft-3d" / "src"), str(PLUGINS / "graft-3d" / "dev")]

import numpy as np
import torch
from safetensors.torch import save_file

import graft as g
from graft_3d.direct3d import encoder as enc
from graft_3d.direct3d import loaders
from graft_3d.direct3d.dit import DitConfig, SparseDiT, Windows
from graft_3d.direct3d.fill import boundary_loops, clip_loop, fill_holes
from graft_3d.direct3d.sampler import guided, sample_x0
from graft_3d.direct3d.sparse_mc import sparse_marching_cubes
from graft_3d.direct3d.voxelize import mesh_patches, surface_voxels, voxelize
from graft_3d.hunyuan3d.mcubes import marching_cubes, signed_volume
from graft_3d.mesh.clean import boundary_edge_count

CFG = DitConfig(hidden_size=64, context_dim=24, depth=5, num_heads=4, patch_size=4, decoder_hidden_size=3, num_decoder_blocks=2)


def tiny_state(cfg: DitConfig, seed: int = 0) -> dict[str, torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)
    out = {}
    for k, v in SparseDiT(cfg).state_dict().items():
        scale = 0.3 if "adaLN" in k else 0.15
        out[k] = (1 + 0.1 * torch.randn(v.shape, generator=gen)) if "norm" in k and k.endswith("weight") else torch.randn(v.shape, generator=gen) * scale
    return out


def cube_mesh(half: float = 1.0) -> tuple[torch.Tensor, torch.Tensor]:
    v = torch.tensor([[x, y, z] for x in (-half, half) for y in (-half, half) for z in (-half, half)])
    f = torch.tensor([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])
    return v, f


def sheet_mesh(tilt: float = 0.3) -> tuple[torch.Tensor, torch.Tensor]:
    """A thin square sheet (no thickness), tilted about two axes."""
    v = torch.tensor([[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [1.0, 1.0, 0.0], [-1.0, 1.0, 0.0]])
    c, s = np.cos(tilt), np.sin(tilt)
    rot = torch.tensor([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=torch.float32) @ torch.tensor([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=torch.float32)
    return v @ rot.T, torch.tensor([[0, 1, 2], [0, 2, 3]])


def kernel_voxels(vertices: torch.Tensor, faces: torch.Tensor, dim: int) -> set[int]:
    """The CUDA kernel's rule, written per triangle and voxel: each voxel of the triangle's box (grown by the kernel's 9) that
    a separating-axis test finds touching, in float64."""
    out = set()
    v = vertices.double().numpy()
    h = 0.5 / (dim - 1)
    for tri in v[faces.numpy()]:
        lo = np.maximum(0, np.floor((tri.min(0) + 0.5) * (dim - 1)).astype(int) - 9)
        hi = np.minimum(dim - 1, np.floor((tri.max(0) + 0.5) * (dim - 1)).astype(int) + 9)
        e = [tri[1] - tri[0], tri[2] - tri[1], tri[0] - tri[2]]
        axes = [np.eye(3)[i] for i in range(3)] + [np.cross(e[0], e[1])] + [np.cross(np.eye(3)[k], ed) for k in range(3) for ed in e]
        for i, j, k in product(*(range(lo[a], hi[a] + 1) for a in range(3))):
            centre = np.array([i, j, k]) / (dim - 1) - 0.5 + h
            tv = tri - centre
            if all(not a.any() or not ((tv @ a).min() > h * np.abs(a).sum() or (tv @ a).max() < -h * np.abs(a).sum()) for a in axes):
                out.add((i * dim + j) * dim + k)
    return out


class Network(unittest.TestCase):
    def test_matches_the_release_network(self):
        from graft_3d_dev.oracle_direct3d import SparseDiT as Release

        torch.manual_seed(0)
        state = tiny_state(CFG)
        ours = SparseDiT(CFG).eval()
        ours.load_state_dict(state)
        ref = Release(in_channels=1, hidden_size=64, context_dim=24, depth=5, num_heads=4, patch_size=4, decoder_hidden_size=3,
                      num_decoder_blocks=2, window_size=4, shift_window=2, time_factor=1000.0, qk_norm=True, qkv_bias=False).eval()
        ref.load_state_dict(state)
        coords = torch.unique(torch.randint(0, 9, (300, 3)), dim=0)
        x = torch.randn(coords.shape[0], 64)
        context = torch.randn(1, 37, 24)
        index = torch.cat([torch.zeros_like(coords[:, :1]), coords], dim=1).int()
        for t in (0.0, 0.4, 0.93):
            with torch.no_grad():
                want = ref(x.clone(), index, [slice(0, coords.shape[0])], torch.tensor([t]), context)
                windows, rope = ours.prepare(coords, 4, 2)
                got = ours(x.clone(), torch.tensor([t]), context[0], windows, rope)
            self.assertEqual(got.shape, want.shape)
            self.assertLess(float((got - want).abs().max()), 1e-4 * max(1.0, float(want.abs().max())), f"t={t}")

    def test_windows_group_tokens_by_cell(self):
        coords = torch.tensor([[0, 0, 0], [5, 0, 0], [1, 1, 1], [7, 7, 7], [4, 4, 4]])
        w = Windows(coords, 4, 0)
        self.assertEqual(sorted(w.lengths), [1, 2, 2])  # cells (0,0,0) x2, (1,0,0), (1,1,1) x2
        self.assertTrue(torch.equal(w.order[w.inverse], torch.arange(5)))
        shifted = Windows(coords, 4, 2)  # +2: (0,0,0) x2, (1,0,0), (2,2,2), (1,1,1)
        self.assertEqual(sorted(shifted.lengths), [1, 1, 1, 2])

    def test_sampler_guides_inside_the_interval_only(self):
        self.assertFalse(guided(0.0, 4.0, (0.1, 0.9)))
        self.assertTrue(guided(0.5, 4.0, (0.1, 0.9)))
        self.assertFalse(guided(14 / 15, 4.0, (0.1, 0.9)))
        self.assertTrue(guided(0.0, 4.0, (0.0, 0.9)))
        self.assertFalse(guided(0.5, 1.0, (0.1, 0.9)))
        calls = []

        def model(x, t, c):
            calls.append((round(float(t), 3), bool(c.abs().sum() == 0)))
            return torch.full_like(x, 0.5) if c.abs().sum() else torch.zeros_like(x)

        out = sample_x0(model, (3, 8), torch.ones(2, 4), torch.Generator().manual_seed(1), steps=5, cfg=3.0, interval=(0.1, 0.9))
        self.assertEqual([t for t, neg in calls if neg], [0.2, 0.4, 0.6, 0.8])
        self.assertTrue(torch.allclose(out, torch.full((3, 8), 1.0)))  # 0 + 3 (0.5 - 0) = 1.5, clamped to 1; last t' = 1


class Loading(unittest.TestCase):
    def _write(self, root: Path, name: str, state: dict, dtype=torch.bfloat16, prefix: str = "") -> Path:
        path = root / name
        save_file({prefix + k: v.to(dtype).contiguous() for k, v in state.items()}, str(path))
        return path

    def test_stage_files_by_shape(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            state = tiny_state(CFG)
            for name, dtype, prefix in (("direct3d_v3_1.1_512_bf16.safetensors", torch.bfloat16, ""), ("model.safetensors", torch.float32, ""),
                                        ("wrapped_1024.safetensors", torch.float32, "model.")):
                path = self._write(root, name, state, dtype, prefix)
                res = 1024 if "1024" in name else 512
                d = loaders.describe(path, res, dtype="fp32")
                self.assertEqual(d["prefix"], prefix)
                self.assertEqual(DitConfig.from_json(d["config"]), CFG)
                self.assertEqual(d["resolution"], res)
                module = loaders.load_direct3d(d)
                self.assertEqual(module.x_embedder.weight.dtype, torch.float32)
                for k, v in module.state_dict().items():
                    self.assertTrue(torch.equal(v, state[k].to(dtype).float()), k)

    def test_versions_and_dtypes(self):
        v11 = DitConfig(hidden_size=48, context_dim=24, depth=22, num_heads=4, patch_size=2, decoder_hidden_size=4)
        v10 = DitConfig(hidden_size=48, context_dim=24, depth=17, num_heads=4, patch_size=2, decoder_hidden_size=8)
        with tempfile.TemporaryDirectory() as tmp:
            for cfg, version, dtype in ((v11, "1.1", torch.bfloat16), (v10, "1.0", torch.float16)):
                path = self._write(Path(tmp), f"stage_{version}.safetensors", SparseDiT(cfg).state_dict(), dtype)
                d = loaders.describe(path, 1536)
                self.assertEqual(d["version"], version)
                self.assertEqual(d["config"]["depth"], cfg.depth)
                self.assertEqual(d["dtype"], ("bf16" if version == "1.1" else "fp16") if torch.cuda.is_available() else "fp32")
                self.assertEqual(d["stored"], {torch.bfloat16: "bf16", torch.float16: "fp16"}[dtype])

    def test_refusals(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            state = tiny_state(CFG)
            path = self._write(root, "direct3d_v3_1.1_1024_bf16.safetensors", state)
            with self.assertRaisesRegex(g.UserError, "named as the 1024 stage"):
                loaders.describe(path, 512)
            with self.assertRaisesRegex(g.UserError, "512, 1024 or 1536"):
                loaders.describe(path, 768)
            quant = dict(state)
            quant["blocks.0.attn1.to_q.comfy_quant"] = torch.zeros(4, dtype=torch.uint8)
            with self.assertRaisesRegex(g.Unsupported, "int8"):
                loaders.describe(self._write(root, "q.safetensors", quant), 512)
            with self.assertRaisesRegex(g.ModelLoadError, "not a Direct3D-V3 stage"):
                loaders.describe(self._write(root, "other.safetensors", {"x.weight": torch.zeros(2, 2)}), 512)


def tiny_dinov3(layers: int = 8, gated: bool = True):
    from transformers import DINOv3ViTConfig, DINOv3ViTModel

    torch.manual_seed(3)
    cfg = DINOv3ViTConfig(hidden_size=32, intermediate_size=48, num_hidden_layers=layers, num_attention_heads=1, patch_size=16, num_register_tokens=4,
                          rope_theta=100.0, pos_embed_rescale=2.0, key_bias=False, use_gated_mlp=gated, hidden_act="silu" if gated else "gelu")
    return DINOv3ViTModel(cfg).eval().requires_grad_(False)


class Encoder(unittest.TestCase):
    def test_four_layers_through_the_final_norm(self):
        model = tiny_dinov3()
        pixels = torch.rand(1, 3, 64, 64)
        got = enc.features(model, pixels, 48)
        x = torch.nn.functional.interpolate(pixels, size=(48, 48), mode="bicubic", align_corners=False, antialias=True)
        x = (x - enc.MEAN) / enc.STD
        with torch.no_grad():
            hidden = model(pixel_values=x, output_hidden_states=True).hidden_states
        want = torch.cat([model.norm(hidden[i]) for i in (1, 2, 4, 8)], dim=-1)[0]
        self.assertEqual(tuple(got.shape), (1 + 4 + 9, 128))
        self.assertLess(float((got - want).abs().max()), 1e-5)

    def test_file_config_and_layers(self):
        model = tiny_dinov3()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "dino_v3_vit_h_tiny.safetensors"
            save_file({k.replace("model.layer.", "layer."): v.contiguous() for k, v in model.state_dict().items() if "inv_freq" not in k}, str(path))
            d = enc.describe(path, dtype="fp32")
            self.assertEqual(d["config"]["hidden_act"], "silu")
            self.assertTrue(d["config"]["use_gated_mlp"])
            loaded = enc.load_encoder(d)
            pixels = torch.rand(1, 3, 32, 32)
            self.assertTrue(torch.allclose(enc.features(loaded, pixels, 32), enc.features(model, pixels, 32), atol=1e-6))
        with self.assertRaises(g.ModelLoadError):
            enc.feature_layers(12)
        self.assertEqual(enc.feature_layers(32), (4, 8, 16, 32))

    def test_prepare_crops_composites_and_pads(self):
        rgb = np.zeros((40, 60, 3), dtype=np.uint8)
        rgb[..., 0] = 200  # red
        alpha = np.zeros((40, 60), dtype=np.uint8)
        alpha[10:20, 5:45] = 255  # object box 40 wide, 10 tall
        alpha[10:20, 5] = 128  # half transparent column
        out = enc.prepare(rgb, alpha)
        self.assertEqual(tuple(out.shape), (1, 3, 1536, 1536))
        mid = out[0, :, 768, 768]
        self.assertAlmostEqual(float(mid[2]), 200 / 255, places=2)  # red lands in the last channel (BGR)
        self.assertAlmostEqual(float(mid[0]), 0.0, places=2)
        self.assertTrue(torch.allclose(out[0, :, 10, 768], torch.ones(3)))  # white padding above and below
        half = out[0, :, 768, 0]  # the half-transparent column: 127 (1 - a) + 200 a in red, 127 (1 - a) elsewhere
        a = 128 / 255
        self.assertAlmostEqual(float(half[2]) * 255, int(127 * (1 - a) + 200 * a), delta=2)
        self.assertAlmostEqual(float(half[0]) * 255, int(127 * (1 - a)), delta=2)


class Voxels(unittest.TestCase):
    def test_cube_and_thin_sheet_follow_the_kernel(self):
        for name, (v, f), dim in (("cube", cube_mesh(0.4), 24), ("sheet", sheet_mesh(), 24), ("plane on a voxel face", (torch.tensor(
                [[-0.4, -0.4, 0.0], [0.4, -0.4, 0.0], [0.0, 0.4, 0.0]]), torch.tensor([[0, 1, 2]])), 47)):
            got = set(surface_voxels(v, f, dim).tolist())
            self.assertEqual(got, kernel_voxels(v, f, dim), name)
            self.assertGreater(len(got), 0)

    def test_sheet_is_one_voxel_thick_and_patches_dilate(self):
        v = torch.tensor([[-0.3, -0.3, 0.01], [0.3, -0.3, 0.01], [0.3, 0.3, 0.01], [-0.3, 0.3, 0.01]])
        f = torch.tensor([[0, 1, 2], [0, 2, 3]])
        keys = surface_voxels(v, f, 32)
        z = (keys % 32).unique().tolist()
        self.assertEqual(z, [int((0.01 + 0.5) * 31)])
        coords = voxelize(v, f, 32, 4)
        zp = coords[:, 2].unique().tolist()
        self.assertEqual(zp, [(z[0]) // 4] if (z[0] + 1) // 4 == z[0] // 4 else [z[0] // 4, (z[0] + 1) // 4])

    def test_mesh_patches_centres_scales_and_shrinks(self):
        v, f = cube_mesh(3.0)
        coords, scale = mesh_patches(v + 5.0, f, 32, 4, 10_000)
        self.assertEqual(scale, 1.0)
        self.assertTrue(torch.equal(coords, mesh_patches(v * 0.01, f, 32, 4, 10_000)[0]))  # centred and scaled: place and size do not matter
        self.assertEqual(len(set((coords.amax(0) - coords.amin(0)).tolist())), 1)  # a cube spans the same on every axis
        full = coords.shape[0]
        fewer, scale = mesh_patches(v, f, 32, 4, full - 1)
        self.assertLess(scale, 1.0)
        self.assertLessEqual(fewer.shape[0], full - 1)
        with self.assertRaises(ValueError):
            mesh_patches(torch.zeros(3, 3), torch.tensor([[0, 1, 2]]), 32, 4, 10)


class Surface(unittest.TestCase):
    def _sdf(self, coords: torch.Tensor, res: int, patch: int, fn) -> torch.Tensor:
        local = torch.stack(torch.meshgrid(*[torch.arange(patch)] * 3, indexing="ij"), -1).reshape(1, -1, 3)
        return fn((coords[:, None] * patch + local).float() / (res - 1) - 0.5)

    def test_sparse_marching_cubes_is_dense_marching_cubes_on_a_full_grid(self):
        res, patch = 16, 4
        coords = torch.stack(torch.meshgrid(*[torch.arange(res // patch)] * 3, indexing="ij"), -1).reshape(-1, 3)
        sphere = lambda p: p.norm(dim=-1) - 0.3  # noqa: E731
        v, f = sparse_marching_cubes(self._sdf(coords, res, patch, sphere), coords, res, patch)
        grid = torch.stack(torch.meshgrid(*[torch.arange(res)] * 3, indexing="ij"), -1).float() / (res - 1) - 0.5
        dv, df = marching_cubes(-sphere(grid)[:-1, :-1, :-1], 0.0, lo=-0.5, hi=-0.5 + (res - 2) / (res - 1))
        self.assertEqual(f.shape[0], df.shape[0])
        a = torch.sort(v[f].mean(1).sum(1) * 1000 + v[f].mean(1)[:, 0]).values
        b = torch.sort(dv[df].mean(1).sum(1) * 1000 + dv[df].mean(1)[:, 0]).values
        self.assertLess(float((a - b).abs().max()), 1e-3)
        self.assertGreater(signed_volume(v, f), 0)  # wound outwards
        self.assertEqual(boundary_edge_count(f, v.shape[0]), 0)

    def test_hole_filling_closes_a_cube_and_a_thin_sheet(self):
        plate = torch.tensor([0.3, 0.3, 0.02])  # a sheet about one voxel thick
        for name, fn, res in (("cube", lambda p: p.abs().amax(-1) - 0.3, 32),
                              ("thin sheet", lambda p: ((p - torch.tensor([0.0, 0.0, 0.013])).abs() - plate).amax(-1), 32)):
            coords = torch.stack(torch.meshgrid(*[torch.arange(res // 4)] * 3, indexing="ij"), -1).reshape(-1, 3)
            v, f = sparse_marching_cubes(self._sdf(coords, res, 4, fn), coords, res, 4)
            closed = boundary_edge_count(f, v.shape[0])
            self.assertEqual(closed, 0, name)
            centre = v[f].mean(1)
            top = torch.tensor([0.0, 0.0, float(centre[:, 2].max())])
            near = (centre - top).norm(dim=1) < 0.06  # a hole in the middle of the top face
            holed = f[~near]
            self.assertGreater(boundary_edge_count(holed, v.shape[0]), closed, name)
            filled = fill_holes(v, holed, 0.30)
            self.assertEqual(boundary_edge_count(filled, v.shape[0]), closed, name)
            if closed == 0:
                self.assertAlmostEqual(signed_volume(v, filled), signed_volume(v, f), places=4)

    def test_long_edges_and_open_chains_are_not_filled(self):
        square = np.array([[0.0, 0, 0], [0.1, 0, 0], [0.1, 0.1, 0], [0, 0.1, 0]], dtype=np.float32)
        loops = boundary_loops(np.array([[0, 1], [1, 2], [2, 3], [3, 0]]))
        self.assertEqual(loops, [[0, 1, 2, 3]])
        self.assertEqual(boundary_loops(np.array([[0, 1], [1, 2]])), [])
        keys = np.array([], dtype=np.int64)
        tris = clip_loop(loops[0], square, np.array([0], dtype=np.int64), 0.30)
        self.assertEqual(tris.shape, (2, 3))
        self.assertIsNone(clip_loop(loops[0], square * 10, keys if keys.size else np.array([0], dtype=np.int64), 0.30))
        self.assertIsNone(clip_loop(loops[0], square * 2.5, np.array([0], dtype=np.int64), 0.30))  # sides fit, no diagonal does


if __name__ == "__main__":
    unittest.main()
