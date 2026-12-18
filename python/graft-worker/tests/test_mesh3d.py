"""The 3D pack on small hand-made meshes: clean-up, simplification, the UV atlas, and the noise of the sampling stages.

Run in a worker environment: `python -m unittest discover -s python/graft-worker/tests`."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

PLUGINS = Path(__file__).parents[2] / "plugins"
sys.path[:0] = [str(PLUGINS / "graft-core-nodes" / "src"), str(PLUGINS / "graft-3d" / "src")]

import torch

from graft_3d.bake import box_unwrap, uv_maps, uv_unwrap
from graft_3d.mesh import clean
from graft_3d.mesh.glb import unit_normals
from graft_3d.mesh.mesh import Mesh
from graft_3d.mesh.simplify import simplify
from graft_3d.mesh.voxels import Voxels, voxel_mesh
from graft_3d.trellis2.nodes import _pool
from graft_3d.trellis2.values import Trellis2Latent, draw


def plate(n: int, *missing: tuple[int, int]) -> tuple[torch.Tensor, torch.Tensor]:
    """A flat plate of n x n cells (two triangles each) without the `missing` cells."""
    xy = torch.stack(torch.meshgrid(torch.arange(n + 1), torch.arange(n + 1), indexing="ij"), dim=-1).reshape(-1, 2)
    vertices = torch.cat([xy, torch.zeros(len(xy), 1)], dim=1).float()
    faces = []
    for i in range(n):
        for j in range(n):
            if (i, j) not in missing:
                a, b, c, d = i * (n + 1) + j, (i + 1) * (n + 1) + j, (i + 1) * (n + 1) + j + 1, i * (n + 1) + j + 1
                faces += [(a, b, c), (a, c, d)]
    return vertices, torch.tensor(faces)


def blocks(n: int) -> tuple[torch.Tensor, torch.Tensor]:
    """The stepped surface of a ball of voxels, one vertex per grid point: closed, all faces along the axes."""
    c = torch.stack(torch.meshgrid(*[torch.arange(n)] * 3, indexing="ij"), dim=-1).reshape(-1, 3)
    mesh = voxel_mesh(Voxels(c[((c - (n - 1) / 2).norm(dim=1) < n / 2)], n))
    points, index = torch.unique((mesh.vertices + 0.5).mul(n).round(), dim=0, return_inverse=True)
    return points, index[mesh.faces]


def volume(v: torch.Tensor, f: torch.Tensor) -> float:
    p = v[f].double()
    return float((p[:, 0] * torch.linalg.cross(p[:, 1], p[:, 2])).sum() / 6)


class FillHoles(unittest.TestCase):
    def test_small_holes_close_beside_loops_that_stay_open(self):
        # Two cells that touch at a corner give a boundary that is no simple loop: it stays open. The last cell is a plain hole.
        pairs = [(i + k, j + k) for i in range(1, 14, 3) for j in range(1, 17, 3) for k in (0, 1)]
        vertices, faces = plate(20, *pairs, (18, 18))
        before = clean.boundary_edge_count(faces, len(vertices))
        v, f, _ = clean.fill_holes(vertices, faces, 4.5)
        self.assertEqual(len(v), len(vertices) + 1)
        self.assertEqual(clean.boundary_edge_count(f, len(v)), before - 4)

    def test_a_loose_sheet_gets_no_back(self):
        vertices, faces = plate(2)
        self.assertEqual(len(clean.fill_holes(vertices, faces, 100.0)[1]), len(faces))


class SplitSheets(unittest.TestCase):
    def test_three_sheets_on_one_edge_stay_whole(self):
        # Vertices 0 and 1 are the shared edge; two triangles of every sheet hang on it.
        vertices = torch.tensor([[0, 0, 0], [0, 0, 1], [1, 0, 0], [1, 0, 1], [0, 1, 0], [0, 1, 1], [-1, -1, 0], [-1, -1, 1]]).float()
        faces = torch.tensor([[0, 2, 1], [2, 3, 1], [0, 4, 1], [4, 5, 1], [0, 6, 1], [6, 7, 1]])
        v, f = clean.clean(vertices, faces)
        self.assertEqual(len(f), 6)
        self.assertTrue(torch.equal(v[f], vertices[faces]))
        self.assertLessEqual(int(clean.unique_edges(f, len(v))[2].max()), 2)
        self.assertEqual(len(torch.unique(clean.face_components(f, len(v)))), 3)


class Normals(unittest.TestCase):
    def test_a_sheet_with_two_sides_has_unit_normals(self):
        mesh = Mesh(torch.tensor([[0.0, 0, 0], [1, 0, 0], [0, 1, 0]]), torch.tensor([[0, 1, 2], [0, 2, 1]]), normals=torch.zeros(3, 3))
        n = unit_normals(mesh)
        self.assertTrue(torch.allclose(n.norm(dim=1), torch.ones(3)))
        self.assertTrue(torch.allclose(n[:, 2].abs(), torch.ones(3)))


class Simplify(unittest.TestCase):
    def test_a_stepped_surface_reaches_the_target(self):
        vertices, faces = blocks(24)
        v, f, _ = simplify(vertices, faces, len(faces) // 3)
        self.assertLessEqual(len(f), len(faces) // 3)
        self.assertEqual(clean.boundary_edge_count(f, len(v)), clean.boundary_edge_count(faces, len(vertices)))
        self.assertAlmostEqual(volume(v, f) / volume(vertices, faces), 1.0, delta=0.02)

    def test_an_open_sheet_keeps_its_outline(self):
        vertices, faces = plate(16)
        v, f, _ = simplify(vertices, faces, 20)
        self.assertLessEqual(len(f), 20)
        self.assertAlmostEqual(float(clean.face_areas(v, f).sum()), 256.0, delta=0.01)


class Unwrap(unittest.TestCase):
    def check(self, atlas, vertices: torch.Tensor, faces: torch.Tensor):
        self.assertTrue(torch.equal(atlas.vmap[atlas.uv_faces], faces))
        self.assertTrue(bool(((atlas.uvs >= 0) & (atlas.uvs <= 1)).all()))
        maps = uv_maps(vertices[atlas.vmap], atlas.uv_faces, atlas.uvs, None, 256)
        self.assertEqual(len(torch.unique(maps.tri_id[maps.mask])), len(faces))  # every face has texels of its own

    def test_box_projection_gives_every_face_its_place(self):
        vertices, faces = blocks(8)
        atlas = box_unwrap(vertices, faces, resolution=256)
        self.check(atlas, vertices, faces)
        self.assertGreater(atlas.charts, 5)

    def test_xatlas_runs_in_its_own_process(self):
        vertices, faces = blocks(8)
        calls = []
        self.check(uv_unwrap(vertices, faces, resolution=256, padding=2, check=lambda: calls.append(1)), vertices, faces)
        with self.assertRaises(KeyboardInterrupt):
            uv_unwrap(*blocks(40), resolution=256, check=self.stop)

    @staticmethod
    def stop():
        raise KeyboardInterrupt


class Frames(unittest.TestCase):
    def test_each_family_keeps_its_own_lattice(self):
        fine = torch.tensor([[0, 255, 511], [4, 8, 500]])
        self.assertEqual(_pool(fine, 512, 64, "z").tolist(), [[0, 1, 62], [0, 31, 63]])  # floor((c + 0.5) / 512 * 64)
        self.assertEqual(_pool(fine, 512, 64, "y").tolist(), [[0, 31, 63], [1, 1, 62]])  # round((c + 0.5) / 512 * 63)

    def test_the_up_axis_travels_with_the_latent(self):
        latent = Trellis2Latent(torch.zeros(1, 32), torch.zeros(1, 3), 4, "shape", 64, up="y")
        self.assertEqual(Trellis2Latent.from_bundle(*latent.to_bundle()).up, "y")


class Noise(unittest.TestCase):
    def test_stages_with_one_seed_share_no_noise(self):
        class Context:
            def noise(self, seed, shape):
                return torch.randn(shape, generator=torch.Generator().manual_seed(seed))

        gen = torch.Generator().manual_seed(42)
        release = [torch.randn(1, 8, 4, 4, 4, generator=gen), torch.randn(9, 32, generator=gen), torch.randn(9, 32, generator=gen)]
        voxels = Voxels.from_bundle(*Voxels(torch.zeros(9, 3), 4, drawn=8 * 64).to_bundle())
        shape, drawn = draw(Context(), 42, voxels.drawn, 9, 32)
        latent = Trellis2Latent.from_bundle(*Trellis2Latent(shape, voxels.coords, 4, "shape", 64, drawn).to_bundle())
        texture, _ = draw(Context(), 42, latent.drawn, 9, 32)
        self.assertTrue(torch.equal(shape, release[1]))
        self.assertTrue(torch.equal(texture, release[2]))


if __name__ == "__main__":
    unittest.main()
