"""The 3D pack on small hand-made meshes: clean-up, simplification, the UV atlas, and the noise of the sampling stages.

Run in a worker environment: `python -m unittest discover -s python/graft-worker/tests`."""

from __future__ import annotations

import math
import sys
import tempfile
import unittest
from pathlib import Path

PLUGINS = Path(__file__).parents[2] / "plugins"
sys.path[:0] = [str(PLUGINS / "graft-core-nodes" / "src"), str(PLUGINS / "graft-3d" / "src")]

import torch
from PIL import Image

from graft_3d.bake import UVMaps, back_project, box_unwrap, clean_edges, fill_along, fill_surface, orbit_cameras, render_views, uv_maps, uv_unwrap
from graft_3d.hunyuan3d.config import Conventions
from graft_3d.hunyuan3d.dit import Attention
from graft_3d.hunyuan3d.paint.bake import bake
from graft_3d.hunyuan3d.paint.config import Conventions as PaintConventions
from graft_3d.hunyuan3d.paint.pipeline import gltf_metallic_roughness
from graft_3d.hunyuan3d.paint.unet import Block, PaintState, _Holder, rope_3d, rope_dims
from graft_3d.hunyuan3d.paint.views import DEFAULT_VIEWS, parse_views, render, voxel_indices
from graft_3d.mesh import clean
from graft_3d.mesh.glb import to_glb, unit_normals
from graft_3d.mesh.mesh import Mesh
from graft_3d.mesh.obj import write_obj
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


class Pixal3DCamera(unittest.TestCase):
    def test_the_field_of_view_is_that_of_the_crop(self):
        # A photo of 69 degrees; the object fills the middle 40 % of its width. The crop's own angle puts every point where the photo
        # shows it, the photo's angle does not.
        from graft_3d.pixal3d import camera

        share, photo = 0.4, math.radians(69.0)
        crop = 2 * math.atan(math.tan(photo / 2) * share)
        c2w = camera.front(camera.distance_for_fov(crop))
        points = (torch.rand(200, 3, generator=torch.Generator().manual_seed(0)) - 0.5) * 0.8
        size = 4096  # the pixel centres differ by half a pixel between the two pictures
        seen = camera.project(points, c2w, photo, size) / share
        self.assertLess(float((camera.project(points, c2w, crop, size) - seen).abs().max()), 1e-3)
        self.assertGreater(float((camera.project(points, c2w, photo, size) - seen).abs().max()), 0.3)

    def test_new_workflows_start_at_20_degrees_and_saved_ones_keep_theirs(self):
        import json

        repo = Path(__file__).resolve().parents[3]
        for path in ("assets/templates/pixal3d-image-to-3d.graft", "python/plugins/graft-3d/examples/pixal3d-image-1024.graft"):
            nodes = json.loads((repo / path).read_text(encoding="utf-8"))["nodes"]
            fov = [n["inputs"]["fov"] for n in nodes.values() if n["type"].endswith("/Pixal3DImagePrompt")]
            self.assertEqual(fov, [{"value": 20}], path)
        manifest = json.loads((repo / "python/plugins/graft-3d/graft-plugin.json").read_text(encoding="utf-8"))
        node = next(n for n in manifest["nodes"] if n["id"] == "Pixal3DImagePrompt")
        # A workflow that leaves the input unset takes the node's default, so that one may not move.
        self.assertEqual(next(i for i in node["inputs"] if i["name"] == "fov")["default"], 49.13)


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


class Obj(unittest.TestCase):
    def test_metal_and_roughness_are_pictures_of_their_own(self):
        packed = torch.tensor([0.0, 0.2, 0.8]).expand(4, 4, 3)
        mesh = Mesh(torch.eye(3), torch.tensor([[0, 1, 2]]), uvs=torch.rand(3, 2), textures={"base_color": packed, "metallic_roughness": packed})
        with tempfile.TemporaryDirectory() as folder:
            written = [p.name for p in write_obj(mesh, Path(folder) / "m.obj")]
            self.assertEqual(written, ["m.obj", "m.mtl", "m_base_color.png", "m_metallic.png", "m_roughness.png"])
            lines = (Path(folder) / "m.mtl").read_text(encoding="utf-8").splitlines()
            for key, level in (("metallic", 204), ("roughness", 51)):
                self.assertIn(f"{'map_Pm' if key == 'metallic' else 'map_Pr'} m_{key}.png", lines)
                with Image.open(Path(folder) / f"m_{key}.png") as picture:
                    self.assertEqual(picture.convert("RGB").getpixel((1, 1)), (level,) * 3)


class Polygons(unittest.TestCase):
    """Quads of Remesh: the value keeps them through a transfer, OBJ writes them, GLB marks them."""

    def mesh(self) -> Mesh:
        v = torch.tensor([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [2, 0, 0], [2, 1, 0], [3, 0, 0]]).float()
        quads = [[0, 1, 2, 3], [1, 4, 5, 2]]
        faces = [t for q in quads for t in ([q[0], q[1], q[2]], [q[0], q[2], q[3]])] + [[4, 6, 5]]
        return Mesh(v, torch.tensor(faces), polygons=torch.tensor([0, 0, 1, 1, 2]), up="z", name="strip")

    def test_transfer_and_files(self):
        import json
        import struct

        from graft_worker.transfer.bundles import from_bundle, to_bundle

        tensors, meta = to_bundle(self.mesh())
        self.assertEqual((tensors["polygons"].dtype, meta["kind"]), (torch.int32, "graft.mesh3d.mesh"))
        mesh = from_bundle(tensors, json.loads(json.dumps(meta)))
        self.assertEqual(mesh.polygon_faces(), [[0, 1, 2, 3], [1, 4, 5, 2], [4, 6, 5]])
        self.assertIn("3 faces (5 triangles)", mesh.summary())
        with tempfile.TemporaryDirectory() as d:
            text = write_obj(mesh, Path(d) / "strip.obj")[0].read_text(encoding="utf-8")
        self.assertEqual([line for line in text.splitlines() if line.startswith("f ")], ["f 1 2 3 4", "f 2 5 6 3", "f 5 7 6"])
        glb = to_glb(mesh)
        doc = json.loads(glb[20 : 20 + struct.unpack("<I", glb[12:16])[0]])
        self.assertEqual(doc["extensionsUsed"], ["FB_ngon_encoding"])
        self.assertIn("FB_ngon_encoding", doc["meshes"][0]["primitives"][0]["extensions"])

    def test_what_the_encoding_cannot_say_is_left_out(self):
        v = self.mesh().vertices
        mesh = Mesh(v, torch.tensor([[1, 2, 3], [1, 3, 0], [1, 4, 5], [1, 5, 2]]), polygons=torch.tensor([0, 0, 1, 1]))
        self.assertNotIn(b"FB_ngon_encoding", to_glb(mesh))  # both quads start at vertex 1
        self.assertNotIn(b"FB_ngon_encoding", to_glb(Mesh(v, mesh.faces)))

    def test_only_fans_are_polygons(self):
        v, f = self.mesh().vertices, self.mesh().faces
        for polygons in ([0, 0, 0, 1, 2], [1, 1, 2, 2, 3], [0, 0, 2, 2, 3], [0, 0, 1]):
            with self.assertRaises(ValueError):
                Mesh(v, f, polygons=torch.tensor(polygons))


class Simplify(unittest.TestCase):
    def test_a_stepped_surface_reaches_the_target(self):
        vertices, faces = blocks(24)
        v, f, _ = simplify(vertices, faces, len(faces) // 3)
        self.assertLessEqual(len(f), len(faces) // 3)
        self.assertEqual(clean.boundary_edge_count(f, len(v)), clean.boundary_edge_count(faces, len(vertices)))
        self.assertAlmostEqual(volume(v, f) / volume(vertices, faces), 1.0, delta=0.02)

    @unittest.skipUnless(torch.cuda.is_available(), "needs a card: a CPU always adds in order")
    def test_a_card_gives_the_same_mesh_every_time(self):
        vertices, faces = (t.cuda() for t in blocks(32))
        first, again = (simplify(vertices, faces, len(faces) // 5) for _ in range(2))
        self.assertTrue(torch.equal(first[0], again[0]) and torch.equal(first[1], again[1]))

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

    def test_a_face_smaller_than_a_texel_still_gets_one(self):
        uvs = torch.tensor([[0.0, 0.5], [0.4, 0.5], [0.0, 0.9], [0.8, 0.2], [0.801, 0.2], [0.8, 0.201]])
        maps = uv_maps(torch.rand(6, 3), torch.tensor([[0, 1, 2], [3, 4, 5]]), uvs, None, 32)
        self.assertEqual(int((maps.tri_id == 1).sum()), 1)
        self.assertEqual(int(maps.tri_id[int((1 - 0.2003) * 32), int(0.8003 * 32)]), 1)

    @staticmethod
    def stop():
        raise KeyboardInterrupt


class Hunyuan3D(unittest.TestCase):
    def test_the_three_projections_are_one_split_per_head(self):
        torch.manual_seed(0)
        heads, size, dim = 4, 8, 32
        attn = Attention(dim, heads, Conventions())
        x = torch.randn(1, 5, dim)
        fused = torch.cat([attn.to_q.weight, attn.to_k.weight, attn.to_v.weight])  # one projection of 3 x dim rows
        out = []
        for h in range(heads):
            q, k, v = (x[0] @ fused[(3 * h + part) * size : (3 * h + part + 1) * size].T for part in range(3))
            out.append((attn.q_norm(q) @ attn.k_norm(k).T / size**0.5).softmax(-1) @ v)
        self.assertTrue(torch.allclose(attn(x)[0], attn.out_proj(torch.cat(out, dim=-1)), atol=1e-5))

    def test_rotary_positions_follow_the_distance_between_tokens(self):
        self.assertEqual(rope_dims(64), (24, 24, 16))
        x = torch.randn(1, 1, 1, 64).expand(1, 1, 3, 64)
        at = torch.tensor([[[1, 2, 3], [5, 2, 3], [9, 2, 3]]])
        near, far = rope_3d(x, at), rope_3d(x, at + 40)
        self.assertTrue(torch.allclose(near @ near.transpose(-1, -2), far @ far.transpose(-1, -2), atol=1e-3))
        self.assertTrue(torch.allclose(near[..., 24:], near[..., :1, 24:]))  # y and z did not move
        self.assertTrue(torch.allclose(near[..., 0::2] ** 2 + near[..., 1::2] ** 2, x[..., 0::2] ** 2 + x[..., 1::2] ** 2, atol=1e-4))

    def test_both_materials_read_the_reference_through_every_head(self):
        # The two value projections are one vector before the split into heads: head h attends with channels of both.
        from diffusers.models.attention import BasicTransformerBlock

        torch.manual_seed(0)
        heads, size, dim = 4, 8, 32
        block = Block(BasicTransformerBlock(dim, heads, size, cross_attention_dim=dim), "b", _Holder(), paint=True)
        r, x, ref = block.attn_refview, torch.randn(2, 5, dim), torch.randn(1, 7, dim)  # rows: albedo, metallic-roughness
        joined = torch.cat([r.to_v(ref), r.processor.to_v_mr(ref)], dim=-1)[0]
        albedo, mr = [], []
        for h in range(heads):
            q, k = r.to_q(x[0])[:, h * size : (h + 1) * size], r.to_k(ref[0])[:, h * size : (h + 1) * size]
            read = (q @ k.T / size**0.5).softmax(-1) @ joined[:, 2 * h * size : 2 * (h + 1) * size]
            albedo.append(read[:, :size]), mr.append(read[:, size:])
        want = torch.stack([r.to_out[0](torch.cat(albedo, -1)), r.processor.to_out_mr[0](torch.cat(mr, -1))])
        self.assertTrue(torch.allclose(block._refview(x, ref, PaintState(views=1, materials=2)), want, atol=1e-5))

    def test_the_paint_model_reads_z_up_maps_and_token_positions(self):
        vertices, faces = blocks(6)
        views = render(vertices + torch.tensor([0.0, 3.0, 0.0]), faces, parse_views(DEFAULT_VIEWS), "+z", 64, PaintConventions())
        front, top = views.normal[0][32, 32], views.normal[4][32, 32]
        self.assertTrue(torch.allclose(front, torch.tensor([0.5, 0.0, 0.5]), atol=0.02))  # the front faces -y
        self.assertTrue(torch.allclose(top, torch.tensor([0.5, 0.5, 1.0]), atol=0.02))
        self.assertTrue(bool((views.normal[~views.mask] == 0.5).all()))
        points, mask = torch.full((1, 4, 4, 3), 0.5), torch.zeros(1, 4, 4, dtype=torch.bool)
        mask[0, 0, 0] = True  # one pixel of the first token: its position, not a mean with the empty ones
        self.assertEqual(voxel_indices(points, mask, 2, 8)[0].tolist(), [[11] * 3, [0] * 3, [0] * 3, [0] * 3])

    def test_unseen_texels_take_the_colour_of_the_surface_around_them(self):
        # Texels lie in the atlas in a random order, so only their places in space tell which colour fits. A black plate that
        # faces the other way lies right behind.
        torch.manual_seed(0)
        position = torch.rand(64 * 64, 3)
        position[:, 2] = 0
        behind = torch.rand(64 * 64) > 0.5
        position[behind, 2] = -0.001
        color = (0.2 + 0.8 * (position[:, :1] > 0.5).float() * ~behind[:, None]).expand(-1, 3)
        seen = torch.rand(64 * 64) > 0.4
        normal = torch.tensor([0.0, 0.0, 1.0]) * (1.0 - 2.0 * behind[:, None])
        maps = UVMaps(torch.ones(64, 64, dtype=torch.bool), torch.zeros(64, 64, dtype=torch.long), position.view(64, 64, 3), normal.view(64, 64, 3))
        filled = fill_surface((color * seen[:, None]).view(64, 64, 3), seen.view(64, 64), maps, cells=32).view(-1, 3)
        self.assertTrue(torch.equal(filled[seen], color[seen]))
        inner = ~seen & ((position[:, 0] - 0.5).abs() > 0.1)
        self.assertLess(float((filled[inner] - color[inner]).abs().max()), 0.01)

    def test_a_hidden_side_takes_the_colour_of_its_own_part(self):
        # A red post on a white floor; a grey plate hangs right beside the post's hidden side.
        floor, post, plate = (3000, (1.0, 1.0, 1.0)), (6000, (0.8, 0.0, 0.0)), (1500, (0.5, 0.5, 0.5))
        torch.manual_seed(0)
        p0 = torch.rand(floor[0], 3) * torch.tensor([2.0, 2.0, 0.0]) - torch.tensor([1.0, 1.0, 0.0])
        p0 = p0[p0[:, :2].abs().amax(1) > 0.2]
        turn = torch.randint(0, 4, (post[0],))
        out = torch.tensor([[1.0, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 0]])
        p1 = out[turn] * 0.2 + out[(turn + 1) % 4] * (torch.rand(post[0], 1) * 0.4 - 0.2) + torch.tensor([0, 0, 1.0]) * torch.rand(post[0], 1)
        p2 = torch.rand(plate[0], 3) * torch.tensor([0.0, 0.4, 0.6]) + torch.tensor([0.3, -0.2, 0.2])
        position = torch.cat([p0, p1, p2])
        normal = torch.cat([torch.tensor([[0.0, 0, 1]]).expand(len(p0), 3), out[turn], torch.tensor([[-1.0, 0, 0]]).expand(len(p2), 3)])
        color = torch.cat([torch.tensor([c]).expand(n, 3) for n, c in ((len(p0), floor[1]), (len(p1), post[1]), (len(p2), plate[1]))])
        hidden = torch.cat([torch.zeros(len(p0), dtype=torch.bool), turn == 0, torch.zeros(len(p2), dtype=torch.bool)])
        n = len(position)
        maps = UVMaps(torch.ones(1, n, dtype=torch.bool), torch.zeros(1, n, dtype=torch.long), position[None], normal[None])
        filled, has = fill_along((color * ~hidden[:, None])[None], ~hidden[None], maps, cells=32)
        self.assertTrue(bool(has.all()))
        self.assertTrue(torch.equal(filled[0][~hidden], color[~hidden]))
        self.assertLess(float((filled[0][hidden] - color[hidden]).abs().mean()), 0.05)
        self.assertGreater(float((fill_surface((color * ~hidden[:, None])[None], ~hidden[None], maps, cells=32)[0][hidden] - color[hidden]).abs().mean()), 0.05)

    def test_outlines_keep_the_colour_of_their_own_side(self):
        # A red bar before a blue wall, on grey, painted softly; a thin wire has no inside to take a colour from.
        depth = torch.full((1, 48, 48), torch.inf)
        depth[0, 4:44, 4:44] = 2.0
        depth[0, 4:44, 18:30] = 1.0
        wire = torch.zeros(48, 48, dtype=torch.bool)
        wire[46, 4:44] = True
        depth[0][wire] = 1.0
        paint = torch.where((depth == 2.0)[..., None], torch.tensor([0.0, 0, 1]), torch.where((depth == 1.0)[..., None], torch.tensor([1.0, 0, 0]), torch.full((3,), 0.5)))
        soft = torch.nn.functional.avg_pool2d(paint.permute(0, 3, 1, 2), 5, stride=1, padding=2, count_include_pad=False).permute(0, 2, 3, 1)
        clean_ = clean_edges(soft, depth, 2, tol=0.05)
        object_ = torch.isfinite(depth) & ~wire
        self.assertGreater(float((soft - paint)[object_].abs().max()), 0.3)
        self.assertLess(float((clean_ - paint)[object_].abs().max()), 1e-4)
        self.assertTrue(torch.equal(clean_[0][wire], soft[0][wire]))

    def test_an_occluder_leaves_no_outline_on_what_is_behind_it(self):
        # A small red plate in front of a large grey one; the picture is soft along the red plate's edge, as a painted one is.
        big, small = torch.tensor([[-1.0, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]]), torch.tensor([[-0.3, -0.3, 0.5], [0.3, -0.3, 0.5], [0.3, 0.3, 0.5], [-0.3, 0.3, 0.5]])
        vertices, faces = torch.cat([big, small]), torch.tensor([[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]])
        uvs = torch.cat([big[:, :2] * 0.24 + 0.25, small[:, :2] * 0.24 + 0.75])
        maps = uv_maps(vertices, faces, uvs, None, 256)
        camera = orbit_cameras([(0.0, 0.0)], radius=3.0, ortho_half_height=1.0)
        red = render_views(vertices, faces, camera, 128).tri_id[0] >= 2
        soft = torch.nn.functional.avg_pool2d(red.float()[None, None], 3, stride=1, padding=1)[0, 0, :, :, None]
        picture = (soft * torch.tensor([1.0, 0, 0]) + (1 - soft) * 0.5)[None]
        texture, weight = back_project(picture, camera, vertices, faces, maps, edge=2)
        plate = (weight > 0) & (maps.tri_id < 2)
        self.assertGreater(int(plate.sum()), 10000)
        self.assertTrue(torch.allclose(texture[plate], torch.full((3,), 0.5), atol=1e-3))

    def test_a_bake_keeps_the_colours_of_the_views(self):
        vertices, faces = blocks(8)
        views = render(vertices, faces, parse_views(DEFAULT_VIEWS), "+z", 128, PaintConventions())
        painted = torch.where(views.mask[..., None], torch.tensor([0.2, 0.6, 0.9]), torch.full((3,), 0.5))
        model_mr = torch.where(views.mask[..., None], torch.tensor([0.75, 0.25, 0.0]), torch.full((3,), 0.5))
        mesh, summary = bake(Mesh(vertices, faces), views, painted, gltf_metallic_roughness(model_mr), size=256)
        self.assertLess(summary["charts"], len(faces) // 4)
        for slot, want in (("base_color", [0.2, 0.6, 0.9]), ("metallic_roughness", [0.0, 0.25, 0.75])):  # glTF: G rough, B metal
            off = (mesh.textures[slot] - torch.tensor(want)).abs().amax(-1)
            self.assertGreater(float((off < 0.05).float().mean()), 0.97, slot)  # silhouettes may mix in some background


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
