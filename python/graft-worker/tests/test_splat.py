"""The splat value of the 3D pack: PLY and SPZ files both ways, the refusals, and the pure-PyTorch rasteriser against a plain
per-pixel reading of its rules, against the Rust viewer's fixture pictures, across axes, devices and autograd; and the four nodes.

Run in a worker environment: `python -m unittest discover -s python/graft-worker/tests`."""

from __future__ import annotations

import gzip
import json
import math
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).parents[3]
PLUGINS = ROOT / "python" / "plugins"
sys.path[:0] = [str(PLUGINS / "graft-core-nodes" / "src"), str(PLUGINS / "graft-3d" / "src")]

import graft as g
import numpy as np
import torch
from PIL import Image

from graft_3d.splat import Splat
from graft_3d.splat import rasterize as R
from graft_3d.splat import spz
from graft_3d.splat.nodes import load_splat, preview_splat, render_splat, save_splat
from graft_3d.splat.ply import PlyError, read_ply, write_ply
from graft_3d.splat.spz import SpzError, read_spz, write_spz

FIXTURES = ROOT / "crates" / "graft-ui" / "src" / "media" / "splat" / "fixtures"
FIELDS = ("means", "scales", "quats", "opacities", "sh0", "shN")


def random_splat(n: int = 40, degree: int = 3, seed: int = 0, **kw) -> Splat:
    g_ = torch.Generator().manual_seed(seed)
    k = {0: 0, 1: 3, 2: 8, 3: 15}[degree]
    return Splat(torch.randn(n, 3, generator=g_) * 0.5, -2.5 + 0.4 * torch.randn(n, 3, generator=g_), torch.randn(n, 4, generator=g_),
                 -1 + 4 * torch.rand(n, generator=g_), 2 * torch.rand(n, 3, generator=g_) - 1, 0.25 * torch.randn(n, k, 3, generator=g_)
                 .clamp(-0.9, 0.9), **kw)


def inria_ply(path: Path, splat: Splat, endian: str = "binary_little_endian") -> None:
    """A PLY as the 3DGS release writes it (no Graft comment), from plain NumPy."""
    n, k = splat.count, splat.shN.shape[1]
    names = ["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2", *[f"f_rest_{i}" for i in range(3 * k)], "opacity",
             "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
    rest = splat.shN.permute(0, 2, 1).reshape(n, -1)
    data = torch.cat([splat.means, torch.zeros(n, 3), splat.sh0, rest, splat.opacities[:, None], splat.scales, splat.quats * 2.0], 1)
    head = f"ply\nformat {endian} 1.0\nelement vertex {n}\n" + "".join(f"property float {p}\n" for p in names) + "end_header\n"
    path.write_bytes(head.encode() + data.numpy().astype("<f4" if "little" in endian else ">f4").tobytes())


class Files(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)

    def test_a_ply_round_trips_bit_for_bit(self):
        for degree in (0, 1, 2, 3):
            s = random_splat(degree=degree, axes="opengl", up=(0, 0, 1), antialiased=True)
            write_ply(s, self.dir / "a.ply")
            t = read_ply(self.dir / "a.ply")
            for f in FIELDS:
                self.assertTrue(torch.equal(getattr(s, f), getattr(t, f)), f"degree {degree}: {f}")
            self.assertEqual((t.axes, t.up, t.antialiased, t.sh_degree), ("opengl", (0.0, 0.0, 1.0), True, degree))
            write_ply(t, self.dir / "b.ply")
            self.assertEqual((self.dir / "a.ply").read_bytes(), (self.dir / "b.ply").read_bytes())

    def test_the_rust_viewer_reads_and_writes_the_same_bytes(self):
        # The fixture is what Python wrote; the Rust test writes it again byte for byte (media/splat/load.rs).
        s = read_ply(FIXTURES / "scene.ply")
        write_ply(s, self.dir / "again.ply")
        self.assertEqual((self.dir / "again.ply").read_bytes(), (FIXTURES / "scene.ply").read_bytes())

    def test_a_3dgs_release_ply_reads_in_opencv_axes_with_unit_rotations(self):
        s = random_splat()
        inria_ply(self.dir / "point_cloud.ply", s)
        t = read_ply(self.dir / "point_cloud.ply")
        self.assertEqual((t.axes, t.up, t.antialiased), ("opencv", (0.0, -1.0, 0.0), False))
        self.assertLess(float((t.quats - s.quats).abs().max()), 1e-6)
        self.assertLess(float((t.quats.norm(dim=1) - 1).abs().max()), 1e-6)
        self.assertTrue(torch.equal(t.means, s.means) and torch.equal(t.shN, s.shN))

    def test_other_plys_are_refused_with_a_sentence(self):
        mesh = "ply\nformat binary_little_endian 1.0\nelement vertex 3\nproperty float x\nproperty float y\nproperty float z\n" \
               "element face 1\nproperty list uchar int vertex_indices\nend_header\n"
        cases = {
            "mesh.ply": (mesh.encode() + bytes(36 + 13), "not a 3D Gaussian splat"),
            "ascii.ply": (b"ply\nformat ascii 1.0\nelement vertex 0\nend_header\n", "a ascii PLY"),
            "packed.ply": (b"ply\nformat binary_little_endian 1.0\nelement chunk 1\nproperty float min_x\nelement vertex 1\n"
                           b"property uint packed_position\nend_header\n", "compressed PLY"),
            "text.ply": (b"hello", "is not a PLY"),
            "endless.ply": (b"ply\nformat binary_little_endian 1.0\n" + b"comment x\n" * 8000, "does not end"),
        }
        for name, (raw, says) in cases.items():
            (self.dir / name).write_bytes(raw)
            with self.assertRaises(PlyError) as e:
                read_ply(self.dir / name)
            self.assertIn(says, str(e.exception), name)
            self.assertTrue(str(e.exception).startswith(name), name)
        inria_ply(self.dir / "big.ply", random_splat(), "binary_big_endian")
        with self.assertRaisesRegex(PlyError, "binary_big_endian PLY"):
            read_ply(self.dir / "big.ply")
        write_ply(random_splat(), self.dir / "cut.ply")
        raw = (self.dir / "cut.ply").read_bytes()
        (self.dir / "cut.ply").write_bytes(raw[:-10])
        with self.assertRaisesRegex(PlyError, "cut short"):
            read_ply(self.dir / "cut.ply")
        (self.dir / "axes.ply").write_bytes(raw.replace(b"axes=opencv", b"axes=yzx!!!"))
        with self.assertRaisesRegex(PlyError, "names the axes"):
            read_ply(self.dir / "axes.ply")
        odd = raw.replace(b"property float f_rest_44\n", b"")
        (self.dir / "odd.ply").write_bytes(odd)
        with self.assertRaisesRegex(PlyError, "44 f_rest properties"):
            read_ply(self.dir / "odd.ply")

    def test_an_spz_round_trips_within_its_quantisation_in_opengl_axes(self):
        s = random_splat(200, antialiased=True)
        write_spz(s, self.dir / "a.spz")
        raw = gzip.decompress((self.dir / "a.spz").read_bytes())
        magic, version, n, degree, bits, flags, _ = struct.unpack("<IIIBBBB", raw[:16])
        self.assertEqual((magic, version, n, degree, bits, flags), (spz.MAGIC, 3, 200, 3, 12, 1))
        t = read_spz(self.dir / "a.spz")
        self.assertEqual((t.axes, t.up, t.antialiased), ("opengl", (0.0, 1.0, 0.0), True))
        t = t.with_axes("opencv")
        self.assertLessEqual(float((t.means - s.means).abs().max()), 0.5 / 4096 + 1e-6)
        self.assertLessEqual(float((t.scales - s.scales).abs().max()), 0.5 / 16 + 1e-5)
        self.assertLessEqual(float((t.sh0 - s.sh0).abs().max()), 0.5 / (0.15 * 255) + 1e-5)
        self.assertLessEqual(float((torch.sigmoid(t.opacities) - torch.sigmoid(s.opacities)).abs().max()), 0.5 / 255 + 1e-5)
        self.assertLessEqual(float((t.shN[:, :3] - s.shN[:, :3]).abs().max()), 4.5 / 128 + 1e-5)
        self.assertLessEqual(float((t.shN[:, 3:] - s.shN[:, 3:]).abs().max()), 8.5 / 128 + 1e-5)
        dots = (t.quats * s.quats).sum(1).abs()
        self.assertGreater(float(dots.min()), 1 - 1e-4)

    def test_older_spz_versions_read(self):
        s = random_splat(30, degree=1).with_axes("opengl")
        n = s.count
        q = s.quats.numpy()
        q = q * np.where(q[:, :1] < 0, -1, 1)
        rot = np.clip(np.round((q[:, 1:] + 1) * 127.5), 0, 255).astype(np.uint8)
        alphas = np.clip(np.round(torch.sigmoid(s.opacities).numpy() * 255), 0, 255).astype(np.uint8)
        colors = np.clip(np.round(s.sh0.numpy() * 0.15 * 255 + 127.5), 0, 255).astype(np.uint8)
        scales = np.clip(np.round((s.scales.numpy() + 10) * 16), 0, 255).astype(np.uint8)
        sh = np.clip(np.round(s.shN.numpy() * 128 + 128), 0, 255).astype(np.uint8)
        for version, pos in [(1, s.means.numpy().astype("<f2").tobytes()), (2, None)]:
            if pos is None:
                fixed = np.round(s.means.numpy() * 4096).astype(np.int64).reshape(-1)
                pos = np.stack([fixed & 255, (fixed >> 8) & 255, (fixed >> 16) & 255], 1).astype(np.uint8).tobytes()
            body = struct.pack("<IIIBBBB", spz.MAGIC, version, n, 1, 12, 0, 0) + pos + alphas.tobytes() + colors.tobytes() + \
                scales.tobytes() + rot.tobytes() + sh.tobytes()
            (self.dir / f"v{version}.spz").write_bytes(gzip.compress(body))
            t = read_spz(self.dir / f"v{version}.spz")
            self.assertLess(float((t.means - s.means).abs().max()), 2e-3, version)
            self.assertGreater(float((t.quats * s.quats).sum(1).abs().min()), 1 - 1e-3, version)

    def test_bad_spz_files_are_refused_with_a_sentence(self):
        good = gzip.decompress(spz.encode(random_splat(5)))
        cases = {
            "plain.spz": (b"plain bytes", "no gzip stream"),
            "other.spz": (gzip.compress(b"\0" * 32), "not an SPZ splat"),
            "v9.spz": (gzip.compress(good[:4] + struct.pack("<I", 9) + good[8:]), "SPZ version 9"),
            "cut.spz": (gzip.compress(good[:-7]), "cut short"),
            "bomb.spz": (gzip.compress(good[:8] + struct.pack("<IB", 50_000_000, 3) + good[13:16] + bytes(1 << 20)), "more than Graft reads"),
            "small.spz": (gzip.compress(good[:8] + struct.pack("<IB", 4_000_000, 0) + good[13:16] + bytes(1 << 20)), "more than Graft reads"),
            "broken.spz": (spz.encode(random_splat(5))[:-12], "damaged"),
        }
        for name, (raw, says) in cases.items():
            (self.dir / name).write_bytes(raw)
            with self.assertRaises(SpzError) as e:
                read_spz(self.dir / name)
            self.assertIn(says, str(e.exception), name)

    def test_the_smallest_three_rotation_holds_nine_bits(self):
        q = torch.nn.functional.normalize(torch.randn(2000, 4, generator=torch.Generator().manual_seed(3)), dim=1).numpy()
        back = spz._unpack_smallest_three(spz._smallest_three(q))
        self.assertGreater(float(np.abs((q * back).sum(1)).min()), 1 - 2e-5)


def reference(splat: Splat, cam: R.Camera, background) -> torch.Tensor:
    """The rasteriser's rules read plainly: every pixel walks the depth-sorted Gaussians whose 3-sigma box holds it."""
    p = R.project(splat.means, splat.quats, splat.scales, splat.opacities, splat.sh0, splat.shN, cam, splat.antialiased)
    order = sorted(range(splat.count), key=lambda i: (float(p.depths[i]), i))
    out = torch.zeros(cam.height, cam.width, 3, dtype=torch.float64)
    for y in range(cam.height):
        for x in range(cam.width):
            t, acc = 1.0, [0.0, 0.0, 0.0]
            for i in order:
                r = int(p.radii[i])
                if r == 0:
                    continue
                dx, dy = float(p.means2d[i, 0]) - (x + 0.5), float(p.means2d[i, 1]) - (y + 0.5)
                if abs(dx) > r or abs(dy) > r:
                    continue
                a, b, c = (float(v) for v in p.conics[i])
                sigma = 0.5 * (a * dx * dx + c * dy * dy) + b * dx * dy
                if sigma < 0:
                    continue
                alpha = min(R.ALPHA_MAX, float(p.opacities[i]) * math.exp(-sigma))
                if alpha < R.ALPHA_MIN:
                    continue
                if t * (1 - alpha) <= R.T_MIN:
                    break
                acc = [acc[k] + float(p.colors[i, k]) * alpha * t for k in range(3)]
                t *= 1 - alpha
            out[y, x] = torch.tensor([acc[k] + t * background[k] for k in range(3)])
    return out


class Rasteriser(unittest.TestCase):
    def test_the_tiled_compositing_is_the_plain_rule(self):
        for antialiased in (False, True):
            s = random_splat(60, antialiased=antialiased, seed=5)
            cam = R.orbit_camera(s, yaw=0.4, pitch=0.2, fov=0.7, width=37, height=29, zoom=1.4)
            img, _ = R.render(s, cam, (0.2, 0.3, 0.4))
            want = reference(s, cam, (0.2, 0.3, 0.4)).clamp(0, 1).float()
            self.assertLess(float((img - want).abs().max()), 2e-5, antialiased)

    def test_the_fixture_pictures_are_the_rust_viewers(self):
        # The Rust test draws the same cameras and compares with these PNGs (media/splat/raster.rs).
        s = read_ply(FIXTURES / "scene.ply")
        spec = json.loads((FIXTURES / "scene.json").read_text())
        for c in spec["cameras"]:
            o = c["orbit"]
            cam = R.orbit_camera(s, yaw=o["yaw"], pitch=o["pitch"], fov=0.70, width=c["width"], height=c["height"], zoom=o["zoom"],
                                 pan=tuple(o["pan"]))
            self.assertTrue(torch.allclose(cam.viewmat, torch.tensor(c["viewmat"]), atol=1e-6))
            img, _ = R.render(s, cam, tuple(c["background"]))
            png = torch.from_numpy(np.asarray(Image.open(FIXTURES / c["png"]).convert("RGB")).astype(np.int32))
            got = (img.numpy() * 255 + 0.5).astype(np.int32)
            self.assertLessEqual(int(np.abs(got - png.numpy()).max()), 1, c["png"])

    def test_other_axes_draw_the_same(self):
        s = random_splat(50, seed=2)
        cam = R.orbit_camera(s, yaw=0.9, pitch=-0.3, fov=0.7, width=40, height=32)
        other = s.with_axes("opengl")
        flipped = R.Camera(cam.viewmat @ torch.diag(torch.tensor([1.0, -1.0, -1.0, 1.0])), cam.fx, cam.fy, cam.cx, cam.cy, cam.width,
                           cam.height, cam.near)
        a, _ = R.render(s, cam, (0.1, 0.1, 0.1))
        b, _ = R.render(other, flipped, (0.1, 0.1, 0.1))
        self.assertLess(float((a - b).abs().max()), 1e-4)
        self.assertEqual(other.with_axes("opencv").up, s.up)

    def test_the_up_vector_turns_the_orbit(self):
        s = random_splat(10)
        for up in [(0.0, 1.0, 0.0), (0.0, -1.0, 0.0), (0.0, 0.0, 1.0), (0.0, 0.0, -1.0), (0.6, 0.8, 0.0)]:
            c = R.up_rotation(up)
            self.assertTrue(torch.allclose(c @ torch.tensor(up), torch.tensor([0.0, 1.0, 0.0]), atol=1e-6), up)
            self.assertAlmostEqual(float(torch.linalg.det(c)), 1.0, places=5)
        cam = R.orbit_camera(s, yaw=0.0, pitch=0.0, fov=0.7, width=8, height=8)
        self.assertTrue(torch.allclose(cam.viewmat[:3, :3], torch.eye(3)), "OpenCV, from the front: the photo's own camera axes")

    def test_gradients_flow_to_every_parameter(self):
        s = random_splat(30, seed=4)
        cam = R.orbit_camera(s, yaw=0.2, pitch=0.1, fov=0.7, width=24, height=24)
        params = {f: getattr(s, f).clone().requires_grad_(True) for f in FIELDS}
        p = R.project(params["means"], params["quats"], params["scales"], params["opacities"], params["sh0"], params["shN"], cam)
        rgb, alpha = R.composite(p, 24, 24, torch.zeros(3))
        (rgb.sum() + alpha.sum()).backward()
        for f, t in params.items():
            self.assertTrue(t.grad is not None and bool(torch.isfinite(t.grad).all()) and float(t.grad.abs().sum()) > 0, f)

    @unittest.skipUnless(torch.cuda.is_available(), "no CUDA device")
    def test_cuda_draws_what_the_cpu_draws(self):
        s = read_ply(FIXTURES / "scene.ply")
        cam = R.orbit_camera(s, yaw=1.0, pitch=0.3, fov=0.7, width=96, height=80)
        a, _ = R.render(s, cam, (0.1, 0.2, 0.3))
        b, _ = R.render(s, cam, (0.1, 0.2, 0.3), device="cuda")
        self.assertLess(float((a - b).abs().max()), 1e-4)


class Nodes(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.temps = iter(range(100))
        self.emitted = []

        def emit(path, mime, meta=None):
            self.emitted.append((Path(path), mime, meta))
            return SimpleNamespace(path=Path(path), mime=mime, meta=meta)

        self.ctx = SimpleNamespace(
            sink=lambda: g.Sink(str(self.dir / "out")), check_cancelled=lambda: None, emit_file=emit, device=None,
            temp_path=lambda suffix: self.dir / f"t{next(self.temps)}{suffix}", progress=lambda *a: None,
            log=SimpleNamespace(info=lambda *a: None, warning=lambda *a: None), cache_dir=self.dir)
        (self.dir / "out").mkdir()

    def test_save_then_load_gives_the_splat_back(self):
        s = random_splat(25)
        for fmt in ("ply", "spz"):
            out = save_splat(self.ctx, splat=s, filename_prefix="scan", folder="", format=fmt, poster=True)["file"]
            self.assertEqual((out.path.name, out.mime), (f"scan_00001.{fmt}" if fmt == "ply" else "scan_00001.spz", "model/x-gaussian-splat"))
            self.assertTrue(out.path.with_name(out.path.name + ".png").exists(), "the poster")
            self.assertEqual((out.meta["count"], out.meta["sh_degree"], out.meta["format"]), (25, 3, fmt))
            back = load_splat(self.ctx, file=SimpleNamespace(path=str(out.path)))["splat"]
            self.assertEqual(back.count, 25)
            if fmt == "ply":
                self.assertTrue(torch.equal(back.means, s.means))
        (self.dir / "mesh.ply").write_bytes(b"ply\nformat binary_little_endian 1.0\nelement vertex 0\nproperty float x\nend_header\n")
        with self.assertRaisesRegex(g.UserError, "not a 3D Gaussian splat"):
            load_splat(self.ctx, file=SimpleNamespace(path=str(self.dir / "mesh.ply")))
        (self.dir / "x.ply").write_bytes(b"GIF89a")
        with self.assertRaisesRegex(g.UserError, "neither a PLY nor an SPZ"):
            load_splat(self.ctx, file=SimpleNamespace(path=str(self.dir / "x.ply")))

    def test_preview_writes_a_temporary_ply(self):
        out = preview_splat(self.ctx, splat=random_splat(7))["file"]
        self.assertEqual((out.path.suffix, out.meta["role"], out.meta["count"]), (".ply", "preview", 7))
        self.assertEqual(read_ply(out.path).count, 7)

    def test_render_gives_pictures_a_mask_and_a_video(self):
        s = random_splat(40)
        out = render_splat(self.ctx, splat=s, frames=3, width=32, height=24, yaw=0.0, pitch=10.0, turn=360.0, fov=40.0, zoom=1.0,
                           background="#000000", fps=12.0)
        self.assertEqual(tuple(out["image"].tensor.shape), (3, 24, 32, 3))
        self.assertEqual(tuple(out["mask"].tensor.shape), (3, 24, 32))
        self.assertEqual((out["video"].fps, out["video"].frames.shape[0]), (12.0, 3))
        self.assertFalse(torch.equal(out["image"].tensor[0], out["image"].tensor[1]), "the orbit turns")
        with self.assertRaisesRegex(g.UserError, "#RRGGBB"):
            render_splat(self.ctx, splat=s, frames=1, width=8, height=8, yaw=0.0, pitch=0.0, turn=0.0, fov=40.0, zoom=1.0,
                         background="red", fps=24.0)


if __name__ == "__main__":
    unittest.main()
