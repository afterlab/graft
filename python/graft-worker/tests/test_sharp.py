"""Apple Sharp on tiny random weights of our own: Graft's network against the release's (dev/graft_3d_dev/oracle_sharp.py, ml-sharp's
modules with timm's ViT written out), the whole prediction with its preprocessing and unprojection, the checkpoint the loader takes or
refuses (weights-only reading), the focal length from a photo's EXIF, the splat it gives, and the release's camera moves.

Run in a worker environment: `python -m unittest discover -s python/graft-worker/tests`."""

from __future__ import annotations

import math
import sys
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

PLUGINS = Path(__file__).parents[2] / "plugins"
sys.path[:0] = [str(PLUGINS / "graft-core-nodes" / "src"), str(PLUGINS / "graft-3d" / "src"), str(PLUGINS / "graft-3d" / "dev")]

import graft as g
import torch
from PIL import Image

from graft_3d.sharp import loaders
from graft_3d.sharp import network as N
from graft_3d.sharp.nodes import (exif_focal_mm, eye_path, focal_px, image_to_splat_sharp, load_photo_focal_length, load_sharp, look_at,
                                  render_splat_camera_move, to_splat)
from graft_3d.splat.ply import read_ply, write_ply
from graft_3d_dev import oracle_sharp as O

TINY = dict(embed_dim=128, depth=4, num_heads=2, patch_size=16, vit_size=384, hooks=(0, 1, 2, 3), encoder_dims=(16, 32, 32, 32), mono_dim=16,
            gauss_dim=16, gauss_out=8, norm_groups=8, layers=2)


def release_network(seed: int = 0) -> torch.nn.Module:
    """The release's predictor at tiny sizes (its presets set small), every weight random."""
    O.VIT_CONFIG_DICT["dinov2l16_384"] = O.ViTConfig(in_chans=3, embed_dim=128, depth=4, num_heads=2, init_values=1e-5, img_size=384,
                                                     patch_size=16, num_classes=5, global_pool="")
    O.MONODEPTH_ENCODER_DIMS_MAP["dinov2l16_384"] = [16, 32, 32, 32]
    O.MONODEPTH_HOOK_IDS_MAP["dinov2l16_384"] = [0, 1, 2, 3]
    params = O.PredictorParams()
    params.monodepth.dims_decoder = (16,) * 5
    params.gaussian_decoder.dims_decoder = (16,) * 5
    params.gaussian_decoder.dim_out = 8
    net = O.create_predictor(params).eval()
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in net.named_parameters():
            if name.endswith("gamma"):
                p.copy_(0.3 + 0.2 * torch.rand(p.shape, generator=gen))
            elif p.ndim == 1 and ("norm" in name or ".residual.0." in name or ".residual.3." in name) and name.endswith("weight"):
                p.copy_(1 + 0.1 * torch.randn(p.shape, generator=gen))
            elif p.ndim == 1:
                p.copy_(0.05 * torch.randn(p.shape, generator=gen))
            else:
                fan = p[0].numel() if p.ndim > 1 else 1
                p.copy_(torch.randn(p.shape, generator=gen) / math.sqrt(fan))
        net.monodepth_model.monodepth_predictor.head[4].bias.add_(0.5)  # a positive disparity, as a trained network gives
    return net


def tiny_state(seed: int = 0) -> dict[str, torch.Tensor]:
    return release_network(seed).state_dict()


def ours(state: dict[str, torch.Tensor]) -> N.Sharp:
    net = N.Sharp(N.SharpConfig(**TINY)).eval()
    net.load_state_dict({k: v for k, v in state.items() if not k.startswith(loaders.UNUSED)})
    return net


def covariances(quats: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    r = N.rotations(quats.double())
    m = r * scales.double()[..., None, :]
    return m @ m.transpose(-1, -2)


class Network(unittest.TestCase):
    def test_matches_the_release_network(self):
        torch.manual_seed(0)
        ref = release_network()
        net = ours(ref.state_dict())
        # In float64, so that what differs is the code and not float32 rounding (which differs between processors).
        ref, net = ref.double(), net.double()
        image = torch.rand(1, 3, 1536, 1536, dtype=torch.float64)
        factor = torch.tensor([0.9], dtype=torch.float64)
        with torch.no_grad():
            want = ref(image, factor)
            got = net(image, factor)
        for a, b, what in ((got.means, want.mean_vectors, "centres"), (got.scales, want.singular_values, "scales"),
                           (got.quats, want.quaternions, "quaternions"), (got.colors, want.colors, "colours"),
                           (got.opacities, want.opacities, "opacities")):
            self.assertEqual(a.shape, b.shape, what)
            err = float((a - b).abs().max() / b.abs().max())
            self.assertLess(err, 1e-6, f"{what}: worst difference {err:.2e} of the largest value")
        self.assertEqual(got.means.shape[1], 2 * 768 * 768, "two layers on half the internal grid")
        self.assertGreater(float(got.opacities.std()), 1e-3, "the random weights reach the output")

    def test_the_whole_prediction_matches_the_release(self):
        """predict.py: the photo stretched to the internal square (bilinear, align_corners), focal / width, the unprojection."""
        torch.manual_seed(1)
        ref = release_network(1)
        net = ours(ref.state_dict()).double()
        ref = ref.double()
        photo = torch.rand(70, 110, 3)
        f_px = 95.0

        def in_float64(image, factor):  # predict_image hands the network float32; both networks compute in float64
            return ref(image.double(), factor.double())

        with torch.no_grad():
            ndc, k_resized, shape = O.predict_image(in_float64, (photo * 255).round().numpy().astype("uint8"), f_px, torch.device("cpu"))
        means, quats, scales, colors, opacities = N.predict(net, (photo * 255).round() / 255, f_px)
        m = O.get_unprojection_matrix(torch.eye(4), k_resized, shape)[:3]
        lin, off = m[:, :3].double(), m[:, 3].double()
        want_means = ndc.mean_vectors[0].double() @ lin.T + off
        want_cov = lin @ O.compose_covariance_matrices(ndc.quaternions[0].float(), ndc.singular_values[0].float()).double() @ lin.T
        self.assertTrue(torch.allclose(means.double(), want_means, rtol=1e-5, atol=1e-6))
        scale = want_cov.abs().amax(dim=(1, 2), keepdim=True)
        # Both networks in float64; what is left is the float32 of the results.
        self.assertLess(float(((covariances(quats, scales) - want_cov).abs() / scale).max()), 1e-5)
        # The unprojection alone, on the release's own Gaussians: re-diagonalised in float64, the same covariances.
        _, q2, s2 = N.to_metres(N.NdcGaussians(ndc.mean_vectors, ndc.singular_values, ndc.quaternions, ndc.colors, ndc.opacities),
                                N.unprojection(f_px, 110, 70, 1536))
        self.assertTrue(torch.allclose(N.unprojection(f_px, 110, 70, 1536), O.get_unprojection_matrix(torch.eye(4), k_resized, shape)))
        self.assertLess(float(((covariances(q2, s2) - want_cov).abs() / scale).max()), 2e-6, "the same Gaussians after the re-diagonalisation")
        self.assertTrue(torch.allclose(quats.norm(dim=-1), torch.ones(quats.shape[0]), atol=1e-5))
        self.assertTrue((quats[:, 0] >= 0).all())
        self.assertLess(float((colors - ndc.colors[0]).abs().max()), 1e-6)
        self.assertLess(float((opacities - ndc.opacities[0]).abs().max()), 1e-6)

    def test_quaternions_turn_back_into_their_rotations(self):
        q = torch.nn.functional.normalize(torch.randn(500, 4, generator=torch.Generator().manual_seed(3)).double(), dim=-1)
        q[:4] = torch.tensor([[1.0, 0, 0, 0], [0, 1.0, 0, 0], [0, 0, 1.0, 0], [0, 0, 0, 1.0]], dtype=torch.float64)
        back = N.quaternions(N.rotations(q))
        self.assertTrue(torch.allclose(N.rotations(back), N.rotations(q), atol=1e-9))


class Checkpoint(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)

    def release_file(self, state: dict[str, torch.Tensor]) -> Path:
        path = self.dir / "sharp_2572gikvuh.pt"
        torch.save(state, path)
        return path

    def test_the_release_layout_loads_weights_only(self):
        state = tiny_state()
        state["depth_alignment.scale_map_estimator.conv_out.weight"] = torch.zeros(1, 16, 1, 1)
        d = loaders.describe(self.release_file(state))
        self.assertEqual(N.SharpConfig.from_json(d["config"]), N.SharpConfig(**TINY))
        self.assertEqual((d["arch"], d["dtype"], d["loader"]), ("sharp", "fp32", loaders.LOADER))
        net = loaders.load_sharp(d)
        self.assertFalse(net.training)
        want = {k: v for k, v in state.items() if not k.startswith(loaders.UNUSED)}
        self.assertEqual(set(net.state_dict()), set(want))
        self.assertTrue(all(torch.equal(net.state_dict()[k], v) for k, v in want.items()))

    def test_only_the_weights_only_reader_opens_it(self):
        path = self.dir / "sharp.pt"
        torch.save({"model": SimpleNamespace(weights=torch.zeros(2))}, path)
        with self.assertRaisesRegex(g.ModelLoadError, "not a checkpoint of weights alone"):
            loaders.describe(path)

    def test_other_layouts_are_refused_with_a_sentence(self):
        state = tiny_state()
        lightning = self.dir / "lightning.pt"
        torch.save({"state_dict": state, "epoch": 3}, lightning)
        with self.assertRaisesRegex(g.ModelLoadError, "no flat state dict"):
            loaders.describe(lightning)
        other = self.dir / "other.pt"
        torch.save({"encoder.weight": torch.zeros(2, 2)}, other)
        with self.assertRaisesRegex(g.ModelLoadError, "not an Apple Sharp checkpoint"):
            loaders.describe(other)
        part = dict(state)
        del part["prediction_head.texture_prediction_head.weight"]
        part["extra.weight"] = torch.zeros(1)
        with self.assertRaisesRegex(g.ModelLoadError, r"1 weights missing \(prediction_head.texture_prediction_head.weight\.\.\.\); 1 not Sharp's"):
            loaders.describe(self.release_file(part))
        st = self.dir / "sharp.safetensors"
        st.write_bytes(b"\x08\x00\x00\x00\x00\x00\x00\x00{}      ")
        with self.assertRaisesRegex(g.ModelLoadError, "release's .pt file"):
            loaders.describe(st)


class Photo(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.ctx = SimpleNamespace(log=SimpleNamespace(info=lambda *a: None, warning=lambda *a: None))

    def photo(self, name: str, **tags) -> Path:
        img = Image.new("RGB", (64, 48), (120, 80, 40))
        exif = Image.Exif()
        ifd = exif.get_ifd(0x8769)
        for key, value in tags.items():
            ifd[{"FocalLengthIn35mmFilm": 0xA405, "FocalLength": 0x920A}[key]] = value
        path = self.dir / name
        img.save(path, exif=exif)
        return path

    def test_the_focal_length_follows_the_release_rules(self):
        self.assertEqual(exif_focal_mm(self.photo("a.jpg", FocalLengthIn35mmFilm=26)), 26.0)
        self.assertAlmostEqual(exif_focal_mm(self.photo("b.jpg", FocalLength=4.25)), 4.25 * 8.4)
        self.assertEqual(exif_focal_mm(self.photo("c.jpg", FocalLength=50.0)), 50.0)
        self.assertEqual(exif_focal_mm(self.photo("d.jpg", FocalLengthIn35mmFilm=0, FocalLength=35.0)), 35.0)
        self.assertIsNone(exif_focal_mm(self.photo("e.jpg")))
        out = load_photo_focal_length(self.ctx, file=SimpleNamespace(path=str(self.photo("f.jpg", FocalLengthIn35mmFilm=24))))
        self.assertEqual((tuple(out["image"].tensor.shape), out["focal_mm"], out["from_exif"]), ((1, 48, 64, 3), 24.0, True))
        f = focal_px(24.0, 64, 48)
        self.assertAlmostEqual(f, 24 * math.hypot(64, 48) / math.hypot(36, 24))
        self.assertAlmostEqual(out["fov"], math.degrees(2 * math.atan(32 / f)))
        none = load_photo_focal_length(self.ctx, file=SimpleNamespace(path=str(self.photo("g.png"))))
        self.assertEqual((none["focal_mm"], none["from_exif"]), (30.0, False))


class Nodes(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.net = ours(tiny_state(2))

        @contextmanager
        def use(entry, workspace=0):
            yield

        self.ctx = SimpleNamespace(
            models=SimpleNamespace(materialize=lambda handle: SimpleNamespace(module=self.net), use=use), progress=lambda *a: None,
            check_cancelled=lambda: None, device=None, log=SimpleNamespace(info=lambda *a: None, warning=lambda *a: None),
            resolve_model=lambda ref: ref.path)

    def test_a_photo_becomes_a_splat_in_opencv_axes(self):
        torch.save(tiny_state(2), self.dir / "sharp.pt")
        model = load_sharp(self.ctx, file=g.ModelFileRef(path=self.dir / "sharp.pt", sha256=None, name="sharp.pt", kind="mesh_model", arch="sharp"))["model"]
        photo = torch.rand(1, 60, 90, 3, generator=torch.Generator().manual_seed(5))
        out = image_to_splat_sharp(self.ctx, model=model, image=g.ImageValue(photo), focal_mm=30.0, fov=0.0)
        s = out["splat"]
        self.assertEqual((s.count, s.axes, s.up, s.sh_degree), (2 * 768 * 768, "opencv", (0.0, -1.0, 0.0), 0))
        self.assertEqual((out["width"], out["height"], out["count"]), (90, 60, s.count))
        f = focal_px(30.0, 90, 60)
        self.assertAlmostEqual(out["fov"], math.degrees(2 * math.atan(45 / f)), places=5)
        means, quats, scales, colors, opacities = N.predict(self.net, photo[0], f)
        self.assertTrue(torch.allclose(s.means, means) and torch.allclose(s.scales.exp(), scales.clamp_min(1e-12), rtol=1e-5))
        self.assertTrue(torch.allclose(s.colors(), N.linear_to_srgb(colors).clamp(0, 1), atol=1e-5), "sRGB colours, as save_ply writes")
        self.assertTrue(torch.allclose(torch.sigmoid(s.opacities), opacities.clamp(1e-6, 1 - 1e-6), atol=1e-6))
        by_fov = image_to_splat_sharp(self.ctx, model=model, image=g.ImageValue(photo), focal_mm=99.0, fov=out["fov"])
        self.assertAlmostEqual(by_fov["fov"], out["fov"], places=4)
        path = self.dir / "s.ply"
        write_ply(s, path)
        self.assertTrue(torch.equal(read_ply(path).means, s.means))
        with self.assertRaisesRegex(g.UserError, "one photo"):
            image_to_splat_sharp(self.ctx, model=model, image=g.ImageValue(photo.repeat(2, 1, 1, 1)), focal_mm=30.0, fov=0.0)

    def test_camera_moves_are_the_releases(self):
        offset = O.np.array([0.3, 0.3, 0.2])
        for move, fn in (("rotate forward", O.create_eye_trajectory_rotate_forward), ("rotate", O.create_eye_trajectory_rotate),
                         ("swipe", O.create_eye_trajectory_swipe), ("shake", O.create_eye_trajectory_shake)):
            want = torch.stack(fn(offset, 0.0, 9, 1)).double()
            got = torch.tensor(eye_path(move, 9, 0.3, 0.2), dtype=torch.float64)
            self.assertTrue(torch.allclose(got, want, atol=1e-6), move)
        eye, target = torch.tensor([0.1, -0.05, 0.02]), torch.tensor([0.0, 0.0, 2.5])
        want = O.create_camera_matrix(eye, target, torch.tensor([0.0, -1.0, 0.0]), inverse=True)
        self.assertTrue(torch.allclose(look_at(eye, target), want, atol=1e-6))
        # The reach follows the scene as compute_max_offset does.
        scene = O.Gaussians3D(torch.rand(1, 300, 3) + torch.tensor([0.0, 0.0, 1.5]), None, None, None, None)
        params = O.TrajectoryParams()
        lateral, _, medial = O.compute_max_offset(scene, params, (64, 48), 50.0)
        near = float(torch.quantile(scene.mean_vectors[0, :, 2], 0.001))
        self.assertAlmostEqual(lateral, 0.08 * math.hypot(64 / 50, 48 / 50) * near, places=5)
        self.assertAlmostEqual(medial, 0.15 * near, places=5)

    def test_the_camera_move_node_films_the_splat(self):
        g_ = torch.Generator().manual_seed(4)
        n = 300
        from graft_3d.splat.value import Splat

        s = Splat(torch.rand(n, 3, generator=g_) * torch.tensor([2.0, 1.5, 1.0]) + torch.tensor([-1.0, -0.75, 2.0]), torch.full((n, 3), -3.0),
                  torch.randn(n, 4, generator=g_), torch.full((n,), 2.0), torch.rand(n, 3, generator=g_) - 0.5)
        out = render_splat_camera_move(self.ctx, splat=s, move="swipe", frames=4, width=48, height=32, fov=60.0, disparity=0.08, zoom=0.15,
                                       background="#000000", fps=30.0)
        self.assertEqual(tuple(out["image"].tensor.shape), (4, 32, 48, 3))
        self.assertEqual((tuple(out["mask"].tensor.shape), out["video"].fps), ((4, 32, 48), 30.0))
        self.assertFalse(torch.equal(out["image"].tensor[0], out["image"].tensor[-1]), "the camera moves")
        self.assertGreater(float(out["mask"].tensor.mean()), 0.2, "the scene is in view")
        with self.assertRaisesRegex(g.UserError, "in front of the camera"):
            behind = Splat(-s.means.abs() - 0.1, s.scales, s.quats, s.opacities, s.sh0)
            render_splat_camera_move(self.ctx, splat=behind, move="swipe", frames=2, width=8, height=8, fov=60.0, disparity=0.08, zoom=0.15, background="#000000", fps=30.0)


if __name__ == "__main__":
    unittest.main()
