"""Splat training and camera solving (A4): Depth Anything 3's multi-view path held equal to the release on tiny random weights, Solve
cameras, gsplat's MCMC moves, the banded backward, a tiny scene of our own trained to a set PSNR, the upright frame, the camera renders
and the reference views.

Run in a worker environment: `python -m unittest discover -s python/graft-worker/tests`."""

from __future__ import annotations

import math
import sys
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).parents[3]
PLUGINS = ROOT / "python" / "plugins"
sys.path[:0] = [str(PLUGINS / "graft-core-nodes" / "src"), str(PLUGINS / "graft-3d" / "src"), str(PLUGINS / "graft-3d" / "dev"),
                str(PLUGINS / "graft-control" / "src"), str(PLUGINS / "graft-control" / "dev")]

import graft as g
import numpy as np
import torch
from safetensors.torch import save_file

from graft_3d.splat import Splat
from graft_3d.splat import cameras as CM
from graft_3d.splat import rasterize as R
from graft_3d.splat import renders as RD
from graft_3d.splat import train as T
from graft_3d.splat.mcmc import MCMC, binomials, relocation
from graft_3d.splat.nodes import finetune_splat, render_splat_guides, render_splat_rings, splat_reference_views, train_splat
from graft_3d_dev import oracle_mcmc
from graft_control.preprocess import da3, solve_cameras as SC
from graft_control_dev import oracle_da3 as O
from graft_core.toolkit.cameras import Cameras

# The smallest layout the loader knows by its shapes: 12 blocks with the dual head (DA3-SMALL's block count), 128 wide.
DIM, DEPTH, ALT, OUT_LAYERS, FEATURES, CHANNELS = 128, 12, 4, (5, 7, 9, 11), 16, (8, 8, 16, 16)


def release_net(seed: int = 0):
    """The release's network (oracle_da3, generated from Depth-Anything-3) at a tiny size, random weights, and Graft's of that size."""
    vit = O.DinoVisionTransformer(img_size=518, patch_size=14, embed_dim=DIM, depth=DEPTH, num_heads=DIM // 64, mlp_ratio=4,
                                  alt_start=ALT, qknorm_start=ALT, rope_start=ALT, cat_token=True)

    class Net(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.pretrained = vit

        def forward(self, x, **kw):
            return self.pretrained.get_intermediate_layers(x, list(OUT_LAYERS), **kw)

    head = O.DualDPT(dim_in=2 * DIM, output_dim=2, features=FEATURES, out_channels=CHANNELS)
    ref = O.DepthAnything3Net(Net(), head, cam_dec=O.CameraDec(dim_in=2 * DIM), cam_enc=torch.nn.Identity())
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in ref.named_parameters():
            if p.ndim == 1 and ("norm" in name or ("aux" in name and name.endswith(".2.weight"))):
                p.copy_(1 + 0.1 * torch.randn(p.shape, generator=gen))
            elif p.ndim == 1 and "aux" in name and name.endswith(".2.bias"):
                p.copy_(0.1 * torch.randn(p.shape, generator=gen))
            else:
                p.copy_(torch.randn(p.shape, generator=gen) * (0.5 / math.sqrt(max(1, p[0].numel() if p.ndim > 1 else 1))))
    ours = da3.DepthAnything3(da3.Config(DIM, DEPTH, True, ALT, OUT_LAYERS, FEATURES, CHANNELS), views=True)
    ours.load_state_dict(ref.state_dict())
    return ref.eval(), ours.eval()


def release_file(ref) -> dict[str, torch.Tensor]:
    """The release's network as its model.safetensors holds it: `model.` names, the shared ray-branch norm once."""
    state = {f"model.{k}": v.contiguous() for k, v in ref.state_dict().items()}
    for level in (1, 2, 3):
        for part in ("weight", "bias"):
            state.pop(f"model.head.scratch.output_conv2_aux.{level}.2.{part}")
    return state


def rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a - b).abs().max() / a.abs().max().clamp_min(1e-12))


class Da3Views(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ref, cls.ours = release_net()

    def run_both(self, x, strategy="saddle_balanced", rays=False):
        with torch.no_grad():
            torch.manual_seed(7)
            a = self.ref(x, use_ray_pose=rays, ref_view_strategy=strategy)
            torch.manual_seed(7)
            b = self.ours.views(x, reference=strategy, pose="rays" if rays else "camera")
        return a, b

    def assert_same(self, a, b):
        for ra, ob in (("depth", "depth"), ("depth_conf", "confidence"), ("extrinsics", "extrinsics"), ("intrinsics", "intrinsics")):
            self.assertLess(rel(a[ra].float(), b[ob].float()), 1e-5, ob)

    def test_views_equal_the_release_for_every_reference_rule(self):
        gen = torch.Generator().manual_seed(1)
        for s in (1, 2, 3, 5):
            x = torch.randn(1, s, 3, 56, 42, generator=gen)
            for strategy in da3.REF_STRATEGIES:
                with self.subTest(views=s, reference=strategy):
                    self.assert_same(*self.run_both(x, strategy))

    def test_the_reference_rule_changes_the_frame_from_three_views(self):
        x = torch.randn(1, 5, 3, 56, 42, generator=torch.Generator().manual_seed(3))
        with torch.no_grad():
            first, middle = self.ours.views(x, reference="first"), self.ours.views(x, reference="middle")
        self.assertGreater(float((first["extrinsics"] - middle["extrinsics"]).abs().max()), 1e-4)

    def test_cameras_from_the_rays_equal_the_release(self):
        x = torch.randn(1, 4, 3, 56, 42, generator=torch.Generator().manual_seed(4))
        self.assert_same(*self.run_both(x, rays=True))

    def test_a_single_picture_equals_the_release(self):
        x = torch.randn(1, 1, 3, 70, 56, generator=torch.Generator().manual_seed(5))
        with torch.no_grad():
            a = self.ref(x)
            b = self.ours(x[:, 0])
        self.assertLess(rel(a["depth"][:, 0], b["depth"]), 1e-5)
        self.assertLess(rel(a["depth_conf"][:, 0], b["confidence"]), 1e-5)

    def test_the_position_table_and_the_norms_are_the_releases(self):
        vit, ours = self.ref.backbone.pretrained, self.ours.backbone.pretrained
        for h, w in ((56, 42), (518, 518), (504, 504), (518, 504)):
            x = torch.randn(2, 3, h, w)
            tokens = torch.zeros(2, 1 + (h // 14) * (w // 14), DIM)
            want = vit.interpolate_pos_encoding(tokens, h, w)
            got = ours.embed(x)[0] - torch.cat((ours.cls_token.expand(2, -1, -1), ours.patch_embed.proj(x).flatten(2).transpose(1, 2)), 1)
            self.assertLess(float((want - got).abs().max()), 1e-5, (h, w))
        self.assertEqual(ours.norm.eps, vit.norm.eps)
        self.assertEqual(ours.blocks[ALT].attn.q_norm.eps, vit.blocks[ALT].attn.q_norm.eps)

    def test_the_release_files_load_with_the_shared_ray_norm(self):
        state = release_file(self.ref)
        state["model.cam_enc.token_norm.weight"] = torch.ones(DIM)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "model.safetensors"
            save_file({k: v.contiguous() for k, v in state.items()}, str(path))
            net = SC.build(path)
            x = torch.randn(1, 3, 3, 56, 56)
            with torch.no_grad():
                self.assertLess(rel(self.ours.views(x)["depth"], net.views(x)["depth"]), 1e-6)
            mono = {k: v for k, v in state.items() if not k.startswith("model.cam_dec.")}
            save_file({k: v.contiguous() for k, v in mono.items()}, str(path))
            with self.assertRaisesRegex(g.UserError, "multi-view checkpoint"):
                SC.build(path)


class SolveCameras(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        ref, self.net = release_net()
        save_file(release_file(ref), str(self.dir / "model.safetensors"))

        @contextmanager
        def use(entry, device=None):
            yield

        built = {}

        def get(key, load, **kw):
            if key not in built:
                built[key] = SimpleNamespace(module=load())
            return built[key]

        self.ctx = SimpleNamespace(models=SimpleNamespace(get=get, use=use), progress=lambda *a: None, check_cancelled=lambda: None,
                                   device=None, log=SimpleNamespace(info=lambda *a: None, warning=lambda *a: None),
                                   resolve_model=lambda ref: ref.path)
        self.model = g.ModelFileRef(path=self.dir / "model.safetensors", sha256=None, name="model.safetensors", kind="annotator",
                                    arch="annotator")

    def test_videos_are_solved_in_one_frame_with_seed_points_inside_the_mattes(self):
        gen = torch.Generator().manual_seed(0)
        frames, frames2 = torch.rand(9, 40, 28, 3, generator=gen), torch.rand(5, 20, 14, 3, generator=gen)
        matte = torch.zeros(9, 40, 28)
        matte[:, 8:32, 6:22] = 1
        out = SC.solve_cameras_da3(self.ctx, frames=g.ImageValue(frames), matte=g.MaskValue(matte), frames_2=g.ImageValue(frames2),
                                   matte_2=None, model=self.model, max_frames=7, resolution=56, max_points=500)
        cams = out["cameras"]
        self.assertEqual((cams.count, cams.width, cams.height, cams.groups), (14, 28, 40, [9, 5]))
        self.assertEqual(cams.solved.nonzero().flatten().tolist(), [0, 3, 6, 9, 12])  # every 3rd of each video from its first
        self.assertEqual(tuple(out["frames"].tensor.shape), (14, 40, 28, 3))
        self.assertTrue(bool((out["mattes"].tensor[9:] == 1).all()))
        self.assertLessEqual(len(cams.points), 500)
        k = cams.intrinsics
        self.assertTrue(bool((k == k[0]).all()) and float(k[0, 0, 2]) == 14 and float(k[0, 1, 2]) == 20)
        # an unsolved frame lies between its solved neighbours: rotation and centre half way
        c = cams.centres()
        self.assertLess(float((c[1] - (2 * c[0] + c[3]) / 3).norm()), 1e-4 + 0.05 * float((c[3] - c[0]).norm()))
        # the network's cameras are the solved ones, and the depth is the frame's part of the square
        self.assertEqual(tuple(cams.depth.shape), (14, 56, 40))  # the frame's 28 x 40 on the 56 px square, edges rounded
        self.assertTrue(bool((cams.depth[1] == 0).all()) and bool((cams.depth[0] > 0).all()))
        self.assertIn("5 of 14 frames solved (2 videos)", out["info"])

    def test_the_ray_pose_is_the_same_each_run(self):
        frames = g.ImageValue(torch.rand(4, 28, 28, 3, generator=torch.Generator().manual_seed(1)))
        a, b = (SC.solve_cameras_da3(self.ctx, frames=frames, model=self.model, resolution=56, pose="rays")["cameras"] for _ in range(2))
        self.assertTrue(torch.equal(a.viewmats, b.viewmats) and torch.equal(a.intrinsics, b.intrinsics))

    def test_frames_are_padded_with_the_h3_grey(self):
        sq = SC.square(np.zeros((20, 10, 3), np.uint8), 20)
        self.assertTrue(bool((sq[:, :5] == SC.PAD_GREY).all()) and bool((sq[:, 5:15] == 0).all()) and bool((sq[:, 15:] == SC.PAD_GREY).all()))

    def test_a_matte_without_its_video_is_refused(self):
        with self.assertRaisesRegex(g.UserError, "frames_3 is not"):
            SC.solve_cameras_da3(self.ctx, frames=g.ImageValue(torch.rand(3, 28, 28, 3)), matte=None, model=self.model,
                                 matte_3=g.MaskValue(torch.ones(3, 28, 28)), resolution=56)

    def test_cameras_between_follow_the_slerp(self):
        a, b = np.eye(4), np.eye(4)
        b[:3, :3] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
        b[:3, 3] = -b[:3, :3] @ np.array([2.0, 0, 0])
        mats = SC.fill_cameras({0: a, 4: b}, [6])
        self.assertTrue(np.allclose(mats[0], a) and np.allclose(mats[4], b) and np.allclose(mats[5], b))
        half = mats[2]
        self.assertTrue(np.allclose(-half[:3, :3].T @ half[:3, 3], [1.0, 0, 0]))
        self.assertAlmostEqual(math.degrees(math.acos((np.trace(half[:3, :3]) - 1) / 2)), 45.0, places=5)


def scene(n=400, frames=25, size=40, seed=0):
    """Coloured Gaussians of our own seen by a ring of cameras: the ground truth, its cameras with noisy seed points, frames, mattes."""
    gen = torch.Generator().manual_seed(seed)
    means = torch.randn(n, 3, generator=gen) * torch.tensor([0.35, 0.5, 0.35])
    colours = torch.where(means[:, 1:2] > 0, torch.tensor([[0.9, 0.3, 0.2]]), torch.tensor([[0.2, 0.5, 0.9]]))
    gt = Splat(means, torch.full((n, 3), -2.6), torch.tensor([[1.0, 0, 0, 0]]).repeat(n, 1), torch.full((n,), 2.0), (colours - 0.5) / R.SH_C0,
               None, axes="opencv")
    mats, ks, f = [], [], size * 1.2
    for i in range(frames):
        a = 2 * math.pi * i / frames
        eye = torch.tensor([3.0 * math.sin(a), -0.6, -3.0 * math.cos(a)])
        z = -eye / eye.norm()
        x = torch.linalg.cross(torch.tensor([0.0, -1.0, 0.0]), z)
        x = x / x.norm()
        y = torch.linalg.cross(z, x)
        v = torch.eye(4)
        v[:3, :3], v[:3, 3] = torch.stack([x, y, z]), -torch.stack([x, y, z]) @ eye
        mats.append(v)
        ks.append(torch.tensor([[f, 0, size / 2], [0, f, size / 2], [0, 0, 1.0]]))
    cams = Cameras(torch.stack(mats), torch.stack(ks), size, size, points=means + 0.05 * torch.randn(n, 3, generator=gen),
                   colors=torch.full((n, 3), 0.5))
    shots = [R.render(gt, CM.camera(cams, i)) for i in range(frames)]
    return gt, cams, torch.stack([s[0] for s in shots]), torch.stack([s[1] for s in shots])


def fake_ctx(folder: Path):
    seq = [0]

    def temp_path(suffix):
        seq[0] += 1
        return folder / f"t{seq[0]}{suffix}"

    return SimpleNamespace(temp_path=temp_path, progress=lambda *a: None, check_cancelled=lambda: None, device=None,
                           log=SimpleNamespace(info=lambda *a: None, warning=lambda *a: None))


class Mcmc(unittest.TestCase):
    def make(self, n=300, seed=0):
        gen = torch.Generator().manual_seed(seed)
        p = {"means": torch.randn(n, 3, generator=gen), "scales": -3 + 0.5 * torch.randn(n, 3, generator=gen),
             "quats": torch.randn(n, 4, generator=gen), "opacities": torch.randn(n, generator=gen) * 3 - 1,
             "sh0": torch.rand(n, 3, generator=gen), "shN": torch.randn(n, 3, 3, generator=gen) * 0.1}
        params = {k: torch.nn.Parameter(v.clone()) for k, v in p.items()}
        opts = {k: torch.optim.Adam([{"params": params[k], "lr": 1e-3, "name": k}], eps=1e-15) for k in params}
        sum((v ** 2).sum() for v in params.values()).backward()
        for o in opts.values():
            o.step()
            o.zero_grad()
        return params, opts

    def test_the_moves_equal_gsplats_on_a_fixed_seed(self):
        pa, oa = self.make()
        pb, ob = self.make()
        ref = oracle_mcmc.MCMCStrategy(cap_max=330, refine_start_iter=0, refine_stop_iter=1000, refine_every=10, min_opacity=0.05)
        state = ref.initialize_state()
        ours = MCMC(cap_max=330, refine_start_iter=0, refine_stop_iter=1000, refine_every=10, min_opacity=0.05)
        torch.manual_seed(3)
        for step in range(1, 31):
            ref.step_post_backward(pa, oa, state, step, {}, lr=1e-3)
        torch.manual_seed(3)
        moved = [ours.step(pb, ob, step, lr=1e-3) for step in range(1, 31)]
        self.assertTrue(any(m for m, _ in moved) and any(a for _, a in moved))
        for k in pa:
            self.assertEqual(pa[k].shape, pb[k].shape)
            self.assertLess(float((pa[k] - pb[k]).abs().max()), 1e-5, k)
            for moment in ("exp_avg", "exp_avg_sq"):
                self.assertTrue(torch.equal(oa[k].state[pa[k]][moment], ob[k].state[pb[k]][moment]), (k, moment))
        self.assertEqual(len(pb["means"]), 330)  # the cap

    def test_copies_of_a_relocated_gaussian_look_like_it(self):
        op = torch.tensor([0.2, 0.6, 0.95, 0.5])
        n = torch.tensor([1, 2, 3, 5])
        new_op, _ = relocation(op, torch.ones(4, 3), n, binomials())
        self.assertLess(float((1 - (1 - new_op) ** n - op).abs().max()), 1e-5)


class Training(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)

    def test_bands_give_the_gradients_of_one_picture(self):
        gt, cams, imgs, _ = scene(n=60, frames=4, size=24)
        params = {k: torch.nn.Parameter(getattr(gt, k).clone()) for k in ("means", "scales", "quats", "opacities", "sh0")}
        params["shN"] = torch.nn.Parameter(torch.zeros(60, 0, 3))
        grads = []
        for max_pairs in (10 ** 9, 300):
            for p in params.values():
                p.grad = None
            T.draw(params, CM.camera(cams, 1), 0, True, lambda rgb, a: ((rgb - imgs[0]) ** 2).mean() + a.mean(), max_pairs)
            grads.append({k: p.grad.clone() for k, p in params.items() if p.grad is not None})
        self.assertGreater(len(R.bands(R.project(gt.means, gt.quats, gt.scales, gt.opacities, gt.sh0, gt.shN, CM.camera(cams, 1)), 24, 300)), 2)
        for k in grads[0]:
            self.assertLess(float((grads[0][k] - grads[1][k]).abs().max()), 1e-6 + 1e-5 * float(grads[0][k].abs().max()), k)
        # bands no Gaussian reaches (the lower half of the picture here) are passed over
        low = CM.camera(cams, 1)
        low = R.Camera(low.viewmat, low.fx, low.fy, low.cx, low.cy - 14, low.width, low.height)
        for p in params.values():
            p.grad = None
        T.draw(params, low, 0, True, lambda rgb, a: ((rgb - imgs[0]) ** 2).mean() + a.mean(), 300)
        self.assertGreater(float(params["means"].grad.abs().sum()), 0)

    def test_a_step_goes_back_through_the_projection_once(self):
        """Every band went back through the projection of all Gaussians, so a step's time grew with bands x Gaussians."""
        gt, cams, imgs, _ = scene(n=60, frames=2, size=24)
        params = {k: torch.nn.Parameter(getattr(gt, k).clone()) for k in ("means", "scales", "quats", "opacities", "sh0")}
        params["shN"] = torch.nn.Parameter(torch.zeros(60, 0, 3))
        project, passes = T.project, []

        def counted(*args, **kwargs):
            p = project(*args, **kwargs)
            p.means2d.register_hook(lambda grad: passes.append(1))
            return p

        with mock.patch.object(T, "project", counted):
            T.draw(params, CM.camera(cams, 1), 0, True, lambda rgb, a: ((rgb - imgs[0]) ** 2).mean() + a.mean(), 300)
        self.assertEqual(len(passes), 1)

    def crowd(self, n=150, size=24):
        """Overlapping Gaussians, many of them nearly opaque, so pixels fill up and stop counting: parameters and a camera."""
        gen = torch.Generator().manual_seed(5)
        _, cams, imgs, _ = scene(n=10, frames=2, size=size)
        v = {"means": torch.randn(n, 3, generator=gen) * 0.4, "scales": torch.randn(n, 3, generator=gen) * 0.5 - 1.8,
             "quats": torch.randn(n, 4, generator=gen), "opacities": torch.randn(n, generator=gen) * 3 + 1,
             "sh0": torch.rand(n, 3, generator=gen), "shN": torch.randn(n, 3, 3, generator=gen) * 0.1}
        return {k: torch.nn.Parameter(x) for k, x in v.items()}, CM.camera(cams, 1), lambda rgb, a: ((rgb - imgs[0]) ** 2).mean() + a.mean()

    def drawn(self, params, cam, loss, max_pairs):
        for p in params.values():
            p.grad = None
        rgb, alpha, value = T.draw(params, cam, 1, True, loss, max_pairs)
        return rgb, alpha, value, {k: p.grad.clone() for k, p in params.items()}

    def test_the_picture_and_gradients_are_the_plain_rules(self):
        """Against the rules written out pixel by pixel: every Gaussian at every pixel, front to back, a running product."""
        params, cam, loss = self.crowd()
        p = R.project(*(params[k].double() for k in ("means", "quats", "scales", "opacities", "sh0", "shN")), cam, True)
        order = torch.sort(p.depths.detach(), stable=True).indices
        order = order[p.radii[order] > 0]
        ys, xs = torch.meshgrid(torch.arange(24) + 0.5, torch.arange(24) + 0.5, indexing="ij")
        rgb, left, full = torch.zeros(24, 24, 3).double(), torch.ones(24, 24).double(), torch.zeros(24, 24, dtype=torch.bool)
        for i in order.tolist():
            dx, dy = p.means2d[i, 0] - xs, p.means2d[i, 1] - ys
            a = p.opacities[i] * torch.exp(-0.5 * (p.conics[i, 0] * dx ** 2 + p.conics[i, 2] * dy ** 2) - p.conics[i, 1] * dx * dy)
            a = a.clamp_max(R.ALPHA_MAX)
            a = torch.where((dx.abs() <= p.radii[i]) & (dy.abs() <= p.radii[i]) & (a >= R.ALPHA_MIN) & ~full, a, torch.zeros_like(a))
            full = full | ((a > 0) & (left * (1 - a) <= R.T_MIN))
            a = torch.where(full, torch.zeros_like(a), a)
            rgb, left = rgb + (left * a)[..., None] * p.colors[i], left * (1 - a)
        self.assertTrue(bool(full.any()))
        want_loss = loss(rgb, 1 - left)
        want = dict(zip(params, torch.autograd.grad(want_loss, list(params.values()))))
        for max_pairs in (10 ** 9, 2000):
            got_rgb, got_alpha, _, grads = self.drawn(params, cam, loss, max_pairs)
            self.assertLess(float((got_rgb - rgb).abs().max()), 1e-5)
            self.assertLess(float((got_alpha - (1 - left)).abs().max()), 1e-5)
            for k in params:
                self.assertLess(float((grads[k] - want[k]).norm() / want[k].norm()), 1e-4, k)

    def test_a_step_sorts_its_pairs_once(self):
        """The pairs were made and sorted for the picture, and again for its gradients."""
        params, cam, loss = self.crowd()
        with torch.no_grad():
            p = R.project(*(params[k] for k in ("means", "quats", "scales", "opacities", "sh0", "shN")), cam, True)
        count = len(R.bands(p, cam.height, 2000))
        self.assertGreater(count, 2)
        with mock.patch.object(R, "_pairs", wraps=R._pairs) as made:
            self.drawn(params, cam, loss, 2000)
        self.assertEqual(made.call_count, count)

    def test_pairs_beyond_the_room_for_them_are_sorted_again(self):
        """A step keeps a set number of sorted pairs, so its memory does not grow with the splat; the gradients do not change."""
        params, cam, loss = self.crowd()
        want = self.drawn(params, cam, loss, 2000)
        with mock.patch.object(R, "_pairs", wraps=R._pairs) as made:
            self.drawn(params, cam, loss, 2000)
            once = made.call_count
            for room, times in ((0, 2 * once), (1, None)):
                made.reset_mock()
                with mock.patch.object(T, "KEPT_BANDS", room):
                    got = self.drawn(params, cam, loss, 2000)
                self.assertEqual(made.call_count, times) if times else self.assertIn(made.call_count, range(once + 1, 2 * once))
                self.assertTrue(torch.equal(got[0], want[0]) and torch.equal(got[1], want[1]))
                for k in params:
                    self.assertLess(float((got[3][k] - want[3][k]).norm() / want[3][k].norm()), 1e-5, k)

    def test_boxes_cut_to_where_alpha_shows_give_the_same_picture(self):
        gen = torch.Generator().manual_seed(4)
        n = 300
        s = Splat(torch.randn(n, 3, generator=gen) * 0.4, torch.randn(n, 3, generator=gen) * 0.6 - 2.5, torch.randn(n, 4, generator=gen),
                  torch.randn(n, generator=gen) * 3 - 2, torch.rand(n, 3, generator=gen), None)
        _, cams, _, _ = scene(n=10, frames=2, size=40)
        cam = CM.camera(cams, 0)
        p = R.project(s.means, s.quats, s.scales, s.opacities, s.sh0, s.shN, cam, True)
        tight = R._extents(p)
        square = (torch.where(p.radii > 0, p.radii.float(), 0.0),) * 2
        with mock.patch.object(R, "_extents", lambda q: square):  # the 3-sigma squares alone
            want = R.composite(p, 40, 40, torch.zeros(3))
            many = len(R._pairs(p, R.front_to_back(p), (0, 40), 40)[0])
        got = R.composite(p, 40, 40, torch.zeros(3))
        few = len(R._pairs(p, R.front_to_back(p), (0, 40), 40)[0])
        self.assertTrue(torch.equal(want[0], got[0]) and torch.equal(want[1], got[1]))
        self.assertLess(few, 0.7 * many)
        self.assertTrue(bool((tight[0] <= p.radii).all()))

    def test_the_frames_are_read_from_disk_one_at_a_time(self):
        _, _, imgs, alphas = scene(n=30, frames=3, size=16)
        store = T.FrameStore(self.dir / "frames", imgs, alphas)
        self.assertTrue((self.dir / "frames" / "frames.npy").is_file() and isinstance(store.rgb, np.memmap))
        rgb, a = store.get(2, torch.device("cpu"))
        self.assertLess(float((rgb - imgs[2]).abs().max()), 0.5 / 255 + 1e-6)
        self.assertLess(float((a - alphas[2]).abs().max()), 0.5 / 255 + 1e-6)

    def test_a_tiny_scene_trains_to_a_set_psnr(self):
        _, cams, imgs, alphas = scene()
        store = T.FrameStore(self.dir / "f", imgs, alphas)
        s = T.Settings(steps=1000, cap_max=800, refine_start=100, pose_refine=False)
        res = T.train(store, cams, s, device=torch.device("cpu"))
        self.assertEqual(res.held, [1, 13])
        self.assertGreater(res.held_psnr, 18.0)
        self.assertGreater(res.train_psnr, 22.0)
        self.assertLessEqual(res.splat.count, 800)
        self.assertEqual((res.splat.axes, res.splat.up, res.splat.antialiased), ("opencv", (0.0, -1.0, 0.0), True))
        short = T.Settings(steps=20, cap_max=800, pose_refine=False)
        a, b = (T.train(T.FrameStore(self.dir / n, imgs, alphas), cams, short, device=torch.device("cpu")).splat for n in "gh")
        other = T.train(T.FrameStore(self.dir / "i", imgs, alphas), cams, T.Settings(steps=20, cap_max=800, pose_refine=False, seed=1),
                        device=torch.device("cpu")).splat
        self.assertTrue(all(torch.equal(getattr(a, k), getattr(b, k)) for k in ("means", "scales", "quats", "opacities", "sh0", "shN")))
        self.assertGreater(float((a.quats - other.quats).abs().max()), 1e-2)

    def test_the_upright_splat_and_cameras_see_what_the_trained_ones_saw(self):
        gt, cams, imgs, alphas = scene(n=120, frames=13, size=32)
        s = T.Settings(steps=30, cap_max=200, refine_start=5, pose_refine=True, pose_start=10, sh_degree=2)
        res = T.train(T.FrameStore(self.dir / "f", imgs, alphas), cams, s, device=torch.device("cpu"))
        # the first camera is in front (-z), its up is the scene's up (-y)
        c0 = res.cameras.centres()[0]
        self.assertLess(float(c0[2]), 0)
        self.assertLess(abs(float(c0[0])), 1e-3 * float(c0.norm()) + 1e-4)
        up = -res.cameras.viewmats[: res.cameras.groups[0], 1, :3].mean(0)
        self.assertGreater(float(up / up.norm() @ torch.tensor([0.0, -1.0, 0.0])), 0.9999)
        # pose refinement moved the cameras
        self.assertGreater(float((res.cameras.viewmats[:, :3, :3] @ res.cameras.viewmats[0, :3, :3].T
                                  - cams.viewmats[:, :3, :3] @ cams.viewmats[0, :3, :3].T).abs().max()), 1e-7)

    def test_spherical_harmonics_turn_with_the_scene(self):
        gen = torch.Generator().manual_seed(2)
        r = CM.rodrigues(torch.tensor([0.3, -1.1, 0.7]))
        for degree in (1, 2, 3):
            k = {1: 3, 2: 8, 3: 15}[degree]
            shn = torch.randn(5, k, 3, generator=gen)
            m = T.sh_rotation(r, degree)
            d = torch.nn.functional.normalize(torch.randn(50, 3, generator=gen), dim=1)
            before = torch.einsum("mk,nkc->nmc", T.sh_basis(d, degree), shn)
            after = torch.einsum("mk,nkc->nmc", T.sh_basis(d @ r.T, degree), torch.einsum("ij,njc->nic", m, shn))
            self.assertLess(float((before - after).abs().max()), 1e-4, degree)

    def test_a_frame_that_sees_no_gaussian_is_passed_over(self):
        _, cams, imgs, alphas = scene(n=50, frames=5, size=16)
        away = cams.viewmats.clone()
        away[2, :3, 3] += torch.tensor([0.0, 0.0, -50.0])  # everything behind this camera
        cams = Cameras(away, cams.intrinsics, 16, 16, points=cams.points, colors=cams.colors)
        T.train(T.FrameStore(self.dir / "f", imgs, alphas), cams, T.Settings(steps=20, pose_refine=False), device=torch.device("cpu"))

    def test_training_runs_in_the_workers_inference_mode(self):
        _, cams, imgs, alphas = scene(n=50, frames=5, size=16)
        with torch.inference_mode():  # as the worker runs every node, its inputs inference tensors
            cams = Cameras(cams.viewmats.clone(), cams.intrinsics.clone(), 16, 16, points=cams.points.clone(), colors=cams.colors.clone())
            res = T.train(T.FrameStore(self.dir / "f", imgs, alphas), cams, T.Settings(steps=5), device=torch.device("cpu"))
            ft = T.train(T.FrameStore(self.dir / "g", imgs, alphas), cams, T.Settings(steps=5), device=torch.device("cpu"), init=res.splat)
        self.assertGreater(ft.splat.count, 0)

    def test_cancelling_stops_the_run(self):
        _, cams, imgs, alphas = scene(n=50, frames=5, size=16)
        calls = []

        def check():
            calls.append(1)
            if len(calls) > 3:
                raise g.Cancelled()

        with self.assertRaises(g.Cancelled):
            T.train(T.FrameStore(self.dir / "f", imgs, alphas), cams, T.Settings(steps=100), device=torch.device("cpu"), check=check)


class Nodes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.tmp = tmp
        cls.dir = Path(tmp.name)
        cls.ctx = fake_ctx(cls.dir)
        cls.gt, cls.cams, cls.imgs, cls.alphas = scene(frames=25, size=32)
        cls.out = train_splat(cls.ctx, cameras=cls.cams, frames=g.ImageValue(cls.imgs), mattes=g.MaskValue(cls.alphas), steps=150, cap_max=500)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_train_splat_gives_a_splat_its_cameras_and_a_view_sheet(self):
        out = self.out
        self.assertIsInstance(out["splat"], Splat)
        self.assertEqual(out["cameras"].count, 25)
        self.assertEqual(tuple(out["views"].tensor.shape), (1, 5 * 16, 6 * 16, 3))  # tiles a third of the frame, at least 16 px
        self.assertIn("held-out PSNR", out["info"])
        self.assertEqual(list(self.dir.iterdir()), [])  # the frame files are gone
        with self.assertRaisesRegex(g.UserError, "the frames are 3"):
            train_splat(self.ctx, cameras=self.cams, frames=g.ImageValue(self.imgs[:3]), steps=10)

    def test_rings_follow_the_cameras_and_finetune_trains_on_them(self):
        rings = render_splat_rings(self.ctx, splat=self.out["splat"], cameras=self.out["cameras"], width=32, height=48, ring_length=8)
        self.assertEqual(tuple(rings["ring_1"].tensor.shape), (8, 48, 32, 3))
        self.assertEqual(tuple(rings["ring_2"].tensor.shape), (8, 48, 32, 3))  # the head ring
        self.assertEqual(tuple(rings["ring_3"].tensor.shape), (1, 48, 32, 3))
        self.assertEqual(rings["cameras"].groups, [8, 8])
        first = rings["cameras"].viewmats[0]
        self.assertLess(float((first - self.out["cameras"].viewmats[0]).abs().max()), 1e-5)
        ft = finetune_splat(self.ctx, splat=self.out["splat"], cameras=rings["cameras"], frames=rings["frames"], steps=30, cap_max=700)
        self.assertGreaterEqual(ft["splat"].count, 1)
        self.assertIn("30 steps on 14 frames", ft["info"])

    def test_guides_circle_high_overhead_and_low_in_depth_clay(self):
        gd = render_splat_guides(self.ctx, splat=self.out["splat"], cameras=self.out["cameras"], length=3, mode="depth_clay")
        self.assertEqual(tuple(gd["high_guide"].frames.shape), (3, 480, 480, 3))
        self.assertEqual(tuple(gd["low_f0"].tensor.shape), (1, 1152, 1152, 3))
        clay = gd["high_guide"].frames
        self.assertTrue(bool((clay[..., 0] == clay[..., 1]).all()))  # grey shades only
        self.assertAlmostEqual(float(clay[0, 0, 0, 0]), round(RD.GREY * 255) / 255, places=5)
        cams = gd["cameras"]
        frame = CM.subject_frame(self.out["cameras"], RD.solid_centre(self.out["splat"]))
        up = frame.up.float()
        el = [math.degrees(math.asin(float((c - frame.centre.float()) @ up / (c - frame.centre.float()).norm()))) for c in cams.centres()]
        self.assertAlmostEqual(el[0], 45.0, places=3)
        self.assertGreater(el[4], 65.0)
        self.assertLess(el[7], -42.0)

    def test_reference_views_pick_the_frames_round_the_subject(self):
        rv = splat_reference_views(self.ctx, cameras=self.out["cameras"], frames=g.ImageValue(self.imgs), mattes=g.MaskValue(self.alphas),
                                   picture=g.ImageValue(self.imgs[:1]))
        self.assertEqual(tuple(rv["face_grid"].tensor.shape), (1, 840, 1260, 3))
        self.assertEqual(tuple(rv["body_sheet"].tensor.shape), (1, 576, 1536, 3))
        # 25 frames on a full turn: back is frame 12 or 13, right and left a quarter turn either way
        u8 = (self.imgs * 255).round() / 255
        back = [i for i in range(25) if torch.equal(rv["back"].tensor[0], u8[i])]
        self.assertTrue(set(back) & {12, 13})


if __name__ == "__main__":
    unittest.main()
