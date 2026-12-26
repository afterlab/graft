"""Apple FLiTo on tiny random weights of our own: Graft's networks and steps against the port they are adapted from
(dev/graft_3d_dev/oracle_flito.py, OzzyGT/flito_custom_blocks cut down), the picture's preparation, the turn into the splat's and the
mesh's frame (rotations and spherical harmonics), the model folder the loader takes or refuses (Apple's Lightning .ckpt files among
them), and the nodes.

Run in a worker environment: `python -m unittest discover -s python/graft-worker/tests`."""

from __future__ import annotations

import json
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
import numpy as np
import torch
from PIL import Image
from safetensors.torch import save_file

from graft_3d.flito import image as I
from graft_3d.flito import loaders, run
from graft_3d.flito.gaussians import TURN, quat_of, sh_basis, sh_turn, to_splat
from graft_3d.flito.mesh import nearest_gaussian_colors, to_mesh
from graft_3d.flito.nodes import image_to_mesh_flito, image_to_splat_flito, load_flito
from graft_3d.splat.rasterize import quat_to_rotmat, sh_colors
from graft_3d_dev import oracle_flito as O

DINO = {"architectures": ["Dinov2WithRegistersModel"], "model_type": "dinov2_with_registers", "hidden_size": 32, "num_hidden_layers": 4,
        "num_attention_heads": 2, "num_register_tokens": 4, "patch_size": 14, "image_size": 518, "mlp_ratio": 4, "layerscale_value": 1.0,
        "layer_norm_eps": 1e-6, "qkv_bias": True, "use_swiglu_ffn": False, "hidden_act": "gelu", "num_channels": 3}
TINY = {
    "image_adapter": {"patch_size": 14, "in_channels": 4, "embed_dim": 32, "num_prefix_tokens": 5, "dino_layers": [0, 1, 2, 3]},
    "transformer": {"num_latents": 64, "latent_channels": 8, "cond_channels": 160, "hidden_dim": 64, "num_layers": 2,
                    "num_attention_heads": 2, "ffn_inner_dim": 128, "num_time_tokens": 4, "frequency_dim": 32},
    "voxel_decoder": {"latent_channels": 8, "hidden_dim": 32, "inner_dim": 64, "num_layers": 1, "num_attention_heads": 2,
                      "num_self_attention": 1, "mlp_ratio": 2, "resolution": 16, "out_channels": 8},
    "occupancy_decoder": {"latent_channels": 8, "out_channels": 1, "block_out_channels": [32, 16, 8], "layers_per_block": 1, "num_mid_blocks": 1},
    "gaussian_decoder": {"latent_channels": 8, "hidden_dim": 32, "num_layers": 1, "num_attention_heads": 2, "num_self_attention": 2,
                         "mlp_ratio": 2, "num_pos_freqs": 4, "max_pos_freq_log2": 12.0, "gaussians_per_voxel": 2, "sh_degree": 3,
                         "window_size": 0.25, "offset_scale": 0.05, "scale_max": 0.01, "scale_min": 0.001, "opacity_bias": 0.1},
    "mesh_voxel_decoder": {"latent_channels": 8, "hidden_dim": 32, "inner_dim": 64, "num_layers": 1, "num_attention_heads": 2,
                           "num_self_attention": 1, "mlp_ratio": 2, "resolution": 16, "out_channels": 8},
    "mesh_decoder": {"latent_channels": 8, "hidden_dim": 32, "num_layers": 1, "num_attention_heads": 2, "num_self_attention": 2,
                     "mlp_ratio": 2, "num_pos_freqs": 4, "max_pos_freq_log2": 12.0, "window_size": 0.25, "upsample_channels": [32, 32],
                     "out_channels": 101},
}
ORACLE = {"image_adapter": O.FLiToImageAdapter, "transformer": O.FLiToTransformerModel, "voxel_decoder": O.FLiToVoxelDecoder,
          "occupancy_decoder": O.FLiToOccupancyDecoder, "gaussian_decoder": O.FLiToGaussianDecoder, "mesh_voxel_decoder": O.FLiToVoxelDecoder,
          "mesh_decoder": O.FLiToMeshDecoder}


def randomise(module: torch.nn.Module, seed: int) -> None:
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in module.named_parameters():
            leaf = name.rsplit(".", 1)[-1]
            if leaf.endswith("_scale"):
                p.copy_(0.5 + 0.1 * torch.randn(p.shape, generator=gen))
            elif leaf in ("query_embed", "prefix_tokens", "time_pos_embed", "register_tokens", "cls_token", "mask_token", "position_embeddings"):
                p.copy_(0.5 * torch.randn(p.shape, generator=gen))
            elif p.ndim == 1 and leaf == "weight":
                p.copy_(1 + 0.1 * torch.randn(p.shape, generator=gen))
            elif p.ndim == 1:
                p.copy_(0.05 * torch.randn(p.shape, generator=gen))
            else:
                p.copy_(torch.randn(p.shape, generator=gen) / math.sqrt(p[0].numel()))
        for name, b in module.named_buffers():
            if name.endswith("freqs"):  # stored values that a fresh computation does not give
                b.mul_(1 + 1e-3 * torch.randn(b.shape, generator=gen))


def oracle_parts(seed: int = 0, mesh: bool = True) -> dict[str, torch.nn.Module]:
    from transformers import Dinov2WithRegistersConfig, Dinov2WithRegistersModel

    torch.manual_seed(seed)
    raw = {k: v for k, v in DINO.items() if k not in ("architectures", "model_type")}
    cfg = Dinov2WithRegistersConfig(**raw)
    cfg._attn_implementation = "sdpa"
    parts = {"image_encoder": Dinov2WithRegistersModel(cfg)}
    for part, cls in ORACLE.items():
        if mesh or part not in loaders.MESH_PARTS:
            parts[part] = cls(**{k: tuple(v) if isinstance(v, list) else v for k, v in TINY[part].items()})
    for i, m in enumerate(parts.values()):
        randomise(m, seed * 10 + i)
        m.eval()
    # A positive occupancy bias, so that the random field occupies cells.
    with torch.no_grad():
        parts["occupancy_decoder"].conv_out.bias.fill_(0.5)
    return parts


def configs(parts: dict) -> dict:
    return {p: dict(DINO) if p == "image_encoder" else dict(TINY[p]) for p in parts}


def ours(parts: dict) -> loaders.FLiTo:
    net = loaders.FLiTo(configs(parts)).eval()
    for p, m in parts.items():
        getattr(net, p).load_state_dict(m.state_dict())
    return net


def write_folder(root: Path, parts: dict, *, dtype: torch.dtype = torch.float32) -> Path:
    folder = root / loaders.FOLDER
    for p, m in parts.items():
        (folder / p).mkdir(parents=True, exist_ok=True)
        state = {k: v.detach().to(dtype).contiguous() for k, v in m.state_dict().items()}
        name = "model.safetensors" if p == "image_encoder" else "diffusion_pytorch_model.safetensors"
        save_file(state, str(folder / p / name))
        cfg = dict(DINO) if p == "image_encoder" else {"_class_name": loaders.PARTS[p][0], **TINY[p]}
        (folder / p / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    (folder / "modular_model_index.json").write_text(json.dumps({"_class_name": "ModularPipeline"}), encoding="utf-8")
    return folder


def picture(h: int = 90, w: int = 120, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor, Image.Image]:
    """A picture with a soft-edged object off the centre; as tensors and as the RGBA PNG the port reads."""
    gen = torch.Generator().manual_seed(seed)
    yy, xx = torch.meshgrid(torch.linspace(-1, 1, h), torch.linspace(-1, 1, w), indexing="ij")
    alpha = ((0.55 - ((xx - 0.1) ** 2 / 0.5 + (yy + 0.05) ** 2 / 0.4)) * 8).clamp(0, 1)
    rgb = torch.rand(h, w, 3, generator=gen)
    rgb8, a8 = (rgb * 255 + 0.5).to(torch.uint8), (alpha * 255 + 0.5).to(torch.uint8)
    pil = Image.fromarray(np.dstack([rgb8.numpy(), a8.numpy()]), "RGBA")
    return rgb8.float() / 255, a8.float() / 255, pil


def threshold(probs: torch.Tensor, keep: int) -> float:
    """A threshold between the keep-th and the next most likely cell."""
    top = probs.flatten().sort(descending=True).values
    return float((top[keep - 1] + top[keep]) / 2)


class Preparation(unittest.TestCase):
    def test_the_crop_and_area_resize_are_the_ports(self):
        for fill in (0.8, 0.5, 1.0):
            rgb, alpha, pil = picture()
            got, box = I.prepare(rgb, alpha, fill)
            want = torch.from_numpy(O.prepare_rgba(pil, fill)).permute(2, 0, 1)[None]
            self.assertEqual(tuple(got.shape), (1, 4, 518, 518))
            self.assertTrue(torch.equal(got, want), f"fill {fill}")
            self.assertEqual(len(box), 4)

    def test_an_empty_mask_is_refused(self):
        rgb, alpha, _ = picture()
        with self.assertRaises(ValueError):
            I.prepare(rgb, alpha * 0.5, 0.8)


class Network(unittest.TestCase):
    def test_the_whole_pipeline_matches_the_port(self):
        """Image tokens, the one mean-flow step, the occupancy and the Gaussians, in float64, so that what differs is the code."""
        parts = oracle_parts(0, mesh=False)
        net = ours(parts).double()
        parts = {k: v.double() for k, v in parts.items()}
        rgb, alpha, pil = picture()
        noise = torch.randn(1, 64, 8, generator=torch.Generator().manual_seed(5), dtype=torch.float64)
        probe = O.oracle_pipeline(parts, pil, noise, occupancy_threshold=0.999999)
        lat = probe["latents"].float() * O.LATENT_STD + O.LATENT_MEAN
        with torch.no_grad():
            probs = parts["occupancy_decoder"](parts["voxel_decoder"](lat.double())).float()[:, 0].sigmoid()
        t = threshold(probs, 120)
        want = O.oracle_pipeline(parts, pil, noise, occupancy_threshold=t)
        rgba, _ = I.prepare(rgb, alpha, 0.8)
        cond = I.tokens(net.image_encoder, net.image_adapter, rgba)
        self.assertLess(float((cond - want["image_embeds"]).abs().max()), 1e-10, "image tokens")
        got_lat = run.latents(net, rgba, noise)
        self.assertLess(float((got_lat - (want["latents"].float() * O.LATENT_STD + O.LATENT_MEAN)).abs().max()), 1e-9, "latents")
        gs = run.gaussians(net, got_lat, t)
        ref = want["gaussians"][0]
        self.assertEqual(int(want["occupancy"].sum()), 120)
        self.assertEqual(gs.xyz.shape[0], 120 * 2)
        for a, b, what in ((gs.xyz, ref.xyz, "centres"), (gs.scales, ref.scales, "scales"), (gs.rotations, ref.rotations, "rotations"),
                           (gs.opacities, ref.opacities, "opacities"), (gs.sh, ref.sh, "harmonics")):
            self.assertEqual(a.shape, b.shape, what)
            self.assertLess(float((a.double() - b.double()).abs().max() / b.double().abs().max()), 1e-9, what)
        self.assertGreater(float(gs.sh.std()), 1e-3, "the random weights reach the output")

    def test_the_mesh_matches_the_port(self):
        """The mesh voxels, the mesh decoder's FlexiCubes features, the surface and its colours, on a compact block of cells (a stub
        occupancy decoder gives the same cells to both)."""
        parts = oracle_parts(1)

        class Block(torch.nn.Module):
            def forward(self, latent):
                logits = torch.full((latent.shape[0], 1, 64, 64, 64), -10.0, dtype=latent.dtype)
                logits[:, :, 30:33, 29:33, 31:34] = 10.0
                return logits

        parts["occupancy_decoder"] = Block()
        net = ours({k: v for k, v in parts.items() if k != "occupancy_decoder"} | {"occupancy_decoder": oracle_parts(1)["occupancy_decoder"]})
        net.occupancy_decoder = Block()
        _, _, pil = picture(seed=2)
        rgb, alpha, _ = picture(seed=2)
        noise = torch.randn(1, 64, 8, generator=torch.Generator().manual_seed(7))
        want = O.oracle_pipeline(parts, pil, noise, use_mesh=True)
        rgba, _ = I.prepare(rgb, alpha, 0.8)
        lat = run.latents(net, rgba, noise)
        gs = run.gaussians(net, lat)
        vertices, faces, colors = run.mesh(net, lat, gs)
        ref = want["mesh"][0]
        self.assertGreater(faces.shape[0], 10, "a surface was made")
        self.assertEqual(faces.shape, ref.faces.shape)
        self.assertTrue(torch.equal(faces, ref.faces))
        self.assertLess(float((vertices - ref.vertices).abs().max()), 1e-5)
        self.assertLess(float((colors - ref.vertex_colors).abs().max()), 1e-5)
        mesh = to_mesh(vertices, faces, colors)
        self.assertEqual(mesh.up, "y")
        self.assertTrue(torch.allclose(mesh.vertices, (vertices.double() @ TURN.T).float()))


class Frame(unittest.TestCase):
    def test_the_basis_is_the_rasterisers(self):
        gen = torch.Generator().manual_seed(0)
        d = torch.nn.functional.normalize(torch.randn(300, 3, generator=gen), dim=-1)
        coef = 0.05 * torch.randn(300, 15, 3, generator=gen)
        want = sh_colors(torch.zeros(300, 3), coef, d) - 0.5
        got = torch.einsum("nk,nkc->nc", sh_basis(d, 15), coef)
        self.assertLess(float((got - want).abs().max()), 1e-6)

    def test_turned_harmonics_give_the_same_colours_from_the_turned_directions(self):
        gen = torch.Generator().manual_seed(1)
        coef = torch.randn(15, 3, generator=gen, dtype=torch.float64)
        d = torch.nn.functional.normalize(torch.randn(500, 3, generator=gen, dtype=torch.float64), dim=-1)
        for k in (3, 8, 15):
            m = sh_turn(TURN, k)
            before = sh_basis(d, k) @ coef[:k]
            after = sh_basis(d @ TURN.T, k) @ (m @ coef[:k])
            self.assertLess(float((before - after).abs().max()), 1e-10, f"degree up to {k}")

    def test_the_splat_is_turned_as_a_whole(self):
        gen = torch.Generator().manual_seed(2)
        n = 50
        q = torch.nn.functional.normalize(torch.randn(n, 4, generator=gen), dim=-1)
        gs = SimpleNamespace(xyz=torch.rand(n, 3, generator=gen) * 2 - 1, scales=torch.rand(n, 3, generator=gen) * 0.01 + 1e-3,
                             rotations=q, opacities=torch.rand(n, 1, generator=gen), sh=torch.randn(n, 16, 3, generator=gen))
        s = to_splat(gs)
        self.assertEqual((s.axes, s.up), ("opengl", (0.0, 1.0, 0.0)))
        self.assertTrue(torch.allclose(s.means, (gs.xyz.double() @ TURN.T).float()))
        self.assertTrue(torch.allclose(quat_to_rotmat(s.quats.double()), TURN @ quat_to_rotmat(q.double()), atol=1e-6))
        self.assertTrue(torch.allclose(quat_to_rotmat(quat_of(TURN)[None])[0], TURN, atol=1e-12))
        self.assertTrue(torch.allclose(s.scales, gs.scales.log()))
        self.assertTrue(torch.allclose(torch.sigmoid(s.opacities), gs.opacities[:, 0].clamp(1e-6, 1 - 1e-6), atol=1e-6))
        # A Gaussian looks the same from the same place after the turn.
        d = torch.nn.functional.normalize(torch.randn(n, 3, generator=gen), dim=-1)
        before = sh_colors(gs.sh[:, 0], gs.sh[:, 1:], d)
        after = sh_colors(s.sh0, s.shN, (d.double() @ TURN.T).float())
        self.assertLess(float((before - after).abs().max()), 1e-5)


class Colours(unittest.TestCase):
    def test_vertices_far_from_every_gaussian_take_their_nearest_ones(self):
        """A few Gaussians in one corner and vertices all over the cube (as a small or broken object gives): every vertex takes its
        exact 8 nearest Gaussians, those far away too, without searching ever wider rings of the grid."""
        gen = torch.Generator().manual_seed(5)
        xyz = 0.8 + 0.1 * torch.rand(20, 3, generator=gen)
        vertices = torch.cat([torch.rand(300, 3, generator=gen) * 2 - 1, xyz[:4] + 0.001])
        sh = torch.randn(20, 16, 3, generator=gen)
        opacities = torch.rand(20, 1, generator=gen)
        got = nearest_gaussian_colors(vertices, xyz, sh, opacities)
        nearest = torch.cdist(vertices.double(), xyz.double()).topk(8, dim=1, largest=False).indices
        dist = (vertices[:, None].double() - xyz[nearest].double()).norm(dim=-1)
        weight = opacities.reshape(-1)[nearest].double() / (dist + 1e-3)
        rgb = (sh[:, 0] * 0.28209479177387814 + 0.5).clamp(0, 1)[nearest].double()
        want = ((weight[..., None] * rgb).sum(1) / weight.sum(1, keepdim=True)).float()
        torch.testing.assert_close(got, want, rtol=1e-6, atol=1e-6)


class Folder(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_the_release_folder_loads(self):
        parts = oracle_parts(3)
        folder = write_folder(self.root, parts)
        d = loaders.describe(folder, "fp32")
        self.assertTrue(d["mesh"])
        self.assertEqual(d["stored"], ["fp32"])
        net = loaders.load_flito(d)
        for p, m in parts.items():
            for k, v in m.state_dict().items():
                self.assertTrue(torch.equal(getattr(net, p).state_dict()[k], v), f"{p}.{k}")
        bf = loaders.load_flito(loaders.describe(folder, "bf16"))
        self.assertEqual(bf.transformer.proj_out.weight.dtype, torch.bfloat16)
        for i, emb in enumerate(bf.transformer.time_embed):
            self.assertEqual(emb.freqs.dtype, torch.float32)
            self.assertTrue(torch.equal(emb.freqs, parts["transformer"].time_embed[i].freqs), "the stored frequencies, unrounded")

    def test_a_folder_without_the_mesh_decoders_makes_splats_only(self):
        folder = write_folder(self.root, oracle_parts(3, mesh=False))
        self.assertFalse(loaders.describe(folder, "fp32")["mesh"])

    def test_apples_lightning_checkpoints_are_refused_naming_the_folder(self):
        ckpt = self.root / "flito_1step.ckpt"
        ckpt.write_bytes(b"PK\x03\x04 not opened")
        for target in (ckpt, self.root):
            with self.assertRaises(g.ModelLoadError) as err:
                loaders.describe(target)
            self.assertIn("Lightning", str(err.exception))
            self.assertIn("flito_1step_diffusers", str(err.exception))

    def test_other_folders_are_refused_with_a_sentence(self):
        parts = oracle_parts(3)
        folder = write_folder(self.root, parts)
        cfg = folder / "transformer" / "config.json"
        good = cfg.read_text(encoding="utf-8")
        cfg.write_text(json.dumps({**json.loads(good), "hidden_dim": 96}), encoding="utf-8")
        with self.assertRaises(g.ModelLoadError) as err:
            loaders.describe(folder)
        self.assertIn("of another shape", str(err.exception))
        cfg.write_text(json.dumps({**json.loads(good), "_class_name": "SomethingElse"}), encoding="utf-8")
        with self.assertRaises(g.ModelLoadError) as err:
            loaders.describe(folder)
        self.assertIn("SomethingElse", str(err.exception))
        cfg.write_text(good, encoding="utf-8")
        f16 = self.root / "f16"
        write_folder(f16, parts, dtype=torch.float16)
        with self.assertRaises(g.ModelLoadError) as err:
            loaders.describe(f16 / loaders.FOLDER)
        self.assertIn("F16", str(err.exception))
        (folder / "mesh_decoder" / "diffusion_pytorch_model.safetensors").unlink()
        with self.assertRaises(g.ModelLoadError) as err:
            loaders.describe(folder)
        self.assertIn("mesh_decoder", str(err.exception))
        for p in ("transformer",):
            for f in (folder / p).iterdir():
                f.unlink()
            (folder / p).rmdir()
        with self.assertRaises(g.ModelLoadError) as err:
            loaders.describe(folder)
        self.assertIn("transformer/", str(err.exception))


class Nodes(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        parts = oracle_parts(4)
        self.folder = write_folder(Path(self.tmp.name), parts)
        self.log = []
        self.ctx = self.make_ctx()

    def tearDown(self):
        self.tmp.cleanup()

    def make_ctx(self):
        nets = {}

        def materialize(handle):
            if handle.key not in nets:
                nets[handle.key] = loaders.load_flito(handle.descriptor)
            return SimpleNamespace(module=nets[handle.key])

        @contextmanager
        def use(*entries, workspace=0):
            yield

        return SimpleNamespace(models=SimpleNamespace(materialize=materialize, use=use), progress=lambda *a: None, check_cancelled=lambda: None,
                               noise=lambda seed, shape: torch.randn(shape, generator=torch.Generator().manual_seed(seed)),
                               log=SimpleNamespace(info=lambda *a: self.log.append(a), warning=lambda *a: None))

    def model(self):
        ref = SimpleNamespace(path=str(self.folder), name=self.folder.name, sha256=None)
        return load_flito(self.ctx, folder=ref, dtype="fp32")["model"]

    def test_a_picture_becomes_a_splat_in_opengl_axes(self):
        rgb, alpha, _ = picture()
        out = image_to_splat_flito(self.ctx, model=self.model(), image=g.ImageValue(rgb[None]), mask=g.MaskValue(alpha[None]), seed=3,
                                   fill_ratio=0.8, occupancy_threshold=0.5)
        s = out["splat"]
        self.assertEqual((s.axes, s.up, s.sh_degree), ("opengl", (0.0, 1.0, 0.0), 3))
        self.assertEqual(out["count"], s.count)
        self.assertEqual(s.count % 2, 0, "two Gaussians a cell")
        self.assertLessEqual(float(s.means.abs().max()), 1.06, "inside [-1, 1]^3 and a cell's offset")
        again = image_to_splat_flito(self.ctx, model=self.model(), image=g.ImageValue(rgb[None]), mask=g.MaskValue(alpha[None]), seed=3,
                                     fill_ratio=0.8, occupancy_threshold=0.5)["splat"]
        self.assertTrue(torch.equal(again.means, s.means), "a seed gives the same splat")

    def test_pictures_flito_cannot_take_are_refused(self):
        rgb, alpha, _ = picture()
        model = self.model()
        bad = [dict(image=g.ImageValue(rgb[None]), mask=g.MaskValue(alpha[None, :-1])),
               dict(image=g.ImageValue(rgb[None]), mask=g.MaskValue(alpha[None] * 0.5)),
               dict(image=g.ImageValue(torch.stack([rgb, rgb])), mask=g.MaskValue(alpha[None]))]
        for inputs in bad:
            with self.assertRaises(g.UserError):
                image_to_splat_flito(self.ctx, model=model, seed=1, fill_ratio=0.8, occupancy_threshold=0.5, **inputs)

    def test_the_mesh_node_needs_the_mesh_decoders(self):
        model = self.model()
        model.descriptor["mesh"] = False
        rgb, alpha, _ = picture()
        with self.assertRaises(g.UserError) as err:
            image_to_mesh_flito(self.ctx, model=model, image=g.ImageValue(rgb[None]), mask=g.MaskValue(alpha[None]), seed=1, fill_ratio=0.8,
                                occupancy_threshold=0.5)
        self.assertIn("mesh_decoder", str(err.exception))


if __name__ == "__main__":
    unittest.main()
