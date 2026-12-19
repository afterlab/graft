"""MMAudio without weights: what the pack declares, the flow transformer on tiny random weights, the Euler sampler around it,
the frame preparation and the errors a user can cause. No GPU, no model file.

Run in a worker environment: `python -m unittest discover -s python/plugins/graft-mmaudio/tests`."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import graft as g
import torch

from graft_mmaudio import load, nodes, pipeline as pl
from graft_mmaudio.net.networks import MMAudio
from graft_mmaudio.net.sequence_config import CONFIG_16K, CONFIG_44K, SequenceConfig

LATENT, CLIP, SYNC, TEXT = 20, 8, 8, 8  # 20 channels: what the loader reads as a 16 kHz model


def tiny_net(latent_seq=10, clip_seq=4, sync_seq=16, text_seq=5) -> MMAudio:
    """One joint block and one fused block. The released layers start at zero (the flow would be zero) and the normalisation
    statistics come from the checkpoint, so every weight but those is drawn."""
    net = MMAudio(latent_dim=LATENT, clip_dim=CLIP, sync_dim=SYNC, text_dim=TEXT, hidden_dim=16, depth=2, fused_depth=1, num_heads=2,
                  latent_seq_len=latent_seq, clip_seq_len=clip_seq, sync_seq_len=sync_seq, text_seq_len=text_seq,
                  latent_mean=torch.zeros(LATENT), latent_std=torch.ones(LATENT))
    gen = torch.Generator().manual_seed(0)
    for name, p in net.named_parameters():
        if name not in ("latent_mean", "latent_std"):
            p.data = torch.randn(p.shape, generator=gen) * 0.2
    return net.eval()


def conditions(net: MMAudio, batch: int = 1):
    gen = torch.Generator().manual_seed(1)
    rand = lambda *shape: torch.randn(*shape, generator=gen)
    cond = net.preprocess_conditions(rand(batch, 4, CLIP), rand(batch, 16, SYNC), rand(batch, 5, TEXT))
    return cond, net.get_empty_conditions(batch)


class Declaration(unittest.TestCase):
    def spec(self) -> dict:
        [spec] = [d.spec for d in g.declarations() if d.spec["id"] == "MMAudio"]
        return spec

    def test_the_node_is_declared_with_its_ports(self):
        spec = self.spec()
        self.assertEqual([p["name"] for p in spec["inputs"]][:3], ["video", "model", "prompt"])
        self.assertEqual({p["name"] for p in spec["inputs"]} >= {"steps", "cfg", "seed", "duration", "precision"}, True)
        self.assertEqual([(p["name"], p["ty"]) for p in spec["outputs"]], [("video", "Video"), ("audio", "Audio")])
        self.assertEqual(spec["resources"]["device"], "gpu")
        self.assertEqual(spec["resources"]["models"], ["model"])

    def test_both_models_have_a_header_rule(self):
        rules = {r["arch"]: r for r in (v for table, v in g.decl._PLUGIN_DECLS["model_rules"] if table == nodes.__name__)}
        self.assertEqual(set(rules), {"mmaudio_16k", "mmaudio_44k"})
        for arch, channels in (("mmaudio_16k", 20), ("mmaudio_44k", 40)):
            mean = next(t for t in rules[arch]["tensors"] if t["name"] == "latent_mean")
            self.assertEqual(mean["shape"], [1, 1, channels])

    def test_the_sequence_lengths_are_the_ones_the_models_were_trained_on(self):
        self.assertEqual((CONFIG_16K.latent_seq_len, CONFIG_16K.clip_seq_len, CONFIG_16K.sync_seq_len), (250, 64, 192))
        self.assertEqual((CONFIG_44K.latent_seq_len, CONFIG_44K.clip_seq_len, CONFIG_44K.sync_seq_len), (345, 64, 192))


class FlowTransformer(unittest.TestCase):
    def test_a_forward_gives_one_flow_per_latent_step(self):
        net = tiny_net()
        cond, empty = conditions(net)
        with torch.no_grad():
            flow = net.ode_wrapper(torch.tensor(0.5), torch.randn(1, 10, LATENT), cond, empty, 4.5)
        self.assertEqual(tuple(flow.shape), (1, 10, LATENT))
        self.assertTrue(bool(torch.isfinite(flow).all()))

    def test_guidance_below_one_is_the_conditioned_flow_alone(self):
        net = tiny_net()
        cond, empty = conditions(net)
        x = torch.randn(1, 10, LATENT)
        with torch.no_grad():
            plain = net.ode_wrapper(torch.tensor(0.3), x, cond, empty, 0.0)
            guided = net.ode_wrapper(torch.tensor(0.3), x, cond, empty, 3.0)
            direct = net.predict_flow(x, torch.full((1,), 0.3), cond)
        self.assertTrue(torch.allclose(plain, direct, atol=1e-6))
        self.assertGreater(float((guided - plain).abs().max()), 1e-4)

    def test_features_of_the_wrong_length_are_refused(self):
        net = tiny_net()
        with self.assertRaises(AssertionError):
            net.preprocess_conditions(torch.randn(1, 3, CLIP), torch.randn(1, 16, SYNC), torch.randn(1, 5, TEXT))

    def test_the_sequence_lengths_can_change_after_building(self):
        net = tiny_net()
        net.update_seq_lengths(6, 2, 8)
        cond = net.preprocess_conditions(torch.randn(1, 2, CLIP), torch.randn(1, 8, SYNC), torch.randn(1, 5, TEXT))
        with torch.no_grad():
            flow = net.predict_flow(torch.randn(1, 6, LATENT), torch.zeros(1), cond)
        self.assertEqual(tuple(flow.shape), (1, 6, LATENT))

    def test_the_variant_is_read_back_from_the_tensor_shapes(self):
        net = tiny_net()
        variant = load.detect({k: tuple(v.shape) for k, v in net.state_dict().items()})
        self.assertEqual((variant.mode, variant.latent_dim, variant.hidden_dim, variant.depth, variant.fused_depth),
                         ("16k", LATENT, 16, 2, 1))
        self.assertEqual((variant.clip_dim, variant.sync_dim, variant.text_dim), (CLIP, SYNC, TEXT))


class Sampler(unittest.TestCase):
    def run_sampler(self, **kw):
        net = tiny_net()
        cond, empty = conditions(net)
        args = dict(seed=3, steps=3, cfg=4.5, dtype=torch.float32, device=torch.device("cpu"))
        return pl.sample(net, cond, empty, **{**args, **kw})

    def test_a_seed_gives_the_same_latent_and_another_seed_a_different_one(self):
        a, b, c = self.run_sampler(), self.run_sampler(), self.run_sampler(seed=4)
        self.assertEqual(tuple(a.shape), (1, 10, LATENT))
        self.assertTrue(torch.equal(a, b))
        self.assertFalse(torch.equal(a, c))

    def test_progress_is_reported_per_step_and_a_cancel_stops_the_run(self):
        seen = []
        self.run_sampler(progress=lambda i, n: seen.append((i, n)))
        self.assertEqual(seen, [(1, 3), (2, 3), (3, 3)])

        def cancel():
            raise g.Cancelled()

        with self.assertRaises(g.Cancelled):
            self.run_sampler(cancel=cancel)


class Frames(unittest.TestCase):
    def test_frames_are_picked_at_or_after_their_time_and_the_last_one_repeats(self):
        self.assertEqual(pl.pick_indices(4, 4.0, 2.0, 3), [0, 2, 3])
        self.assertEqual(pl.pick_indices(1, 25.0, 8.0, 5), [0] * 5)

    def test_the_sync_frames_are_resized_by_their_short_side_and_centre_cropped(self):
        self.assertEqual(pl.sync_size(352, 640), (224, 407))
        self.assertEqual(pl.sync_size(640, 352), (407, 224))
        self.assertEqual(pl.sync_crop(224, 407), (0, 92))

    def test_the_inputs_have_the_shapes_the_encoders_take(self):
        seq = SequenceConfig(duration=1.0, sampling_rate=16000, spectrogram_frame_rate=256)
        frames = torch.rand(8, 32, 48, 3)
        self.assertEqual(tuple(pl.clip_input(frames, 8.0, seq).shape), (8, 3, pl.CLIP_SIZE, pl.CLIP_SIZE))
        sync = pl.sync_input(frames, 8.0, seq)
        self.assertEqual(tuple(sync.shape), (25, 3, pl.SYNC_SIZE, pl.SYNC_SIZE))
        self.assertTrue(float(sync.min()) >= -1.0 and float(sync.max()) <= 1.0)


def video(frames, fps=8.0):
    return g.VideoValue(frames=frames, fps=fps, fps_num=int(fps), fps_den=1)


def call(**kw):
    args = dict(video=video(torch.rand(16, 8, 8, 3)), model=SimpleNamespace(path="unused", sha256="", name="m"), prompt="", negative_prompt="",
                duration=0.0, steps=1, cfg=4.5, seed=0, precision="fp32")
    return nodes.mmaudio(SimpleNamespace(device=None), **{**args, **kw})


class Errors(unittest.TestCase):
    def test_a_clip_that_is_not_in_memory_is_refused(self):
        with self.assertRaisesRegex(g.UserError, "not loaded into memory"):
            call(video=video(None))

    def test_frames_must_be_frames_height_width_colour(self):
        with self.assertRaisesRegex(g.UserError, "must be"):
            call(video=video(torch.rand(16, 8, 8)))

    def test_a_duration_longer_than_the_clip_is_refused(self):
        with self.assertRaisesRegex(g.UserError, "longer than the clip"):
            call(duration=5.0)

    def test_a_clip_under_a_second_is_refused(self):
        with self.assertRaisesRegex(g.UserError, "at least"):
            call(video=video(torch.rand(4, 8, 8, 3)))

    def test_a_file_that_is_not_an_mmaudio_transformer_is_named(self):
        with self.assertRaisesRegex(g.UserError, "not an MMAudio flow transformer"):
            load.detect({"latent_mean": (1, 1, 20)})
        with self.assertRaises(g.Unsupported):
            load.detect({k: (1, 1, 7) if k == "latent_mean" else (4, 4) for k in
                         ("latent_mean", "audio_input_proj.0.weight", "t_embed.mlp.0.weight", "sync_pos_emb", "empty_clip_feat", "empty_string_feat")})

    def test_missing_companion_files_are_all_listed(self):
        with tempfile.TemporaryDirectory() as folder:
            net = Path(folder) / "net.safetensors"
            net.touch()
            with self.assertRaises(g.UserError) as caught:
                load.find_companions(net, "16k")
        for kind in ("vae", "vocoder", "synchformer", "clip"):
            self.assertIn(kind, str(caught.exception))

    def test_a_file_that_is_not_weights_is_a_user_error(self):
        with tempfile.TemporaryDirectory() as folder:
            bad = Path(folder) / "net.pth"
            bad.write_bytes(b"not a checkpoint")
            with self.assertRaisesRegex(g.UserError, "could not be read"):
                load.read_state(bad)


if __name__ == "__main__":
    unittest.main()
