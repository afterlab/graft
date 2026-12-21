"""The template "MiniMax H3 regenerate a clip at 1440p": it has to stay close to its 768p clip (#174). No model file."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

import graft as g
import torch

import graft_core.families.h3.family  # noqa: F401  (registers the family)
from graft_core.family.registry import find_family
from graft_core.latent.av.nodes import av_part_sampling
from graft_core.sampling.joint import parts_of
from graft_core.sampling.run import Request

TEMPLATE = Path(__file__).resolve().parents[4] / "assets/templates/h3-regenerate-2k.graft"


class RegenerateTemplate(unittest.TestCase):
    def setUp(self):
        self.nodes = json.loads(TEMPLATE.read_text(encoding="utf-8"))["nodes"]

    def source(self, node: str, name: str) -> tuple[str, dict]:
        key = self.nodes[node]["inputs"][name]["from"].split(":")[0]
        return key, self.nodes[key]

    def values(self, node: dict) -> dict:
        return {k: v["value"] for k, v in node["inputs"].items() if "value" in v}

    def test_the_frames_are_enlarged_not_the_latent(self):
        """An enlarged H3 latent decodes with double edges, which the refiner turns into strokes."""
        _, joined = self.source("n_refine", "latent")
        key = joined["inputs"]["video"]["from"].split(":")[0]
        self.assertTrue(self.nodes[key]["type"].endswith("/VAEEncodeVideo"), self.nodes[key]["type"])
        self.assertEqual([k for k, n in self.nodes.items() if n["type"].endswith("/LatentUpscale")], [])

    def test_the_refiner_runs_its_two_step_grid_and_keeps_the_sound(self):
        """The release's 2-step grid (0.7, 0.494, 0); a start near 0.9 repaints the clip."""
        model = g.ModelHandle(descriptor={}, key="h3", arch="h3")
        chain, key = [], "n_refine"
        while True:
            key, node = self.source(key, "model")
            if not node["type"].endswith("/AVPartSampling"):
                break
            chain.append(self.values(node))
        for values in reversed(chain):
            model = av_part_sampling(None, model=model, **values)["model"]
        refine = self.values(self.nodes["n_refine"])
        req = Request(seed=0, steps=refine["steps"], cfg=1.0, sampler=refine["sampler"], scheduler=refine["scheduler"], denoise=refine["denoise"])
        video, audio = torch.zeros(1, 24, 7, 4, 4), torch.zeros(1, 64, 40)
        latent = g.LatentValue(samples=video, arch="h3", parts={"video": video, "audio": audio})
        parts = parts_of(find_family("h3"), model, latent, req)
        self.assertTrue(parts["audio"].kept)
        for got, want in zip(parts["video"].sigmas.tolist(), (0.7, 0.494, 0.0), strict=True):
            self.assertAlmostEqual(got, want, delta=0.01)


if __name__ == "__main__":
    unittest.main()
