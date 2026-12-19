"""Merge checkpoints refuses files of different prediction types, and the files it and Bake LoRAs write keep theirs.

Run in a worker environment: `python -m unittest discover -s python/graft-worker/tests`."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

PLUGINS = Path(__file__).parents[2] / "plugins"
sys.path[:0] = [str(PLUGINS / p / "src") for p in ("graft-core-nodes", "graft-utils")]

import graft as g
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from graft_core.loading.sdxl import detect_prediction
from graft_utils.merge import nodes

UNET = "model.diffusion_model."
BLOCK = UNET + "input_blocks.4.1.transformer_blocks.0.attn1.to_q.weight"
SDXL = {UNET + "input_blocks.0.0.weight": (4, 4, 3, 3), UNET + "label_emb.0.0.weight": (4, 2816), BLOCK: (8, 8)}
SD2 = {UNET + "input_blocks.0.0.weight": (4, 4, 3, 3), "cond_stage_model.model.ln_final.weight": (8,), BLOCK: (8, 8)}
FLOW = {"double_blocks.0.img_attn.qkv.weight": (8, 8)}


class Merge(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)  # Windows keeps a file open for reading in place
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.log: list[str] = []
        self.ctx = SimpleNamespace(
            log=SimpleNamespace(info=lambda m, *a: self.log.append(m % a if a else m)), check_cancelled=lambda: None,
            resolve_model=lambda ref: ref, sink=lambda: {"output_dir": str(self.folder), "model_roots": []},
            emit_file=lambda path, mime, meta=None: path)

    def checkpoint(self, name: str, shapes=SDXL, *, markers=(), metadata=None) -> Path:
        state = {k: torch.rand(s) for k, s in shapes.items()} | {m: torch.zeros(0) for m in markers}
        save_file(state, str(self.folder / name), metadata=metadata)
        return self.folder / name

    def merge(self, a: Path, b: Path, c: Path | None = None, mode: str = "weighted") -> Path:
        return nodes.merge_checkpoints(self.ctx, model_a=a, model_b=b, model_c=c, mode=mode, ratio=0.5, filename="m", store="keep", seed=0)["file"]

    def prediction(self, path: Path) -> str:
        with safe_open(str(path), framework="pt") as f:
            return detect_prediction(f.keys()).label

    def test_eps_and_v_are_refused(self):
        eps, v = self.checkpoint("plain.safetensors"), self.checkpoint("velocity.safetensors", markers=["v_pred", "ztsnr"])
        for a, b in ((eps, v), (v, eps)):
            with self.assertRaises(g.UserError) as got:
                self.merge(a, b)
            for part in ("plain.safetensors predicts noise (eps", "velocity.safetensors predicts velocity (v-pred", "v_pred"):
                self.assertIn(part, str(got.exception))
        with self.assertRaisesRegex(g.UserError, "velocity"):
            self.merge(eps, eps, v, mode="add_difference")
        self.assertFalse((self.folder / "merges").exists())

    def test_metadata_and_a_yaml_tell_the_type_too(self):
        eps = self.checkpoint("plain.safetensors")
        said = self.checkpoint("said.safetensors", metadata={"modelspec.prediction_type": "v"})
        beside = self.checkpoint("beside.safetensors")
        beside.with_suffix(".yaml").write_text('model:\n  params:\n    parameterization: "v"\n')
        for v in (said, beside):
            with self.assertRaisesRegex(g.UserError, "prediction type"):
                self.merge(eps, v)
        self.assertEqual(self.prediction(self.merge(said, beside)), "v")

    def test_one_type_merges_and_is_kept(self):
        for markers, label in (((), "eps"), (("v_pred",), "v"), (("v_pred", "ztsnr"), "v_ztsnr")):
            out = self.merge(self.checkpoint("a.safetensors", markers=markers), self.checkpoint("b.safetensors", markers=markers))
            self.assertEqual(self.prediction(out), label)

    def test_another_noise_schedule_is_said(self):
        self.merge(self.checkpoint("a.safetensors", markers=["v_pred"]), self.checkpoint("b.safetensors", markers=["v_pred", "ztsnr"]))
        self.assertIn("zero-terminal SNR", "\n".join(self.log))

    def test_an_unreadable_type_goes_on_with_a_log_line(self):
        for shapes in (SD2, FLOW):
            self.log.clear()
            self.merge(self.checkpoint("a.safetensors", shapes), self.checkpoint("b.safetensors", shapes))
            self.assertRegex("\n".join(self.log), "prediction type of a.safetensors.*cannot be read")

    def test_bake_keeps_the_type(self):
        lora = self.folder / "lora.safetensors"
        name = "lora_unet_input_blocks_4_1_transformer_blocks_0_attn1_to_q"
        save_file({f"{name}.lora_down.weight": torch.rand(2, 8), f"{name}.lora_up.weight": torch.rand(8, 2)}, str(lora))
        for kw, label in (({"markers": ["v_pred", "ztsnr"]}, "v_ztsnr"), ({"metadata": {"modelspec.prediction_type": "v"}}, "v"), ({}, "eps")):
            for store in ("keep", "fp16", "fp8"):
                out = nodes.bake_lora(self.ctx, model=self.checkpoint("base.safetensors", **kw), lora_1=lora, strength_1=1.0, lora_2=None, lora_3=None,
                                      strength_2=1.0, strength_3=1.0, filename="b", store=store, skip_unmapped=False, seed=0)["file"]
                self.assertEqual(self.prediction(out), label, (kw, store))


if __name__ == "__main__":
    unittest.main()
