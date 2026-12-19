"""Detection values and loaders without weights: the instances of an image, their order and masks, how they cross processes, and the
refusal of a file that is not BiRefNet.

Run in a worker environment: `python -m unittest discover -s python/plugins/graft-detect/tests`."""

from __future__ import annotations

import unittest

import graft as g
import torch

from graft_detect import birefnet_model
from graft_detect.detections import Detections


def found(masks: bool = False) -> Detections:
    boxes = torch.tensor([[10.0, 0.0, 14.0, 4.0], [0.0, 0.0, 8.0, 8.0], [20.0, 2.0, 22.0, 4.0]])
    m = torch.zeros(3, 12, 24, dtype=torch.uint8) if masks else None
    if m is not None:
        m[0, 0:2, 10:12] = 1
    return Detections(boxes, torch.tensor([0.5, 0.9, 0.7]), torch.tensor([0, 1, 0]), ["face", "hand", "face"], m, 24, 12)


class Instances(unittest.TestCase):
    def test_every_array_must_have_one_row_per_instance(self):
        with self.assertRaisesRegex(ValueError, "same length"):
            Detections(torch.zeros(2, 4), torch.zeros(3), torch.zeros(2), ["a", "b"], None, 8, 8)
        with self.assertRaisesRegex(ValueError, "same length"):
            Detections(torch.zeros(1, 4), torch.zeros(1), torch.zeros(1), ["a"], torch.zeros(2, 8, 8), 8, 8)

    def test_the_order_is_by_position_area_or_confidence(self):
        d = found()
        self.assertEqual(d.ordered("left_to_right"), [1, 0, 2])
        self.assertEqual(d.ordered("area"), [1, 0, 2])
        self.assertEqual(d.ordered("confidence"), [1, 2, 0])
        with self.assertRaisesRegex(g.UserError, "order must be one of"):
            d.ordered("size")

    def test_a_box_stands_in_for_a_missing_mask_and_the_union_covers_all_instances(self):
        d = found()
        masks = d.instance_masks()
        self.assertEqual(tuple(masks.shape), (3, 12, 24))
        self.assertEqual(float(masks[1].sum()), 64.0)
        union = d.union_mask()
        self.assertEqual(tuple(union.shape), (1, 12, 24))
        self.assertEqual(float(union.sum()), 16.0 + 64.0 + 4.0)
        self.assertEqual(float(Detections(torch.zeros(0, 4), torch.zeros(0), torch.zeros(0), [], None, 24, 12).union_mask().sum()), 0.0)

    def test_a_real_mask_is_used_as_it_is(self):
        d = found(masks=True)
        self.assertEqual(float(d.instance_masks()[0].sum()), 4.0)
        self.assertEqual(float(d.with_masks(torch.ones(3, 12, 24)).union_mask().sum()), 12 * 24)

    def test_choosing_instances_keeps_their_rows_together(self):
        part = found(masks=True).select([2, 0])
        self.assertEqual((len(part), part.names, part.masks.shape[0]), (2, ["face", "face"], 2))
        self.assertAlmostEqual(float(part.scores[0]), 0.7, places=6)

    def test_the_value_crosses_processes_as_tensors_and_json(self):
        for d in (found(), found(masks=True)):
            tensors, meta = d.to_bundle()
            back = Detections.from_bundle(tensors, meta)
            self.assertEqual((back.names, back.width, back.height, len(back)), (d.names, 24, 12, 3))
            self.assertTrue(torch.equal(back.boxes, d.boxes))
            self.assertEqual("masks" in tensors, d.masks is not None)


class BiRefNet(unittest.TestCase):
    def test_a_file_without_the_swin_encoder_and_decoder_is_not_a_birefnet(self):
        with self.assertRaisesRegex(g.ModelLoadError, "not a BiRefNet file"):
            birefnet_model.config_from({"conv.weight": torch.zeros(1)}, "model.safetensors")


if __name__ == "__main__":
    unittest.main()
