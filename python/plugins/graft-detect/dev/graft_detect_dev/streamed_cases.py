"""The detection networks on small random weights, for `graft_core_dev.streamed`: each runs as its node runs it."""

from __future__ import annotations

from typing import Any
from unittest import mock

import torch
from graft_core_dev.streamed import network

from graft_detect import birefnet_model, sam3_model, sam_model, yolo

CARD = torch.device("cuda")


def _picture() -> torch.Tensor:
    return torch.rand(64, 64, 3, generator=torch.Generator().manual_seed(1))


def _birefnet() -> torch.nn.Module:
    return birefnet_model.BiRefNet(birefnet_model.Config(embed=8, depths=(2, 2, 2, 2), heads=(1, 1, 2, 2), window=7)).eval()


def _yolo() -> torch.nn.Module:
    from ultralytics.nn.tasks import SegmentationModel

    net = SegmentationModel("yolov8n-seg.yaml", ch=3, nc=2, verbose=False)
    net.names = {0: "face", 1: "hand"}
    return yolo.checkpoint_network({"model": net})


def _detect(net: Any) -> list[torch.Tensor]:
    found = yolo.detect(net, _picture(), threshold=0.0, max_det=3, device=CARD)
    return [found.boxes, found.scores, found.classes, found.masks]


def _sam() -> torch.nn.Module:
    from segment_anything.build_sam import _build_sam

    return _build_sam(encoder_embed_dim=128, encoder_depth=2, encoder_num_heads=2, encoder_global_attn_indexes=[1]).eval()


def _sam3() -> torch.nn.Module:
    from transformers import Sam3Config, Sam3Model

    part = {"hidden_size": 32, "num_attention_heads": 2, "intermediate_size": 64, "num_layers": 2}
    return Sam3Model(Sam3Config(
        vision_config={"backbone_config": {"model_type": "sam3_vit_model", "hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 2,
                                           "num_attention_heads": 2, "image_size": 112, "pretrain_image_size": 112, "window_size": 4, "global_attn_indexes": [1]},
                       "fpn_hidden_size": 32, "backbone_feature_sizes": [[32, 32], [16, 16], [8, 8]]},
        text_config={"hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 2, "num_attention_heads": 2, "projection_dim": 32},
        geometry_encoder_config=part, detr_encoder_config=part, detr_decoder_config={**part, "num_queries": 4},
        mask_decoder_config={"hidden_size": 32, "num_attention_heads": 2})).eval()


def _segment(net: Any) -> list[torch.Tensor]:
    tokens = {"input_ids": torch.arange(32)[None], "attention_mask": torch.ones(1, 32, dtype=torch.long)}
    model, prompt = sam3_model.Sam3(net, lambda *_a, **_k: tokens), sam3_model.Prompt(text="a hand", boxes=torch.tensor([[4.0, 4.0, 40.0, 40.0]]))
    with mock.patch.object(sam3_model, "SIDE", 112):
        found = model.detect(_picture(), prompt, model.encode_text(prompt, CARD), threshold=-1.0, max_instances=2, device=CARD)
    return [found.boxes, found.scores, found.instance_masks()]


CASES = {
    "sam3": network(_sam3, _segment),
    "birefnet": network(_birefnet, lambda m: birefnet_model.predict(m, _picture(), 64, CARD, torch.float32)),
    "yolo": network(_yolo, _detect),
    "sam": network(_sam, lambda m: sam_model.refine(m, _picture(), torch.tensor([[4.0, 4.0, 40.0, 40.0]]), 0.0),
                   small=1 << 16),  # segment-anything reads its point embeddings (1 KiB each) without calling them
}
