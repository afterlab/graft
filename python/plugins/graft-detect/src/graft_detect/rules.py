"""Header rules of SAM 3 / 3.1 files and BiRefNet files (`graft.model_rule`): the transformers `Sam3Model` layout, with or without the video tracker's keys; BiRefNet's Swin encoder with the reference decoder."""

import graft as g

g.model_rule("sam", arch="sam3", description="SAM 3 (text, exemplar and visual prompts)", tensors=[
    {"name": "vision_encoder.backbone.embeddings.patch_embeddings.projection.weight", "shape": [1024, 3, 14, 14]},
    {"name": "detr_decoder.query_embed.weight", "shape": [200, 256]},
    {"name": "text_projection.weight", "shape": [256, 1024]},
])

g.model_rule("matting", arch="birefnet", description="BiRefNet background removal and matting (Swin encoder, deformable decoder)", tensors=[
    {"name": "bb.patch_embed.proj.weight", "shape": [None, 3, 4, 4]},
    {"name": "decoder.ipt_blk5.conv1.weight", "shape": [64, None, 3, 3]},
    {"name": "squeeze_module.0.conv_in.weight", "shape": [64, None, 3, 3]},
])
