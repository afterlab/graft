"""Header rule of SAM 3 / 3.1 files (`graft.model_rule`): the transformers `Sam3Model` layout, with or without the video tracker's keys."""

import graft as g

g.model_rule("sam", arch="sam3", description="SAM 3 (text, exemplar and visual prompts)", tensors=[
    {"name": "vision_encoder.backbone.embeddings.patch_embeddings.projection.weight", "shape": [1024, 3, 14, 14]},
    {"name": "detr_decoder.query_embed.weight", "shape": [200, 256]},
    {"name": "text_projection.weight", "shape": [256, 1024]},
])
