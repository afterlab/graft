"""Header rules of SD 1.x control files (`graft.model_rule`): ControlNets in the diffusers and original (LDM) layouts, full
T2I-Adapters, and SD 1.x IP-Adapters. The built-in rules list these as another family; the registry asks plugin rules for
files its own rules do not support, so these claim them. The cross-attention width of 768 tells SD 1.x from SDXL (2048)
and SD 2.x (1024, not loaded)."""

import graft as g


g.model_rule("controlnet", arch="sd15", subtype="sd15", prefixes=["", "control_model.", "controlnet."],
             description="SD 1.x ControlNet (diffusers layout, cross-attention width 768)",
             tensors=[{"name": "controlnet_cond_embedding.conv_in.weight"},
                      {"name": "down_blocks.0.attentions.0.transformer_blocks.0.attn2.to_k.weight", "shape": [320, 768]}])
g.model_rule("controlnet", arch="sd15", subtype="sd15", prefixes=["", "control_model.", "controlnet."],
             description="SD 1.x ControlNet (original layout, cross-attention width 768)",
             tensors=[{"name": "input_hint_block.0.weight"}, {"name": "zero_convs.0.0.weight"},
                      {"name": "input_blocks.1.1.transformer_blocks.0.attn2.to_k.weight", "shape": [320, 768]}])
g.model_rule("controlnet", arch="sd15", subtype="t2i_adapter", description="SD 1.x T2I-Adapter (original layout, full adapter)",
             tensors=[{"name": "conv_in.weight", "shape": [320, None, 3, 3]}, {"name": "body.0.block1.weight", "shape": [320, 320, 3, 3]},
                      {"name": "body.2.in_conv.weight", "shape": [640, 320, None, None]},
                      {"name": "body.7.block2.weight", "shape": [1280, 1280, None, None]}])
g.model_rule("controlnet", arch="sd15", subtype="t2i_adapter", description="SD 1.x T2I-Adapter (diffusers layout, full adapter)",
             tensors=[{"name": "adapter.conv_in.weight", "shape": [320, None, 3, 3]},
                      {"name": "adapter.body.1.in_conv.weight", "shape": [640, 320, 1, 1]},
                      {"name": "adapter.body.3.resnets.1.block2.weight", "shape": [1280, 1280, 1, 1]}])
g.model_rule("ipadapter", arch="sd15", subtype="sd15_plus", description="SD 1.x IP-Adapter plus (resampler, ViT-H hidden states)",
             tensors=[{"name": "image_proj.latents"}, {"name": "image_proj.proj_in.weight"},
                      {"name": "ip_adapter.1.to_k_ip.weight", "shape": [None, 768]}])
g.model_rule("ipadapter", arch="sd15", subtype="sd15_base", description="SD 1.x IP-Adapter (image embeds to tokens)",
             tensors=[{"name": "image_proj.proj.weight"}, {"name": "image_proj.norm.weight"},
                      {"name": "ip_adapter.1.to_k_ip.weight", "shape": [None, 768]}])
