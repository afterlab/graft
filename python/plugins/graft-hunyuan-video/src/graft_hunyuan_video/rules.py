"""Header rules of the HunyuanVideo 1.5 files (`graft.model_rule`): which tensors identify them in the model registry's scan.

Transformers: the condition-type embedding (3 x width) with the byT5 projection and the 65-channel patch embedding, bare
or under `model.diffusion_model.` / `diffusion_model.` (the Comfy-Org split files; 480p and 720p, T2V and I2V share the
layout); the super-resolution transformers have the same tensors with a 98-channel patch embedding. Latent upsamplers:
the 720p one (`in_conv` + residual conv stacks) and the 1080p one (`conv_in` + VAE-style levels). VAE: the 32-channel causal VAE in the release's names (channel RMS norms with `gamma`, `mid.attn_1`).
LoRAs: the network's own block names at its width, 2048 (FLUX.1 has the same names at 3072).
"""

import graft as g

from graft_hunyuan_video.config import ARCH

_DIT_PREFIXES = ["model.diffusion_model.", "diffusion_model."]
g.model_rule("diffusion_model", arch=ARCH, prefixes=_DIT_PREFIXES, description="HunyuanVideo 1.5 transformer",
             tensors=[{"name": "cond_type_embedding.weight", "shape": [3, None]}, {"name": "byt5_in.fc1.weight", "shape": [None, None]},
                      {"name": "img_in.proj.weight", "shape": [None, 65, 1, 1, 1]}])
g.model_rule("diffusion_model", arch=ARCH, prefixes=_DIT_PREFIXES, description="HunyuanVideo 1.5 super-resolution transformer",
             tensors=[{"name": "cond_type_embedding.weight", "shape": [3, None]}, {"name": "byt5_in.fc1.weight", "shape": [None, None]},
                      {"name": "img_in.proj.weight", "shape": [None, 98, 1, 1, 1]}])
g.model_rule("latent_upscaler", arch=ARCH, description="HunyuanVideo 1.5 720p latent upsampler",
             tensors=[{"name": "in_conv.conv.weight", "shape": [None, 32, 3, 3, 3]}, {"name": "out_conv.conv.weight", "shape": [32, None, 3, 3, 3]},
                      {"name": "blocks.0.block.0.conv.weight", "shape": [None, None, 3, 3, 3]}])
g.model_rule("latent_upscaler", arch=ARCH, description="HunyuanVideo 1.5 1080p latent upsampler",
             tensors=[{"name": "conv_in.conv.weight", "shape": [None, 32, 3, 3, 3]}, {"name": "conv_out.conv.weight", "shape": [32, None, 3, 3, 3]},
                      {"name": "up.0.block.0.conv1.conv.weight", "shape": [None, None, 3, 3, 3]}, {"name": "norm_out.gamma", "shape": [None, 1, 1, 1]}])
g.model_rule("vae", arch=ARCH, capabilities=["encoder"], prefixes=["vae.", "first_stage_model."], description="HunyuanVideo 1.5 VAE",
             tensors=[{"name": "decoder.conv_in.conv.weight", "shape": [None, 32, 3, 3, 3]},
                      {"name": "decoder.mid.attn_1.norm.gamma", "shape": [None, 1, 1, 1]},
                      {"name": "encoder.conv_out.conv.weight", "shape": [64, None, 3, 3, 3]}])
g.model_rule("vae", arch=ARCH, prefixes=["vae.", "first_stage_model."], description="HunyuanVideo 1.5 VAE, decoder only",
             tensors=[{"name": "decoder.conv_in.conv.weight", "shape": [None, 32, 3, 3, 3]},
                      {"name": "decoder.mid.attn_1.norm.gamma", "shape": [None, 1, 1, 1]}])
for _suffix in ("lora_A", "lora_down"):
    g.model_rule("lora", arch=ARCH, prefixes=["diffusion_model.", "transformer.", "base_model.model."], description="HunyuanVideo 1.5 LoRA",
                 tensors=[{"name": f"double_blocks.0.img_attn.qkv.{_suffix}.weight", "shape": [None, 2048]}])
