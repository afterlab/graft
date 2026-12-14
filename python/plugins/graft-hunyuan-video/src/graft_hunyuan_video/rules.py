"""Header rules of the HunyuanVideo 1.5 files (`graft.model_rule`): which tensors identify them in the model registry's scan.

Transformers: the condition-type embedding (3 x width) with the byT5 projection and the 65-channel patch embedding, bare
or under `model.diffusion_model.` / `diffusion_model.` (the Comfy-Org split files; 480p and 720p, T2V and I2V share the
layout). VAE: the 32-channel causal VAE in the release's names (channel RMS norms with `gamma`, `mid.attn_1`).
"""

import graft as g

from graft_hunyuan_video.config import ARCH

_DIT_PREFIXES = ["model.diffusion_model.", "diffusion_model."]
g.model_rule("diffusion_model", arch=ARCH, prefixes=_DIT_PREFIXES, description="HunyuanVideo 1.5 transformer",
             tensors=[{"name": "cond_type_embedding.weight", "shape": [3, None]}, {"name": "byt5_in.fc1.weight", "shape": [None, None]},
                      {"name": "img_in.proj.weight", "shape": [None, 65, 1, 1, 1]}])
g.model_rule("vae", arch=ARCH, capabilities=["encoder"], prefixes=["vae.", "first_stage_model."], description="HunyuanVideo 1.5 VAE",
             tensors=[{"name": "decoder.conv_in.conv.weight", "shape": [None, 32, 3, 3, 3]},
                      {"name": "decoder.mid.attn_1.norm.gamma", "shape": [None, 1, 1, 1]},
                      {"name": "encoder.conv_out.conv.weight", "shape": [64, None, 3, 3, 3]}])
g.model_rule("vae", arch=ARCH, prefixes=["vae.", "first_stage_model."], description="HunyuanVideo 1.5 VAE, decoder only",
             tensors=[{"name": "decoder.conv_in.conv.weight", "shape": [None, 32, 3, 3, 3]},
                      {"name": "decoder.mid.attn_1.norm.gamma", "shape": [None, 1, 1, 1]}])
