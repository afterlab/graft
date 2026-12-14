"""Header rules of the FLUX 3 transformers (`graft.model_rule`): the per-mode modulation FLUX 3 alone has, with the klein
width and text width, BFL names as the release and its GGUF repacks store them (bare or under `model.diffusion_model.` /
`diffusion_model.`). The step-distilled file (a flow map) also has the target-time embedder `ref_time_in`; rules apply in
order, so the distilled rule comes first. The FLUX 3 VAE is the FLUX.2 one (the pack's FLUX.2 VAE rules).

The prompt upsampler ships as a llama.cpp GGUF of Qwen3.5-9B and its vision file as a GGUF mmproj; the built-in rules list
both as unsupported, so these rules give them the text-encoder kind (the upsampler loader's picker) with the subtypes
`qwen35_9b` and `qwen35_9b_mmproj`, wherever the files sit."""

import graft as g

_PREFIXES = ["model.diffusion_model.", "diffusion_model."]
_W, _TEXT = 3072, 20480
_COMMON = [{"name": "early_stream_modulations.image.lin.weight", "shape": [3 * _W, _W]},
           {"name": "content_mode_blocks.image_cond.0.q_proj.weight", "shape": [_W, _W]},
           {"name": "txt_in.weight", "shape": [_W, _TEXT]}]

g.model_rule("diffusion_model", arch="flux3.klein", prefixes=_PREFIXES, description="FLUX 3 Image Klein transformer (distilled flow map)",
             tensors=[*_COMMON, {"name": "ref_time_in.in_layer.weight", "shape": [_W, 256]}])
g.model_rule("diffusion_model", arch="flux3.base", prefixes=_PREFIXES, description="FLUX 3 Image Klein base transformer", tensors=_COMMON)

g.model_rule("text_encoder", subtype="qwen35_9b", description="Qwen3.5 9B LLM (GGUF, llama.cpp names), e.g. the FLUX 3 prompt upsampler",
             tensors=[{"name": "token_embd.weight", "shape": [248320, 4096]}, {"name": "blk.31.attn_norm.weight", "shape": [4096]},
                      {"name": "blk.0.ssm_a", "shape": [32]}])
g.model_rule("text_encoder", subtype="qwen35_9b_mmproj", description="Qwen3.5 9B vision file (GGUF mmproj)",
             tensors=[{"name": "v.patch_embd.weight", "shape": [1152, 3, 16, 16]}, {"name": "v.blk.26.ln1.weight", "shape": [1152]},
                      {"name": "mm.0.weight", "shape": [4608, 4608]}])
