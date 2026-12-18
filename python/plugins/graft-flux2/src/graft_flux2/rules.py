"""Header rules of the FLUX.2 files (`graft.model_rule`): which tensors identify them in the model registry's scan.

Transformers: the shared double-stream modulation (FLUX.1 has none) with the width and text width of each size (klein 4B, 9B and dev), BFL
names as ComfyUI and the GGUF repacks store them, bare or under `model.diffusion_model.` / `diffusion_model.`. Distilled
and base files of one size have the same tensors, so they share an arch (the loader's log and the template say which
step count and CFG each takes).

VAEs: both key layouts of the 32-channel autoencoder with BatchNorm statistics are recognised: the original names (the
encoder's quant conv under `encoder.`) and the diffusers names (a top-level `quant_conv`). A file with the statistics and
decoder but no quant conv is a decoder-only VAE: it decodes but cannot encode. A narrower decoder is the small-decoder
release (subtype `small_decoder`): automatic slots take it only when the full one is missing. The loader is
`graft_core.components.vae.flux2`.
"""

import graft as g

_STATS = {"name": "bn.running_mean", "shape": [128]}
_DECODER = {"name": "decoder.conv_in.weight", "shape": [512, 32, 3, 3]}
_SMALL = {"name": "decoder.conv_in.weight", "shape": [None, 32, 3, 3]}
_PREFIXES = ["vae.", "first_stage_model."]

g.model_rule("vae", arch="flux2", capabilities=["encoder"], prefixes=_PREFIXES, description="FLUX.2 VAE (32 channels, batch-norm statistics)",
             tensors=[_STATS, _DECODER, {"name": "encoder.quant_conv.weight", "shape": [64, 64, 1, 1]}])
g.model_rule("vae", arch="flux2", capabilities=["encoder"], prefixes=_PREFIXES, description="FLUX.2 VAE (32 channels, batch-norm statistics)",
             tensors=[_STATS, _DECODER, {"name": "quant_conv.weight", "shape": [64, 64, 1, 1]}])
g.model_rule("vae", arch="flux2", subtype="small_decoder", capabilities=["encoder"], prefixes=_PREFIXES,
             description="FLUX.2 VAE with the small decoder (32 channels, batch-norm statistics)",
             tensors=[_STATS, _SMALL, {"name": "encoder.quant_conv.weight", "shape": [64, 64, 1, 1]}])
g.model_rule("vae", arch="flux2", subtype="small_decoder", capabilities=["encoder"], prefixes=_PREFIXES,
             description="FLUX.2 VAE with the small decoder (32 channels, batch-norm statistics)",
             tensors=[_STATS, _SMALL, {"name": "quant_conv.weight", "shape": [64, 64, 1, 1]}])
g.model_rule("vae", arch="flux2", prefixes=_PREFIXES, description="FLUX.2 VAE, decoder only (32 channels, batch-norm statistics)",
             tensors=[_STATS, _SMALL])

_DIT_PREFIXES = ["model.diffusion_model.", "diffusion_model."]
for _arch, _title, _width, _text in (("flux2.klein4b", "FLUX.2 klein 4B transformer", 3072, 7680),
                                     ("flux2.klein9b", "FLUX.2 klein 9B transformer", 4096, 12288),
                                     ("flux2.dev", "FLUX.2 dev transformer", 6144, 15360)):
    g.model_rule("diffusion_model", arch=_arch, prefixes=_DIT_PREFIXES, description=_title,
                 tensors=[{"name": "double_stream_modulation_img.lin.weight", "shape": [6 * _width, _width]},
                          {"name": "txt_in.weight", "shape": [_width, _text]}])
