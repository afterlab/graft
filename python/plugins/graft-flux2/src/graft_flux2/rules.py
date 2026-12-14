"""Header rules of the FLUX.2 VAE files (`graft.model_rule`): which tensors identify them in the model registry's scan.

Both key layouts of the 32-channel autoencoder with BatchNorm statistics are recognised: the original names (the
encoder's quant conv under `encoder.`) and the diffusers names (a top-level `quant_conv`). A file with the statistics and
decoder but no quant conv is a decoder-only VAE: it decodes but cannot encode. The loader is
`graft_core.components.vae.flux2`.
"""

import graft as g

_STATS = {"name": "bn.running_mean", "shape": [128]}
_DECODER = {"name": "decoder.conv_in.weight", "shape": [None, 32, 3, 3]}
_PREFIXES = ["vae.", "first_stage_model."]

g.model_rule("vae", arch="flux2", capabilities=["encoder"], prefixes=_PREFIXES, description="FLUX.2 VAE (32 channels, batch-norm statistics)",
             tensors=[_STATS, _DECODER, {"name": "encoder.quant_conv.weight", "shape": [64, 64, 1, 1]}])
g.model_rule("vae", arch="flux2", capabilities=["encoder"], prefixes=_PREFIXES, description="FLUX.2 VAE (32 channels, batch-norm statistics)",
             tensors=[_STATS, _DECODER, {"name": "quant_conv.weight", "shape": [64, 64, 1, 1]}])
g.model_rule("vae", arch="flux2", prefixes=_PREFIXES, description="FLUX.2 VAE, decoder only (32 channels, batch-norm statistics)",
             tensors=[_STATS, _DECODER])
