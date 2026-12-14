"""SD 1.5 (and SD 1.x checkpoints): single-file LDM checkpoints, CLIP-L text encoder, eps or v prediction.

The network is diffusers' UNet2DConditionModel; files, text encoding, LoRA keys and the sampling adapter live here, the
sampler, latent and VAE nodes are the shared ones (docs/contracts/families.md).
"""
