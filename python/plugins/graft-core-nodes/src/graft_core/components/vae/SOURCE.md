# Provenance of the VAE code

| File | Upstream | Licence |
|---|---|---|
| `wan.py` | diffusers `models/autoencoders/autoencoder_kl_wan.py`, `autoencoder_kl_qwenimage.py`, `autoencoder_kl_qwenimage21.py` (release 0.43.0), Wan-Video/Wan2.1 `wan/modules/vae.py` and Wan-Video/Wan2.2 `wan/modules/vae2_2.py` (original key layouts); Wan 2.2 latent statistics from Wan-AI/Wan2.2-TI2V-5B-Diffusers `vae/config.json` | Apache-2.0 (`graft_core/configs/LICENSE-Apache-2.0.txt`) |

`wan.py` is a rewrite in the original single-file key layout (`encoder.downsamples.N.residual.M`, top-level `conv1` /
`conv2`), with the architecture read from the tensor shapes, one causal-cache helper instead of per-module index
lists, and a single-frame path for the causal convolutions. The latent statistics (`NORMS`) are the `latents_mean` /
`latents_std` of the diffusers configs. No weights are vendored.

`graft_core/video/tiling.py` (chunk iterator, spatial tiles with linear blend ramps, tile planning, pinned-staging output) is
original code; the spatial tiling scheme (each tile a full causal run over the clip, blended where tiles overlap) follows
diffusers' `AutoencoderKLWan.tiled_decode` in idea.
