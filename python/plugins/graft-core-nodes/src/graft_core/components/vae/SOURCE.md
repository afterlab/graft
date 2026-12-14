# Provenance of the VAE code

| File | Upstream | Licence |
|---|---|---|
| `wan.py` | diffusers `models/autoencoders/autoencoder_kl_wan.py`, `autoencoder_kl_qwenimage.py`, `autoencoder_kl_qwenimage21.py` (release 0.43.0), and Wan-Video/Wan2.1 `wan/modules/vae.py` (original key layout) | Apache-2.0 (`graft_core/configs/LICENSE-Apache-2.0.txt`) |

`wan.py` is a rewrite in the original single-file key layout (`encoder.downsamples.N.residual.M`, top-level `conv1` /
`conv2`), with the architecture read from the tensor shapes, one causal-cache helper instead of per-module index
lists, and a single-frame path for the causal convolutions. The latent statistics (`NORMS`) are the `latents_mean` /
`latents_std` defaults of the diffusers configs. No weights are vendored.
