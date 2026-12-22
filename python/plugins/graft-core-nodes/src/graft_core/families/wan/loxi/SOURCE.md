# Sources of Loxi-Edit

| What | From | Licence |
|---|---|---|
| Network (`network.py`): the self-attention that writes and reads the key/value cache (normalised, unrotated keys in the compute dtype, rotated again with the whole window's angles each call), the rotary tables of the video (time positions 0 to 5), the driving latent (plus visual id 1) and the reference picture (time 0 plus visual id 2), the angles of the first and of later chunks | Soul-AILab/Loxi-Edit @ 94e91ee5edc5d67ac985325dc48250caa17b8c24 `wan/modules/model_loxiedit.py`, `eval_loxi_edit.py` | Apache-2.0 |
| Cache (`cache.py`): the slots of the reference, the history and the newest chunk, the window that moves from start 6 on, the copy from steps 1 and 3 into the step before | `model_loxiedit.py` (`WanSelfAttention.forward`), `eval_loxi_edit.py` | Apache-2.0 |
| Loop (`stream.py`): chunk 0 of two latent frames then one, the timesteps 1000, 937.5, 833.3333 and 625, the expert switch at 834, the x0 re-noising update, the driving latents (frame 0, then four frames each) encoded and the result decoded per chunk with the VAE's causal caches, `center_rescale_crop_keep_ratio` (crop for the driving frames, white padding for the picture, PIL bicubic), the seed 43 | `eval_loxi_edit.py` | Apache-2.0 |
| Context (`loaders.py`): `replace.npz`'s `context`, read with `allow_pickle=False` | the release's `replace.npz` | Apache-2.0 |

The Wan DiT itself is Graft's port (`families/wan/network.py`); the Wan 2.1 VAE is Graft's (`components/vae/wan.py`, the file
`wan_2.1_vae.safetensors`), so the release's `Wan2.1_VAE.pth` (a pickle) is not used. Not ported: SLA sparse attention, SageAttention,
the Triton rotary kernel, the fp8 and mxfp8 GEMMs (vLLM, lightx2v), fused QKV, torch.compile, the TensorRT encoder and decoder, LightVAE,
the browser demo and its server. All of them are speed paths; the result is the release's bf16 path.

Weights: Soul-AILab/Loxi-Edit @ e1b108f9da487a4a7cc8cf5b11abf4964e7c7825 (Apache-2.0, not gated): `high_noise_model/` and
`low_noise_model/` (`diffusion_pytorch_model.safetensors`, bf16, and `config.json` each); `replace.npz` from the code repository at the
revision above.

`tests/data/loxi_release_tiny.json` holds the release's own results on tiny random weights (the latents of nine chunks, and a projection
and the mean per layer of the four step caches), written by `tests/loxi_make_fixture.py` from the release's code at the revision above on the CPU, with its bfloat16 casts
read as float32.
