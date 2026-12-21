# Kandinsky ImageSR

One-step picture super-resolution in the restoration pack (`graft.restore`): clean a picture at its size (x1) or upscale it
2x or 4x, with no prompt. Kandinsky ImageSR 2.0 (kandinskylab) is a flow model on FLUX.1 VAE latents: the picture is
enlarged with bicubic, encoded, one transformer pass predicts the flow towards a sharp picture, and the latent moves along
it by t, which **creativity** picks. Two models share the method:

- **2.0** (4B, 50 blocks): works in overlapping 1024 px tiles, each upscaled, corrected and decoded on its own, blended with a
  Hann window.
- **2.0 Flash** (2B, a compressed copy: 47 blocks of their own widths, 31 x 31-token neighbourhood attention): corrects the
  latent of the whole picture at once (no tile seams), encodes and decodes it in overlapping patches and pulls the input's
  colours back with a wavelet correction.

## Files

| Folder | Size | What |
| --- | --- | --- |
| `kandinsky-imagesr-2.0-flash` | 4.07 GB | Flash: `model_index.json` and `transformer/` (bf16, the baked tables inside) |
| `kandinsky-imagesr-2.0` | 7.93 GB | 2.0: the same layout |

Both are declared downloads (kandinskylab/Kandinsky-ImageSR-2.0-Flash and kandinskylab/Kandinsky-ImageSR-2.0, MIT) and install
as model folders under `diffusion_models`. A folder fetched from those repos with its own tools (with or without `vae/`) loads
too, and so does its `transformer/` folder alone. The VAE is FLUX.1's: the release ships it in `vae/` (bf16, diffusers
names); Graft uses the FLUX.1 autoencoder it already has (`ae.safetensors`, the same weights), loaded with Load VAE.

## Nodes

- **Load Kandinsky ImageSR** (`LoadKandinskyImageSR`): a bundle folder; 2.0 or Flash by the transformer's tensors. auto computes
  in bf16 on a GPU (the release's precision) and fp32 on a CPU-only machine.
- **Kandinsky ImageSR upscale** (`KandinskyImageSRUpscale`): model, the FLUX.1 VAE and the pictures; `scale` x1, x2 or x4;
  `creativity` 0 to 8 (4, the release's default). Advanced: `tile` (Flash's VAE patch side, 1024; 2.0 always works in 1024 px
  tiles) and `overlap` (0.25).

## Defaults and limits

- Creativity picks t from the release's tables: x1 0.005 to 0.118, x2 0.07 to 0.30, x4 0.17 to 0.38 (level 4: 0.05, 0.15,
  0.244). The transformer's modulation is baked for those 26 timesteps only, so t is not a free number.
- The latent is the VAE's mean times 0.3611, without FLUX's shift, as the release scales it.
- 2.0's tables were baked for 128 x 128 latents: its tiles are 1024 px in the output (256 px of a 4x input), overlapping by a
  quarter. Flash pads the upscaled picture to a multiple of 16 px and at least 496 px, then crops it back.
- Flash's neighbourhood attention follows NATTEN's rule (the window shifts inwards at the borders, never shrinks). On an
  NVIDIA card it runs as PyTorch's compiled flex attention, which compiles once on the first picture (a few seconds); without
  it (CPU, or where it does not compile) the same attention runs in 16 x 16-token blocks, the release's own fallback, a little
  slower. NATTEN and flash-attn are not used.
- The release's speed-ups (Triton kernels, TAEF1, compiled VAE) are not taken.

## Workflows

- Template **Kandinsky ImageSR upscale a picture** (`assets/templates/kandinsky-imagesr-upscale.graft`): Flash, x4.
- `python/plugins/graft-restore/examples/kandinsky-imagesr-upscale-2.0.graft`: 2.0, a picture 2x beside a plain bicubic 2x.

## Checked for 0.1.2

On a 24 GB card: the release's published input (768 x 512) through the template's settings (Flash, x4, creativity 4) gave
3072 x 2048 at 34.2 dB PSNR against the release's own output of that input; the differences are in the fine fur texture,
with no seams or colour shift. 2.0 on the same input looked as sharp, with its own detail (28.1 dB against Flash's
published output, a different model). Flash held at most 6.4 GB on the card for that picture, 2.0 10.7 GB.
