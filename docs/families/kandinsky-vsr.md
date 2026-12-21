# Kandinsky VSR

Video super-resolution in the restoration pack (`graft.restore`): upscale a clip x2, x2.25 or x4, with no prompt.
Kandinsky 6.0 VSR 2.0 (kandinskylab) is tiled diffusion in the latent space of the Kandinsky video VAE (KVAE: 16x in space,
4x in time, 64 channels, causal):

1. The clip is encoded whole; its latent is cut into overlapping tiles.
2. A latent upscaler (x2 or x4, 3D convolutions modulated by the input latent) enlarges each tile to the size the transformer
   was trained on: 512 x 512, 512 x 768 or 768 x 512 output px, whichever shape is closest to the frame's.
3. The tile is noised (variance preserving, 0.7) and refined by a 1.41B text-free transformer (32 blocks) in two evaluations:
   it was distilled with pi-Flow, so each evaluation predicts ten clean latents over its stretch of time and a small policy
   integrates between them. Its attention is sparse (nabla): blocks of 8 x 8 tokens attend to the blocks that hold most of
   their attention, and always to their neighbours within 11 frames and 7 x 7 blocks.
4. Each tile is decoded and blended back with a Hann window.

x2.25 enlarges the frames 1.125x (bilinear) before the x2 path, as the release does.

## Files

| Folder | Size | What |
| --- | --- | --- |
| `kandinsky-vsr-2.0` | 10.50 GB | the bundle: `model_index.json`, `scheduler/`, `transformer/` (bf16, 3.19 GB), `latent_upscaler/` (x2 and x4, bf16, 7.31 GB) |
| `kandinsky-vsr-2.0-vae` | 3.48 GB | `vae/`: the KVAE in bf16 |

Both are declared downloads (MIT): the bundle from kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers, the VAE from
the `vae/` folder of kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-GGUF, a bf16 copy of the bundle's float32 VAE (6.96 GB,
the same weights after loading in bf16). They install as model folders under `diffusion_models` and `vae`. A bundle fetched
whole with its `vae/` loads too, with the VAE input left empty. The x2 upscaler file also holds an x4-style backbone that its
forward never runs; those tensors (about 2.7 GB) are not loaded. The VSR 1.0 pi-Flow bundle has the same layout and loads; a
transformer that is not pi-Flow distilled is refused.

## Nodes

- **Load Kandinsky VSR** (`LoadKandinskyVSR`): the bundle folder and, optionally, the VAE folder; three outputs, the
  transformer, the latent upscaler bank and the VAE. auto computes in bf16 on a GPU (the release's precision) and fp32 on a
  CPU-only machine; the transformer's time embedding, modulations and norm scales stay float32.
- **Kandinsky VSR upscale video** (`KandinskyVSRUpscaleVideo`): the three models and a clip; `scale` x2 (default), x2.25 or
  x4; `seed`. Advanced: `tile` (auto, or one of the three trained shapes), `overlap` (0.2, the release's), `window` (121
  frames) and `window_overlap` (8 frames). Frame rate and sound are passed through.

## Defaults and limits

- A clip longer than `window` frames runs window by window; consecutive windows share `window_overlap` frames, cross-faded.
  The release runs a clip of 1 + 4k frames in one piece (it was trained on 5 s at 24 fps, 121 frames); Graft pads each window
  to 1 + 4k frames by repeating its last frame and cuts the result back.
- A frame is padded to whole latent pixels (16 px) and to at least one tile, repeating its edges, and cut back: the release
  resizes it to a multiple of 16 instead. At x2.25 the pre-upscale is exactly 1.125x (the release rounds it to 16 px), so the
  output is 2.25 times the input.
- If the whole frame does not fit the card in the VAE, it is encoded part by part, one tile with 64 px around it at a time.
- The VAE runs 8 frames at a time to encode and 4 to decode (the release: 16). The result does not depend on it; it keeps a
  512 x 768 tile's decode to a few GB.
- On an NVIDIA card nabla attention runs as PyTorch's compiled flex attention with the block mask, compiled once on the first
  tile (a few seconds). Without it (CPU, or where it does not compile) the same mask runs as dense masked attention a few
  blocks at a time: the same result, much slower. PyTorch's uncompiled flex attention ignores the blocks of such a mask and
  attends to every key; Graft never takes that path. The release's `torch.compile` of the whole transformer is not taken.
- The whole clip is held in memory, at the output size: keep long or large clips to a range.

## Workflows

- Template **Kandinsky VSR video upscale** (`assets/templates/kandinsky-vsr-video-upscale.graft`): a 5 s clip x2.
- `python/plugins/graft-restore/examples/kandinsky-vsr-upscale-video-x4.graft`: a 33-frame 384 x 384 clip x4.

## Checked for 0.1.2

On a 24 GB card: the template's 5 s clip (121 frames, 640 x 352) x2 to 1280 x 704, four 768 x 512 tiles, looked at frame by
frame beside a bicubic 2x: fur, whiskers and the boards' grain come out sharp, with no tile seams and no flicker between
frames. The release publishes no input and output pair, only a promotional video, so there was nothing to compare with
directly. That clip held at most 18.4 GB on the card with every model resident (11.1 GB of weights); the example's 33 frames
at x4 (1536 x 1536, 16 tiles of 512 x 512) 16.0 GB, with sharp edges where bicubic blurs them.
