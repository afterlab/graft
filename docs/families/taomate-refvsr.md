# TaoMate-RefVSR

Reference-guided video super-resolution in the restoration pack (`graft.restore`): upscale a clip x2, x3 or x4 with a prompt,
up to four reference pictures and an optional HD opening frame. TaoMate-RefVSR (TaoLiveAIGC, Taobao & Tmall Group) is a
generator adapter for MiniMax H3 Ref2VA and a latent upsampler trained with it. Graft runs it on its own MiniMax H3 (the
[MiniMax H3 page](minimax-h3.md)):

1. The clip goes to 24 fps (frames held or dropped), is padded to the H3 grid by repeating its edges (17n+5 frames, sides a
   multiple of 16; at x3 of 32, so the enlarged latent stays even) and encoded once with the H3 video VAE.
2. The upsampler enlarges the latent x2, x3 or x4 in space (a 3D residual network on 512 channels, with a temporal
   convolution after every second block; clips longer than 32 latent frames in overlapping chunks).
3. The enlarged latent is noised to sigma 0.5 with seeded noise and denoised in two Euler steps by Ref2VA with the adapter on.
   Each step sees the prompt, the pictures as Ref2VA's references (`<Picture 1>` ... `<Picture 4>`, in the order of the
   inputs), the HD opening frame as a held frame at the time of the clip's first frame (it has no picture number), and the
   clip's own sound as clean audio (silence when it has none).
4. The H3 video VAE decodes the result; the padding is cut off and `size` centre-crops it. The clip's sound is the output's.

## Files

| File | Size | What |
| --- | --- | --- |
| `taomate-refvsr/adapter.safetensors` | 2.48 GB | the generator adapter: rank-128 LoRA factors (`lora_a` / `lora_b`, float32) on every block's `attn.qkv_proj`, `attn.out_proj`, `mlp.fc1` and `mlp.fc2`, 208 modules |
| `taomate-refvsr/upsampler.safetensors` | 1.38 GB | the latent upsampler, float32, 346 M parameters |
| `taomate-refvsr/config.json`, `LICENSE` | | the release's settings (`lora_alpha` / `lora_rank` = 1, 2 steps, sigma 0.5, 24 fps) and licence |

One declared download, `taomate-refvsr` (TaoLiveAIGC/TaoMate-RefVSR, the "1550-raw" release), installs the folder. Both
weight files carry a release tag; Load TaoMate RefVSR refuses a folder whose two files name different releases, since they
are trained as a pair. The base is Ref2VA: the Q4_K GGUF (`h3-ref2va-q4`, 11.38 GB, a core download) is the one that ran;
the int8 and bf16 Ref2VA files load through the same MiniMax H3 loader as they are stored. The T2VA / FL2VA file is refused
with a sentence: it has the same shapes, so only its name tells them apart, and a file named neither way gets a warning.

Licence: the weights are under the MiniMax H3 Community License (not for the EU, the UK, South Korea or the US; permission
needed above 20 million USD yearly revenue) and the release adds a notice: academic research and demonstration only, no
commercial use. Graft's code is its own; the upsampler's architecture is adapted from an MIT-licensed ComfyUI node
(`python/plugins/graft-restore/src/graft_restore/taomate/SOURCE.md` says what came from where).

## Nodes

- **Load TaoMate RefVSR** (`LoadTaoMateRefVSR`): a MiniMax H3 model (Load MiniMax H3 model with the Ref2VA file) and the
  folder. Every key of the adapter is mapped onto the transformer, or the node stops with a report of the keys that are not.
  Outputs the model with the adapter (a side path on quantised and GGUF weights) and the upsampler (`Model<taomate_refvsr>`).
- **TaoMate RefVSR upscale video** (`TaoMateRefVSRUpscaleVideo`): the two, the H3 text encoder, video VAE and audio VAE, a
  clip, the prompt, `Picture 1` ... `Picture 4` and the `HD opening frame` (all optional), `scale` 2 (default), 3 or 4,
  `size` (WIDTHxHEIGHT to centre-crop to, empty keeps input x scale), `steps` 2, `sigma` 0.5, `seed` 42. Advanced:
  `picture_size`: `match clip` (default) shrinks the pictures to the output's pixel area, `release (2048)` encodes them with a
  2048 px short edge as Ref2VA's release does, which takes much more memory in the text encoder.

Write the prompt as the release asks: what the clip shows, and what each picture gives (`<Picture 1> shows the packaging
front`). The HD opening frame is a sharp version of the clip's first frame, with the same framing.

## Defaults and limits

- The release's settings are the defaults: two Euler steps from sigma 0.5, seed 42, x2, 24 fps.
- The whole clip is denoised at once when the transformer's estimate fits the card, as the release does. Otherwise, or when
  the card runs out, the clip runs in overlapping windows of 5k+2 latent frames (7 shared, cross-faded); the HD opening frame
  conditions the first window. The decode runs whole when it fits, else in overlapping groups of latent frames; decoding in
  parts was checked on tiny weights only.
- The release's own code (unlicensed) is not used. The adapter's fused `qkv_proj` rows are read as [q; k; v], as Graft's
  module has them: reading them per head, as the native checkpoint orders them, ran too and lost the paper grain of the
  release's published result (below).

## Workflows

- Template **TaoMate-RefVSR video upscale** (`assets/templates/taomate-refvsr-upscale.graft`): a clip x2 with one picture.
- `python/plugins/graft-restore/examples/taomate-refvsr-x3-two-references.graft`: a 33-frame 384 x 384 clip x3 to 1152 x 1152
  with two pictures (the drawing the clip pans over and its face) and the drawing at the clip's first framing as the HD
  opening frame.

## Checked for 0.1.3

The release's tea example (its 854 x 480 clip, two reference pictures, the first as the HD opening frame, its prompt, seed
42), 1 s (24 frames) at x2 to 1708 x 960 with the Q4_K Ref2VA file, beside the release's published 1 s x2 result of the same
example: the same frames, text and illustration sharp and legible, the paper grain as in the published clip. PSNR to the
published clip 29.7 dB (a bicubic 2x: 27.6 dB), 36.3 dB after a 2 px blur; the two have the same sharpness (Laplacian
variance 411 and 410; bicubic 24). On a 24 GB card the node held at most 21.5 GB (the transformer resident, the text
encoder unloaded once it was done), the worker at most 12.6 GB of RAM. The x3 example ran as it ships (33 frames, 384 x 384 to
1152 x 1152, two pictures and the HD opening frame): edges and the speckled fur sharp where a bicubic 3x is soft, at most
22.0 GB on the card. The template's clip (81 frames, 640 x 384 to 1280 x 768) did not fit at once and ran in four windows of
12 latent frames: at most 18.8 GB on the card, and no seam to be seen where the windows meet.

Not run with the real files: x4, clips of more than 81 frames or at 2K, decoding in parts, `picture_size: release (2048)`, and the int8
and bf16 Ref2VA files with the adapter.

Without weights: `python -m graft_core_dev.check_family taomate_refvsr` runs both nodes on tiny random files (also with every
block streamed, in `test_streamed_families.py`), and `test_taomate.py` covers the adapter's names, the upsampler, the pipeline's
grid, windows and packed call.

## Assets (@name)

With [assets](../contracts/core-api.md#11-assets-provisional), write `@name` in the prompt instead of wiring files: the upscale takes up to four pictures, as `<Picture 1>` ... `<Picture 4>`.
