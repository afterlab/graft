# Loxi-Edit

Arch id `loxi_edit` (character replacement in a video: a driving video and one picture of a character to the video with that character in
the performer's place). Weights: Soul-AILab/Loxi-Edit, Apache-2.0, not gated. Code: `python/plugins/graft-core-nodes/src/graft_core/families/wan/loxi`;
sources in `loxi/SOURCE.md` (Apache-2.0). Template: `assets/templates/loxi-edit-replace-character.graft`.

Loxi-Edit is a 1.3B, four-step autoregressive video model on the Wan 2.1 text-to-video 1.3B network. It replaces the person of a
driving video with the character of a reference picture (a person, an anime character or an animal) and keeps the motion, the
expressions and the scene. The video goes through in chunks: the first of two latent frames (five video frames), then one latent frame
(four video frames) at a time. The reference picture's latent and each chunk's driving latent are extra tokens of the self-attention,
told apart by rotary offsets; the keys and values of earlier chunks are kept for each of the four steps, so a chunk sees the reference,
the start of the clip and the last few chunks. Two experts share the steps: the high-noise one at t = 1000 and 937.5, the low-noise one
at 833.3 and 625. The text is a fixed context that comes with the release (`replace.npz`); there is no prompt and no text encoder.

## Files

| File | Folder | Size | What |
| --- | --- | --- | --- |
| `loxi-edit/high_noise_model/diffusion_pytorch_model.safetensors` | `diffusion_models` | 2.84 GB | the high-noise expert, bf16 |
| `loxi-edit/low_noise_model/diffusion_pytorch_model.safetensors` | `diffusion_models` | 2.84 GB | the low-noise expert, bf16 |
| `loxi-edit/*/config.json` | `diffusion_models` | small | the release's configs (not read) |
| `loxi-edit/replace.npz` | `diffusion_models` | 0.46 MB | the text context (one `context` array, 28 x 4096) |
| `wan_2.1_vae.safetensors` | `vae` | 254 MB | the Wan 2.1 VAE (the one the Wan models use) |

- The folder is a declared download (Models: the two experts from Hugging Face and `replace.npz` from the code repository, each pinned
  to one revision); no access request is needed. It is the release's own layout, so a folder downloaded by hand works too.
- Each expert has exactly the tensors of a Wan 2.1 T2V 1.3B file and nothing else, so the folder (two experts and `replace.npz`) is
  what marks a Loxi-Edit model. The registry also lists the two expert files on their own as Wan 2.1 T2V 1.3B files.
- An expert may be stored as the Wan loader reads it (bf16 as released, fp16, scaled fp8, comfy_quant formats, GGUF), one weights file
  per expert folder. A file that is not a Wan 2.1 text-to-video network, two weights files in one expert folder, experts of different
  sizes or a missing `replace.npz` are refused with a sentence that says which.
- `replace.npz` is read without pickle: an archive with an object array is refused. The release's `Wan2.1_VAE.pth` (a pickle) is not
  needed: Graft's Wan 2.1 VAE file holds the same network.

## Nodes

- **Load Loxi-Edit model** (`LoadLoxiEditModel`): reads the folder; the experts compute in bf16.
- **Loxi-Edit replace character** (`LoxiEditReplaceCharacter`): `model`, `vae` (the Wan 2.1 VAE, Load VAE with family wan21),
  `video` (the driving video), `reference` (the picture; a picture with transparency is read as its colours, as the release does),
  `width` and `height` (multiples of 16; the release's 480 x 832), `seed` (43, the release's), `max_chunks` (0 = the whole video).
  Advanced: **Side by side** (the fitted driving frames on the left, the result on the right, as the release writes its file).
- The driving frames are scaled to cover the size and cut in the middle, the picture is scaled to fit inside it and padded with white,
  both with PIL's bicubic filter, as the release fits them.
- The result has 1 + 4 k frames of the driving video (k chunks; the frames after the last whole chunk are left out), at its frame
  rate and with its sound for those frames.
- With seed 43 on a CUDA card the noise is the release's own: the same generator, drawn in the same order.

## Defaults and limits

- The run shows progress per chunk and can be cancelled between chunks. The driving video is read a chunk at a time, so a long video
  needs no more memory than a short one; the result is kept in memory (uint8 frames).
- Card memory at 480 x 832: the two experts (5.7 GB), the four step caches (9.2 GB: 30 layers, keys and values of 8 latent frames
  each) and one chunk's activations; the peak on the 24 GB card was 19.5 GB.
- Not included: the release's speed paths (SLA sparse attention, SageAttention, the Triton rotary kernel, fp8 and mxfp8 GEMMs, fused QKV,
  torch.compile, the TensorRT VAE and LightVAE) and its browser demo. The result is the release's bf16 path.

## Checked with the real files

- The release's example, `assets/dance.mp4` (365 frames, 720 x 1280, 30 fps, with sound) with `assets/girl_half.png`, through the
  template at 480 x 832: 365 frames at 30 fps with the clip's sound (12.1 s). The girl of the picture (glasses, the blue and white
  jacket, the backpack, the pleated skirt) takes the dancer's place through the whole clip: the waves, the turns and the expressions
  follow the driving video, the hallway stays, and her face and clothes stay the same from the first frame to the last. The
  project page publishes no result for this example, so the comparison was by looking.
- The release's own network and chunk loop (its `WanModel` in bf16 on the card, the lines of `eval_loxi_edit.py` under autocast;
  without its fp8 GEMMs, SageAttention and torch.compile) on the same reference and driving latents and seed, 12 chunks: the latents
  of the two correlate at 0.9997 to 0.9999 in every chunk (2 % relative RMS difference, bf16 rounding), with no drift from chunk to chunk.
- On tiny random weights the network and the loop over nine chunks (the cache filled and moved three times, the copy rule after steps
  1 and 3) equal the release's own code to 2e-7 of the scale, latents and caches alike (`python/plugins/graft-core-nodes/tests/test_loxi.py`).

## Assets (@name)

With [assets](../contracts/core-api.md#11-assets-provisional), write `@name` in the prompt instead of wiring files: the node takes one character picture from the asset wired or named in a workflow with a prompt; Loxi-Edit has no prompt of its own, so wire an **Asset** node to `reference`.
