# MiniMax H3 and H3-Image

Arch ids `h3` (video with sound) and `h3_image` (pictures). Code: `graft_core/families/h3` and `families/h3_image`; sources
and licence in `families/h3/configs/minimax_h3/SOURCE.md` (diffusers, Apache-2.0).

## VAEs

| File (placeholder name) | Arch | What it is |
|---|---|---|
| `h3-video-vae.safetensors` (fp16; an int8 variant exists) | `h3` | video VAE: causal 3-D encoder, 36-layer ViT decoder, 24 channels, /16 in space, `17n+5` -> `5n+2` frames |
| `h3-video-vae-24l.safetensors` (fp16, int8) | `h3` | the same encoder and latent space with a 24-layer decoder (`decoder.blocks.*`, no mask token): a lighter drop-in decoder for H3 video latents |
| `h3-audio-vae.safetensors` (fp32) | `h3` | audio VAE: 32 kHz, 40 latents/s, DAC-style encoder, BigVGAN decoder, mono network run once per stereo channel |
| `h3-image-vae.safetensors` (fp16) | `h3_image` | H3-Image VAE: the video encoder (bit-identical weights) run over one frame, 24-layer 2-D ViT decoder |

- Nodes: `LoadVAE` detects all four by their tensors; `VAEEncode` / `VAEDecode` serve the H3-Image VAE and encode single
  frames with the video VAE; the video and audio nodes of the video and audio pipelines dispatch to the same VAE ids
  (`h3_video`, `h3_audio`, `h3_image`).
- Defaults: spatial tiling on (256 px tiles, 64 px minimum overlap), because upstream ships tiled outputs; a smaller tile
  set on the node replaces it, a larger one does not (the decoder's blocks no longer meet and the picture shows a 16 px grid). Decoder projections run in bf16 (fp32 when asked), the encoder, norms and residual
  stream in fp32; the audio VAE always runs in fp32 (bf16 is audibly worse upstream).
- Pixels are ImageNet-normalised inside the VAE; latents are normalised with the per-channel statistics in the file's
  metadata. The H3-Image file has none; it uses the video VAE's (same encoder, normalised latents measured at mean 0.01,
  std 0.99 on a test picture).
- Keyframes and visual references are encoded the released way (`video_vae.encode_condition`): the posterior sampled
  with seed 42 and rounded to fp16. Plain encodes use the posterior mean.
- Audio latents: `[B, 64, L]`, channels 0-31 the left channel, 32-63 the right (channel-major, as the DiT's audio rows).
  Mono input is upmixed by repeating the channel; other rates are resampled to 32 kHz.
- Limits: the int8 files load once the quantised-weights support lands (their key layout is already checked); a video
  shorter than `17n+5` frames is padded with its last frame to whole 17-frame clips.
- Watermark: none upstream, none added.

## Text encoder

| File (placeholder name) | Families | What it is |
|---|---|---|
| `h3-text-encoder.safetensors` (nvfp4 + AWQ input scales, int8 embeddings, 15.7 GB) | `h3`, `h3_image` | Qwen3-VL-32B cut after decoder layer 50, no final norm, vision tower kept |

- Nodes: `LoadTextEncoder` (family `h3` or `h3_image`; a full 64-layer Qwen3-VL-32B file works too and is built to 50
  layers), then `TextEncodeMiniMaxH3` / `TextEncodeMiniMaxH3Image` -> `Conditioning<h3>` / `Conditioning<h3_image>`
  (one entry, `[1, tokens, 5120]` bf16).
- Recipe (`families/h3/text.py`, as diffusers' H3 text steps): the prompt as written, no chat template, no special tokens,
  no padding, `hidden_states[50]` (the output of layer 49, unnormalised). Prompt-weight markup is removed and runs of
  whitespace become one space, as for every decoder-LLM encoder in Graft. No negative prompt: both models are
  guidance-distilled.
- Tokenizer: the vendored Qwen3-VL one. It gives the release tokenizer's ids for every prompt except ones that contain
  the 7 tags the release adds as special tokens (`<d>`, `</d>`, `<|cutoff|>`, `<|lyrics_start|>`, `<|lyrics_end|>`,
  `<|caption_start|>`, `<|caption_end|>`); the encode node warns when a prompt contains one.
- Memory: the encoder needs about 16 GB on the card. Set `residency` on LoadTextEncoder to `unload_after_use` so it
  leaves before the DiT loads; the encode output is cached on disk, so it only loads again when a prompt changes.
  `device = cpu` or `stream` run it on smaller cards (slow).
- H3-Image edit pictures, H3 FL2VA keyframes and Ref2VA pictures and videos go through the encoder too (see below).

## Timestep modulation (pruned files)

The published quantised DiT files are "pruned": the timestep MLP is replaced by one table `adaln_t_table` `[1025, 8]` and
every AdaLN projection is `[out, 8]` instead of `[out, 2688]` (`families/minimax_dit/adaln.py`). Rule: the timestep is
`t = 1 - sigma` in `[0, 1]`, table row `i` is `t = i / 1024`, values in between are interpolated linearly, and the row
takes the place of `silu(temb)`, so a block's parameters are `W @ row + bias`. The full (unpruned) layout runs through
the same projection with the time embedder.

## Transformer (H3: text, first/last frame and references to video with sound)

| File (placeholder name) | Arch | What it is |
|---|---|---|
| `h3-fl2va-pruned-Q4_K.gguf` (11.4 GB) | `h3` | the H3 T2VA / FL2VA DiT (one checkpoint for both), pruned timestep modulation, GGUF Q4_K |
| `h3-ref2va-pruned-Q4_K.gguf` (11.4 GB) | `h3` | the H3 Ref2VA DiT (its own checkpoint, the same shapes), pruned, GGUF Q4_K |
| `h3-fl2va-int8.safetensors` (34 GB) | `h3` | the same, full timestep modulation, int8 block linears (loads with the same node; header checked only) |

- Network: the shared MiniMax DiT plus its audio path: `audio_patch_proj` (32 latent channels -> a row) and
  `final_layer.audio_out` (both float32), one video output head. One packed sequence per request:
  `[text | keyframe rows | audio rows | generated video rows]`. Audio rows are channel-major (the left channel's 32
  channels at every audio latent, then the right's), on the video's rotary clock (one unit per audio latent at 40 per
  second = 24 fps x 5/3), with no height coordinate and the width pinned to the two ends of the video's width axis.
  Video latent frames step the rotary time non-uniformly by 5/3 x (1, 4, 4, 4, 4) from the text length.
- Nodes: `LoadMiniMaxH3Model`, `LoadTextEncoder` (family `h3`, residency `unload_after_use`), `LoadVAE` twice (the H3
  video VAE and the H3 audio VAE), `TextEncodeMiniMaxH3` (T2VA) or `TextEncodeMiniMaxH3Keyframes` (FL2VA),
  `EmptyMiniMaxH3Latent`, then the shared `Sampler`, `SplitAVLatent`, `VAEDecode` (video) and graft.media's
  `VAEDecodeAudio`, joined by `VideoFromFrames` and saved by `SaveVideoClip` (one MP4 with the stereo 32 kHz sound).
- Sampling: one sampler run over the joint latent (two parts). Two flow schedules with the same step count: video on a
  sigma shift of 12, sound on 3, each `linspace(1, 0, steps + 1)` through the shift (scheduler `simple`; diffusers'
  `num_inference_steps` is Graft's steps + 1). Guidance-distilled: one forward per step, CFG 1, no negative prompt.
  Euler is the release's update; `lcm` gives the re-noising update some few-step LoRAs were trained with. Templates use
  20 steps (ComfyUI's default too; diffusers defaults to 50): 24 and 49 steps look alike in a 640x384 clip, 8 is a
  draft with softer backgrounds and quieter ambience, and a turbo LoRA takes 4 or 8. The sound is as loud as the scene:
  a quiet landscape is near -50 LUFS, speech near -22. The text rows take the video's timestep; keyframe rows are held at `max(t, 0.999)`.
- Latent: `EmptyMiniMaxH3Latent` (24 fps; frames rounded up to `17n+5`, `5n+2` latent frames; 40 audio latents per
  second, `[B, 64, L]`). The release generates 5 to 15 s at a short edge of 768 and at most 768 x 1344; shorter clips
  (down to 22 frames) and other sizes run (unconfirmed quality; the node warns). 768p x 15 s is about 108k rows in one
  attention sequence: minutes per step on one card.
- FL2VA: `FrameGuide` nodes with role `keyframe` at frame 0 (first) and/or -1 (last) into
  `TextEncodeMiniMaxH3Keyframes` with the latent. Each keyframe is put on the latent's canvas (LANCZOS; the
  first stretched, the last cover-cropped, as released; a first keyframe whose shape is more than 10% off the canvas is
  cover-cropped too, since the release takes its canvas from that picture and never squashes it), read by the encoder
  (`"<Picture i>: "` then a vision block tagged video, then the prompt) and encoded by the video VAE (one latent frame,
  the posterior sampled with seed 42, fp16-rounded). Keyframe rows are noised to t = 0.999 with a fixed seeded noise per
  keyframe (diffusers draws it from the request's generator: same distribution, not bit for bit).
- LoRA: the release's module names as for H3-Image (ai-toolkit / ComfyUI, bare, musubi, DiffSynth, diffusers names),
  audio projections included; the registry labels MiniMax DiT LoRAs `lora/h3` (H3-Image LoRAs have the same names).
- Ref2VA (reference to video with sound; the Ref2VA file, told apart from the T2VA / FL2VA one by its name only, since the
  shapes are the same: `LoadMiniMaxH3Model` logs which one it loaded and the sampler warns once when references meet the
  other file): `MiniMaxH3Reference` nodes build an ordered list (up to 9 pictures, 3 videos with their sound, 3 audio
  clips, 12 in all; audio never alone) for `TextEncodeMiniMaxH3References` with the latent and both VAEs. The order is
  the meaning: labels `<Picture i>`, `<Video k>`, `<Audio j>` are numbered per kind in list order (a video's sound is
  labelled `<Audio j>` just before its `<Video k>`) and the references sit on the rotary clock in that order. A picture
  is shrunk (LANCZOS) to the clip's pixel area, or with `picture_size` set to `release (2048)` resized to a short edge of
  2048 as MiniMax does. That size is made for 768p clips: at 640x384 the opening frames came out hazy or dissolved from
  the prompt's place into the picture's, and a run took almost twice as long. A video goes to 24 fps by dropping and repeating
  frames, is cut to the clip's length and put on the H3 canvas of its own aspect (at least 22 frames; 2 to 15 s
  documented); sound is cut to the clip's length, made stereo and resampled to 32 kHz (Graft's windowed-sinc
  resampler with torchaudio's default kernel; diffusers calls torchaudio). The encoder reads each label, a picture's
  vision block and a video's `"<t seconds>"` blocks at 2 frames per second, then the prompt. The video VAE encodes
  pictures and videos (sampled posterior, fp16, a video cut down to `17n+5` frames), the audio VAE the sound (posterior
  mean). Packed sequence: `[text | reference video rows | reference sound rows | audio | generated video]` (diffusers
  orders the reference blocks by request; with full self-attention only positions, tags and timesteps matter, and they
  are the release's): a picture takes one rotary unit, an audio clip its latent count, a video and its sound the larger
  of the two spans; visual reference rows are held at `max(t, 0.999)` with a fixed seeded noise, reference sound rows
  stay clean (t = 1). References never set the canvas or the length: the latent does.
  In the prompt, say what the picture shows ("the woman from <Picture 1>"): with the bare label the model may invent another
  subject. The background of a picture tends to come along with its subject. Put spoken words in quotes; without them the
  model may repeat the words of the voice reference.
- Continuation: FL2VA with the last frame of a clip as the first keyframe (template `h3-continue-clip`: Load video,
  Video frames, Batch to list, List index -1, Frame guide at 0, then Concat videos without the repeated frame), or the
  clip as a Ref2VA video reference with its sound (`h3-continue-clip-ref2va`).
- Turbo and distillation LoRAs (the FL2V / Ref2V turbo files, Kijai and lightx2v conversions): ai-toolkit
  `lora_A`/`lora_B`, ComfyUI `lora_down`/`lora_up` with `alpha`, norm offsets (`.diff`), bias offsets
  (`.diff_b`) and diffusers names (split q / k / v onto the fused rows, `[value; gate]` onto `fc1`); the registry
  detects the diffusers-named ones by their 5376-wide input (`lora/h3`).
- Regenerate-2K (template `h3-regenerate-2k`): the open 768p-to-1440p route: the 768p clip is decoded, its frames are enlarged
  to 2560x1440 (Lanczos) and encoded again, then refined for 2 steps with the open Regenerate-2K refiner LoRA while the sound
  is kept (`AVPartSampling` audio denoise 0).
  - Enlarge the frames, not the latent: an H3 latent enlarged with `LatentUpscale` decodes with double edges and a woven
    pattern, and the refiner draws that as brush strokes. The release enlarges the latent with an upscaler model of its own,
    which Graft does not load.
  - Start: the release's step grids lie on a sigma shift of 6 (a second `AVPartSampling`, part video; the family's 12 starts
    much noisier at the same denoise). The template's denoise 0.28 with 2 steps gives 0.706 / 0.5 / 0 (the release's 2-step grid:
    0.7 / 0.494 / 0). Denoise 0.4 with 3 steps (from 0.78) draws a little more texture and changes more. The release's 3-step
    grid from 0.909 (as a list: `CustomSigmas`) repaints: in our test the fox turned towards a wolf, from enlarged frames too.
  - The LoRA file is the refiner alone, its strength is in the file (use 1). The full release adds a turbo LoRA and a sharpening
    LoRA; a turbo LoRA behind it made fur a little crisper in our test and moved the clip a little further from the original.
  - Workflows saved from the 0.1.0 template keep their own settings (latent enlarged, denoise 0.5 at shift 12: start at 0.923).
    Measured on 124 frames against the 768p clip, at 768p size: PSNR 19.7 dB with those, 29.8 dB now; finest detail 5.9 times the
    clip's with those, 1.0 times now. 24 GB card: 1170 s (768p pass 482 s, encoding 163 s, refining 430 s), 23.1 GB on the card;
    0.1.0 took 1188 s and 22.9 GB. The enlarged frames take about 5 GB more system memory.
- Memory of long sequences: 5 s at 2560x1440 is 134,000 rows. Above 102,400 rows (768p: about 14 s) the network's wide layers run 16,384 rows
  at a time, which needs 95 KB a row beside the model instead of 160. The attention still sees every row. The numbers differ from a run in one piece by rounding only.
- Templates `h3-text-to-video`, `h3-first-last-frame`, `h3-reference-to-video`, `h3-identity-by-editing` (an H3-Image
  edit of a portrait as Picture 1 of a Ref2VA clip), `h3-continue-clip`, `h3-continue-clip-ref2va`, `h3-regenerate-2k`;
  examples `h3-t2va`, `h3-fl2va`, `h3-ref2va`, `h3-ref2va-turbo`, `h3-continue`.
- Derivatives: fine-tunes in the release's layout (for example a `quantized/s3_w4a8` export) load with `LoadMiniMaxH3Model`
  like the base files, and LoRA releases (for example a ComfyUI-converted FL2VA adapter) with `LoadLoRA`; their own
  schedules (a fixed step grid) are set on the Sampler by hand.
- Limits: in-between keyframes, reference and control guides are refused by FL2VA (the release anchors the first and
  last frame only; references are Ref2VA's); Ref2VA reference noise is fixed-seeded per reference (diffusers draws it
  from the request's generator: same distribution, not bit for bit).

## Transformer (H3-Image)

| File (placeholder name) | Arch | What it is |
|---|---|---|
| `h3-image-pruned-w4a8.safetensors` (12.6 GB) | `h3_image` | the H3-Image DiT, pruned timestep modulation, w4a8 block linears, 6 PDD output heads |

- Network (`families/minimax_dit/network.py`, shared with H3): 50 blocks, width 5376, 56 heads of 128, fused
  `qkv_proj` (`[q; k; v]`) with q/k RMSNorm, SwiGLU 14336 (`fc1` = `[gate; value]`), a 2-block token refiner on the
  text after `condition_proj` (5120 -> 5376), one packed sequence `[text | reference rows | generated rows]` with full
  self-attention, modality AdaLN (row = timestep index x 3 + tag: 0 image, 1 text, 2 audio), 3-axis RoPE over
  (t, h, w). Sizes are read from the file; full and pruned modulation both load. Patch projection, timestep table and
  output heads run in float32, the rest in bf16.
- Nodes: `LoadMiniMaxH3ImageModel` (the transformer; quantised and GGUF files stay as stored), `LoadTextEncoder` (family
  `h3_image`), `LoadVAE` (the H3-Image VAE), `TextEncodeMiniMaxH3Image`, `TextEncodeMiniMaxH3ImageEdit`,
  `MiniMaxH3ImageCanvas`, then the shared `Sampler`, `VAEDecode` and `ImageScale`.
- Sampling: step-distilled (Parallel Decoding Distillation): the saved grid `1.0, 0.9675, 0.8875, 0.75, 0.5328, 0.2320,
  0.0` (from the file's metadata when present), 6 steps, Euler, one forward per step without guidance (CFG 1, no negative
  prompt), output head i for step i (the head is chosen by sigma, so img2img and hires passes on the grid's tail use
  the matching heads).
- Canvas: `MiniMaxH3ImageCanvas` generates an image under `min_megapixels` (default 4.19, as the release) on a larger
  canvas of the same aspect, sides multiples of 32; scale the decoded image back with `ImageScale` to the node's width and
  height outputs. RoPE h/w positions are centred on the unit interval over the square root of the latent area, times 32.
- Edit: `TextEncodeMiniMaxH3ImageEdit` takes up to three pictures. Each is read by the encoder ("Picture i: " then a
  vision block, short edge 1024) and by the VAE as a reference latent at its own size (short edge 1024-2048, sides
  multiples of 32; the posterior mean, where diffusers samples the posterior). Reference rows are noised to t = 0.999 with a
  fixed seeded noise per reference and held there; diffusers draws that noise from the request's generator, so an edit
  matches diffusers in distribution, not bit for bit.
- LoRA: the release's module names; ai-toolkit (`diffusion_model.`), bare, musubi-tuner (`lora_unet_` flattened) and
  DiffSynth-Studio (per-head interleaved fused qkv rows) files, and diffusers-named files through the MiniMax-H3 key map.
  No text-encoder LoRA.
- Templates: `h3-image-text-to-image`, `h3-image-img2img`, `h3-image-hires-fix`; examples `h3-image`, `h3-image-edit`.
- Output heads: stored as head 0 plus small offsets (the published file) or as six independent heads; the layout is read
  from the weights' norms when the file loads.
- Limits: the release's prompt enhancer is not wired (write the prompt in full).

## Assets (@name)

With [assets](../contracts/core-api.md#11-assets-provisional), write `@name` in the prompt instead of wiring files: for the reference model every file of the asset is added through **MiniMax H3 reference** nodes, numbered `<Picture 1>`, `<Audio 1>`, and at the first mention the name becomes "the woman from `<Picture 1>` and `<Picture 2>` with the voice of `<Audio 1>`". **MiniMax H3 references of an asset** takes a whole asset from an **Asset** node in one wire. The plain H3 encoder names the one with references.

## Measured for 0.1.0

H3 as Q4 GGUF, H3-Image as w4a8, the text encoder in nvfp4. What the columns mean: [times and memory](../models.md#times-and-memory).

| Workflow | Result | Time (sampling) | Memory | Card limited to 12 GB |
|---|---|---|---|---|
| [MiniMax H3 continue a clip, from its last frame](../../assets/templates/h3-continue-clip.graft) | 640x384, 204 frames | 108 s (85 s) | 18.4 GB | – |
| [MiniMax H3 continue a clip, from the whole clip](../../assets/templates/h3-continue-clip-ref2va.graft) | 640x384, 199 frames | 471 s (417 s) | 19.9 GB | – |
| [MiniMax H3 first and last frame to video with sound](../../assets/templates/h3-first-last-frame.graft) | 640x384, 124 frames | 108 s (90 s) | 18.5 GB | – |
| [MiniMax H3 reference to video that keeps the person](../../assets/templates/h3-identity-by-editing.graft) | 640x384, 124 frames | 157 s (112 s) | 18.3 GB | – |
| [MiniMax H3 reference to video with sound](../../assets/templates/h3-reference-to-video.graft) | 640x384, 124 frames | 110 s (88 s) | 17.9 GB | – |
| [MiniMax H3 text to video with sound](../../assets/templates/h3-text-to-video.graft) | 640x384, 124 frames | 90 s (81 s)\* | 17.7 GB | 94 s, 9.2 GB\* |
| [MiniMax H3-Image hires fix](../../assets/templates/h3-image-hires-fix.graft) | 3072x3072 | 68 s (48 s) | 16.8 GB | – |
| [MiniMax H3-Image image to image](../../assets/templates/h3-image-img2img.graft) | 2720x1536 | 30 s (17 s) | 16.8 GB | – |
| [MiniMax H3-Image text to image](../../assets/templates/h3-image-text-to-image.graft) | 2048x2048 | 25 s (17 s)\* | 13.9 GB | 27 s, 11.0 GB\* |
| [MiniMax H3 continue a clip](../../examples/h3-continue.graft) | 640x384, 204 frames | 104 s (86 s) | 17.9 GB | – |
| [MiniMax H3 depth ControlNet](../../examples/h3-fun-controlnet.graft) | 640x384, 124 frames | 150 s (98 s) | 19.5 GB | – |
| [MiniMax H3 first and last frame to video with sound, 4 steps](../../examples/h3-fl2va.graft) | 448x256, 90 frames | 26 s (7.9 s) | 18.3 GB | – |
| [MiniMax H3 reference to video with sound, 4 steps](../../examples/h3-ref2va-turbo.graft) | 640x384, 124 frames | 46 s (19 s) | 19.6 GB | – |
| [MiniMax H3 reference to video with sound, fixed seed](../../examples/h3-ref2va.graft) | 640x384, 124 frames | 110 s (90 s) | 18.0 GB | – |
| [MiniMax H3 text to video with sound, small and short](../../examples/h3-t2va.graft) | 448x256, 90 frames | 39 s (33 s)\* | 12.3 GB | – |
| [MiniMax H3-Image VAE round trip](../../examples/h3-image-vae-roundtrip.graft) | 2048x2048 | 4.3 s | – | – |
| [MiniMax H3-Image edit a picture](../../examples/h3-image-edit.graft) | 2048x2048 | 38 s (23 s) | 18.2 GB | – |
| [MiniMax H3-Image text to image, fixed seed](../../examples/h3-image.graft) | 2048x2048 | 24 s (17 s)\* | 14.1 GB | – |
