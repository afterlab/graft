# graft-ltx

LTX-2.5 pack for Graft: the 22B audio-video transformer (distilled and dev), the Gemma 4 text encoder path, the VAEs, the audio path
and the latent upscalers. Model code is a port of the Apache-2.0 reference code (`src/graft_ltx/SOURCE.md`); the weights are under the
LTX-2.x Community License and are never bundled.

## Files

| File | Where | Notes |
|---|---|---|
| Transformer, distilled or dev (22B) | `dit/` | Single file, GGUF (Q4 and others, kept quantised), fp8 or bf16 safetensors, reference tensor names. 48 blocks, video stream 32 x 128 wide, audio stream 32 x 64, audio-video cross attention, per-head gates, split RoPE. The two text connectors (8 blocks, 128 registers each) are in the same file. LTX-2.3 files share the layout. |
| Gemma 4 12B text encoder with the LTX projection | T3 encoder + `text.py` | The single file LTX-2.5 ships (bf16 26 GB, or the int8 layout). All 49 hidden states are read; the vision and audio towers are not loaded. |
| Video VAE, convolutional decoder | `vae/` | 128-channel latents, 32x in space, 8x in time (`8n+1` frames, sides multiples of 32). Encoder and decoder. |
| Video VAE, diffusion decoder (DiffVAE) | `vae/` | Same encoder and latents; the decoder is a one-step neighbourhood-attention diffusion decoder. Sharper, slower, needs more VRAM; its noise uses a fixed seed. |
| Audio VAE + vocoder + bandwidth extension | `audio/` | One file. Stereo audio at any rate in, 8 x 16 latents per frame at 25 frames per second, 48 kHz stereo out. Always fp32. |
| Spatial x2 and temporal x2 latent upscalers | `upscale/` | Raw-latent networks; the node denormalises with the VAE's statistics and normalises again. |

## Nodes

- **Load LTX-2.5 model**: the transformer file; `variant` auto reads "distilled" in the file name (distilled: the 8 saved sigmas,
  8 steps, CFG 1; dev: the token-count shift, about 30 steps, CFG 3). `weight_dtype` re-types plain linear weights (GGUF stays as it is).
- **Load LTX-2.5 text encoder**: the Gemma 4 file; `device` stream runs it block by block from the memory-mapped file (no RAM copy),
  gpu with `storage` fp8_e4m3fn casts it to about 13 GB.
- **Text encode (LTX-2.5)**: the prompt after the BOS token, left-padded to 1024 tokens; all 49 hidden states normalised per token and
  projected for the video and the audio stream. Describe the picture and the sound together. `frame_rate` is the clip's (positions are
  timed in seconds).
- **Empty LTX-2.5 latent**: a joint latent, video of `8n+1` frames with audio of the same length (25 audio latents per second).
- **LTX frame guides**: frame guides (core **Frame guide** nodes) as conditions: a keyframe at frame 0 replaces the first frames (image
  to video), a keyframe at a later frame (or -1, the last) is added at that time, each with its strength; control and reference guides
  are the in-context (IC-LoRA) videos at 1/downscale of the clip's size (a LoRA that records `reference_downscale_factor` sets it).
  Single pictures are re-compressed at H.264 CRF 18 first, as the model was trained. That needs an ffmpeg with
libx264: without one the node stops and says so, and `crf` 0 uses the pictures as they are.
- **LTX duration from the prompt**: the duration head (a small file of its own in the release's model patches) predicts the shot's length in seconds from the prompt through the model's text connectors; `frames` is that length
  at `frame_rate`, within min / max seconds and on the 8n+1 grid, for Empty LTX-2.5 latent.
- **LTX guidance**: LTX-2 guidance for dev: STG (block 28, values-only perturbed self-attention), modality guidance (the audio-video
  cross attention off) and the audio's own CFG; release defaults CFG 3, STG 1, modality 3, audio CFG 7.
- **LTX latent upscale**: latent + upscaler file + the video VAE -> latent doubled in space (spatial file; a joint latent keeps its audio)
  or in time (temporal file, `2F - 1` latent frames; video latents only).
- **LTX DFR pass**, **LTX DFR upscale**, **LTX DFR temporal refine**, **LTX DFR trim**: the DFR keyframe canvas (below). The
  passes hand a **DFR keyframes** value along: the keyframe latents, their frames on the canvas, the requested length and the
  stage-1 audio's duration.
- The shared nodes do the rest: **Sampler** (the joint audio-video sampler; both parts share the video's sigma schedule), **Split / Join
  audio-video latent**, **Audio-video part sampling**, **Load LoRA**, **Custom sigmas**, **Load VAE**, **VAE decode**, **VAE decode
  audio**. An image batch given to VAE encode is one clip (1 frame, or `8n+1` frames).

## Workflows

- Text to video with sound: Empty LTX-2.5 latent -> Sampler (8 steps, CFG 1) -> Split audio-video latent -> VAE decode (video VAE) and VAE
  decode audio (audio VAE) -> Save video (`examples/ltx-2.5-t2v-distilled.graft`, template `ltx-2.5-text-to-video`).
- Image to video: Frame guide (frame 0, strength 1) -> LTX frame guides; two stages: LTX latent upscale (spatial) then a second Sampler on
  Custom sigmas `0.909375, 0.725, 0.421875, 0.0` with the guides applied again at the new size (`examples/ltx-2.5-i2v-two-stage.graft`).
- Audio to video: VAE encode audio -> Join audio-video latent (with the video part of an Empty LTX-2.5 latent) -> Audio-video part
  sampling (part audio, denoise 0) on the model: the audio is kept and the video follows it (`examples/ltx-2.5-audio-to-video.graft`).
  Video to audio: the same with the part video at denoise 0 (`examples/ltx-2.5-video-to-audio.graft`).
- IC-LoRA control: Load LoRA (the IC-LoRA) on the model; the control video (canny, depth or pose, matching the LoRA) as a Frame
  guide with role control -> LTX frame guides -> Sampler (`examples/ltx-2.5-ic-lora-control.graft`).
- DFR (`examples/ltx-2.5-dfr.graft`): LTX DFR pass at half size (the clip padded to whole segments of 3 or 4 latent frames,
  one generated keyframe at every segment border, the 8 distilled sigmas) -> LTX DFR upscale (spatial file, keyframes upscaled)
  -> LTX DFR pass at full size (0.909375, 0.725, 0.421875; an IC-LoRA reference may be wired) -> LTX DFR temporal refine once
  per doubling of the frames (temporal file; tiles cut on the keyframe seams, seam keyframes held at 0.95, a new keyframe in
  the middle of every segment, ancestral Euler eta 0.5 on 0.975, 0.909375, 0.725, 0.421875, the stage-1 audio frozen and cut per
  tile) -> LTX DFR upscale (keyframes rebuilt: decoded, enlarged 2x with Lanczos, encoded) -> LTX DFR pass, mode pinned, audio
  frozen, `frame_tiles` 2 (the spatial epilogue: 2 x 2 tiles of 12 cells overlap, time cut on the seams, blended every step)
  -> LTX DFR trim -> Split audio-video latent -> decode. Save the video at the doubled frame rate.
- Dev: Load LTX-2.5 model (variant dev) -> LTX guidance -> Sampler (about 30 steps, CFG 3) with a negative prompt.

## Defaults and limits

- The convolutional video decoder and the encoder work through a clip in chunks of frames sized by the free VRAM, with the result of
  one pass over the whole clip (no overlaps, no blends); spatial tiles follow the tile size of the VAE nodes. The diffusion decoder takes the whole clip when the free VRAM allows, else tiles its last stage (at most 768 px
  and 80 frames, smaller when less is free) and blends the overlaps.
- The diffusion decoder's neighbourhood attention runs in blocks of positions, so its memory grows with the clip and not with its square
  (768x512, 49 frames: about 8 GB). It runs on a CPU too, slowly.
- An audio round trip returns `(4T - 3) * 480` samples for `T` latent frames (the causal decoder drops 3 mel frames).
- The bandwidth-extension and mel front end follow the file's own configuration block.
- Prompts longer than 1024 tokens are cut (the log says so). Text conditioning from another encoder is refused.
- Watermark: the LTX-2 pipelines this pack follows (diffusers 0.43 `pipelines/ltx2`, the port of Lightricks' pipelines) apply no
  audio or video watermark by default, so Graft adds none.
- Prompt enhancer: the core **LLM generate** node's LTX 2.5 presets (text to video, image to video) with the Gemma text encoder;
  the enhancer's instructions are read from the user's files.
- DFR runs the distilled schedule at CFG 1 (one network call per step and tile) and needs the learned keyframe embedding of
  LTX-2.5 files. Frame guides in the prompt are honoured at the size they were applied (apply them again after an upscale); their
  frames are on the original request and follow the temporal rounds. The epilogue's schedule (the stage-2 sigmas) and the
  per-keyframe use of the spatial upscaler before stage 2 are this pack's choices: the reference composes the stages itself.
- Not in this pack yet: the long multi-prompt mode, LTX-2.0 text conditioning (masked mean norm, Gemma 3).
